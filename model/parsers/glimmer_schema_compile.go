package parsers

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	js "github.com/santhosh-tekuri/jsonschema/v6"
	"github.com/santhosh-tekuri/jsonschema/v6/kind"
)

const glimmerVisits = 65536

var errGlimmerVisits = errors.New("Tool argument processing exceeded its traversal budget")

type glimmerBudget struct {
	remaining int
	regex     time.Duration
	now       func() time.Time
	err       error
}

func newGlimmerBudget() glimmerBudget {
	return glimmerBudget{remaining: glimmerVisits, regex: glimmerRegexTime, now: time.Now}
}

func (b *glimmerBudget) spend(n int) bool {
	if b.err != nil {
		return false
	}
	b.remaining -= n
	if b.remaining < 0 {
		b.err = errGlimmerVisits
		return false
	}
	return true
}

// Charge values, not object keys. The same walk checks serializability of
// parsed containers before the first validator is run.
func (b *glimmerBudget) walk(value any) bool {
	pending := []any{value}
	finite := true
	for len(pending) > 0 && b.spend(1) {
		last := len(pending) - 1
		v := pending[last]
		pending = pending[:last]
		switch x := v.(type) {
		case *glimmerObject:
			for _, k := range x.keys {
				pending = append(pending, x.fields[k])
			}
		case []any:
			pending = append(pending, x...)
		case float64:
			finite = false // finite numbers are int or json.Number
		}
	}
	return finite
}

type glimmerSchema struct {
	root     *glimmerObject
	draft    *js.Draft
	patterns map[string]*glimmerPattern
}

type glimmerSchemas struct {
	compiled          map[string]*glimmerSchema
	admission, output glimmerBudget
}

func newGlimmerSchemas() *glimmerSchemas {
	return &glimmerSchemas{compiled: map[string]*glimmerSchema{}, admission: newGlimmerBudget(), output: newGlimmerBudget()}
}

// ValidateGlimmerTools checks all active declarations before generation.
// Callers implementing tool_choice=none should pass no active tools.
func ValidateGlimmerTools(tools []api.Tool) error { return newGlimmerSchemas().prepare(tools) }

func (cache *glimmerSchemas) prepare(tools []api.Tool) error {
	// The reference builds a name-indexed dictionary: the last declaration
	// supplies the value while the first occurrence fixes preflight order.
	active := make(map[string]api.ToolFunction, len(tools))
	var names []string
	for _, tool := range tools {
		fn := tool.Function
		if fn.Name == "" {
			continue
		}
		if _, seen := active[fn.Name]; !seen {
			names = append(names, fn.Name)
		}
		active[fn.Name] = fn
	}
	for _, name := range names {
		if _, err := cache.schema(active[name]); err != nil {
			return err
		}
	}
	return nil
}

func (cache *glimmerSchemas) schema(fn api.ToolFunction) (*glimmerSchema, error) {
	if s := cache.compiled[fn.Name]; s != nil {
		return s, nil
	}
	s, err := glimmerCompile(fn.Parameters, &cache.admission)
	if err != nil {
		return nil, fmt.Errorf("Invalid or unsupported tool schema: %w", err)
	}
	cache.compiled[fn.Name] = s
	return s, nil
}

func glimmerReadSchema(params api.ToolFunctionParameters) (*glimmerObject, error) {
	raw := params.OriginalJSON()
	original := raw != nil
	if !original {
		var err error
		raw, err = json.Marshal(params)
		if err != nil {
			return nil, err
		}
	}
	doc, err := glimmerReadJSON(string(raw))
	if err != nil {
		return nil, err
	}
	if doc == nil {
		return &glimmerObject{}, nil
	}
	root, ok := doc.(*glimmerObject)
	if !ok {
		return nil, errors.New("tool parameters must be an object")
	}
	if !original {
		// The typed SDK encoder materializes these absent fields.
		if params.Type == "" {
			root.remove("type")
		}
		if params.Properties == nil {
			root.remove("properties")
		}
		if params.Required != nil && !root.has("required") {
			root.set("required", []any{})
		}
	}
	return root, nil
}

func glimmerCompile(params api.ToolFunctionParameters, b *glimmerBudget) (*glimmerSchema, error) {
	root, err := glimmerReadSchema(params)
	if err != nil {
		return nil, err
	}
	finite := b.walk(root)
	if b.err != nil {
		return nil, errors.New("tool schemas exceed the request-wide budget of 65536 work visits")
	}
	if !finite {
		return nil, errors.New("non-finite number in tool schema")
	}
	s := &glimmerSchema{root: root, draft: js.Draft2020, patterns: map[string]*glimmerPattern{}}
	if root.has("$schema") {
		dialect, _ := root.fields["$schema"].(string)
		switch strings.TrimSuffix(dialect, "#") {
		case js.Draft7.String():
			s.draft = js.Draft7
		case js.Draft2019.String():
			s.draft = js.Draft2019
		case js.Draft2020.String():
		default:
			return nil, errors.New("supported JSON Schema drafts are 7, 2019-09 and 2020-12")
		}
		root.remove("$schema")
	}
	if err := glimmerMetaschemas[s.draft].Validate(glimmerPlain(root)); err != nil {
		return nil, glimmerSchemaError(root, s.draft, err)
	}
	anchors := map[string]any{}
	var resources []*glimmerObject
	pending := []any{root}
	for len(pending) > 0 {
		i := len(pending) - 1
		node, _ := pending[i].(*glimmerObject)
		pending = pending[:i]
		if node == nil {
			continue
		}
		resources = append(resources, node)
		if node != root && (node.has("$id") || node.has("$schema")) {
			return nil, errors.New("nested schema identifiers and dialect changes are unsupported")
		}
		if node.has("$dynamicRef") || node.has("$recursiveRef") {
			return nil, errors.New("dynamic and recursive references are unsupported")
		}
		if s.draft != js.Draft7 {
			if a, ok := node.fields["$anchor"].(string); ok {
				anchors[a] = node
			}
		}
		if s.draft == js.Draft2020 {
			if a, ok := node.fields["$dynamicAnchor"].(string); ok {
				anchors[a] = node
			}
		}
		s.children(node, func(child any, _ bool) { pending = append(pending, child) })
		// The coercion generator, unlike the validator, uses both dependency
		// keywords. Resolve these alternate declarations locally as well, but
		// do not count them as validation subresources for this dialect.
		alternative := "dependencies"
		if s.draft == js.Draft7 {
			alternative = "dependentSchemas"
		}
		deps := node.obj(alternative)
		for _, name := range deps.keys {
			if dep, ok := deps.fields[name].(*glimmerObject); ok {
				pending = append(pending, dep)
			}
		}
	}
	for _, node := range resources {
		if err := s.link(node, anchors); err != nil {
			return nil, err
		}
	}
	keys := map[any]bool{nil: true}
	visits := 0
	if err := s.expand(root, anchors, keys, map[*glimmerObject]int{}, 0, &visits); err != nil {
		return nil, err
	}
	variantVisits := 0
	if s.variantCount(root, nil, &variantVisits) > 1023 {
		return nil, errors.New("tool schema exceeds 1023 coercion alternatives")
	}
	coercion := glimmerCoercion{s, b, keys, true}
	coercion.estimate()
	if b.err != nil {
		return nil, errors.New("tool schemas exceed the request-wide budget of 65536 visits during coercion work")
	}
	return s, nil
}

// The embedded dialects check declaration shape, never load user references.
// The actual tool validator needs keyword order and interruptible traversal.
var glimmerMetaschemas = func() map[*js.Draft]*js.Schema {
	c := js.NewCompiler()
	c.UseLoader(js.SchemeURLLoader{})
	c.UseRegexpEngine(glimmerCompileRegex)
	for _, name := range []string{"uri", "uri-reference", "json-pointer", "relative-json-pointer"} {
		c.RegisterFormat(&js.Format{Name: name, Validate: func(any) error { return nil }})
	}
	out := map[*js.Draft]*js.Schema{}
	for _, d := range []*js.Draft{js.Draft7, js.Draft2019, js.Draft2020} {
		out[d] = c.MustCompile(d.String())
	}
	// The pinned Python draft-07 metaschema treats enum as an array; it
	// imposes neither a minimum size nor uniqueness. Only change our private
	// compiled copy, not any application-provided schema.
	enum := out[js.Draft7].Properties["enum"]
	enum.MinItems = nil
	enum.UniqueItems = false
	return out
}()

// When several declarations are invalid, choose the first in metaschema
// order rather than relying on randomized Go map iteration.
var glimmerDraft7Order = strings.Fields(`
 $id $schema $ref $comment title description default readOnly examples
 multipleOf maximum exclusiveMaximum minimum exclusiveMinimum maxLength minLength pattern
 additionalItems items maxItems minItems uniqueItems contains maxProperties minProperties
 required additionalProperties definitions properties patternProperties dependencies
 propertyNames const enum type format contentMediaType contentEncoding if then else allOf anyOf oneOf not
`)

func glimmerSchemaError(root *glimmerObject, draft *js.Draft, err error) error {
	var e *js.ValidationError
	if !errors.As(err, &e) {
		return err
	}
	for len(e.Causes) > 0 {
		if _, ok := e.ErrorKind.(*kind.AnyOf); ok {
			break
		}
		next := e.Causes[0]
		if len(e.Causes) > 1 {
			parent, _ := glimmerPointer(root, e.InstanceLocation)
			if obj, ok := parent.(*glimmerObject); ok {
				keys := obj.keys
				if draft == js.Draft7 && (obj == root || obj.has("type") || obj.has("properties")) {
					keys = glimmerDraft7Order
				}
				ranks := make(map[string]int, len(keys))
				for i, key := range keys {
					ranks[key] = i
				}
				rank := func(child *js.ValidationError) int {
					if len(child.InstanceLocation) > len(e.InstanceLocation) {
						return ranks[child.InstanceLocation[len(e.InstanceLocation)]]
					}
					return -1
				}
				for _, candidate := range e.Causes[1:] {
					if rank(candidate) < rank(next) {
						next = candidate
					}
				}
			}
		}
		e = next
	}
	v, _ := glimmerPointer(root, e.InstanceLocation)
	repr := glimmerRepr(v)
	switch k := e.ErrorKind.(type) {
	case *kind.AnyOf:
		return fmt.Errorf("%s is not valid under any of the given schemas", repr)
	case *kind.Type:
		if len(k.Want) == 2 {
			return fmt.Errorf("%s is not of type 'object', 'boolean'", repr)
		}
		return fmt.Errorf("%s is not of type '%s'", repr, strings.Join(k.Want, "', '"))
	case *kind.MinItems:
		return fmt.Errorf("%s should be non-empty", repr)
	case *kind.UniqueItems:
		return fmt.Errorf("%s has non-unique elements", repr)
	case *kind.Minimum:
		return fmt.Errorf("%s is less than the minimum of %s", repr, k.Want.Num())
	case *kind.ExclusiveMinimum:
		return fmt.Errorf("%s is less than or equal to the minimum of %s", repr, k.Want.Num())
	case *kind.Pattern:
		return fmt.Errorf("%s does not match %s", repr, glimmerRepr(k.Want))
	case *kind.Format:
		return k.Err
	}
	return fmt.Errorf("%s is not valid under any of the given schemas", repr)
}

func glimmerPointer(value any, parts []string) (any, bool) {
	for _, key := range parts {
		switch v := value.(type) {
		case *glimmerObject:
			if !v.has(key) {
				return nil, false
			}
			value = v.fields[key]
		case []any:
			i, err := strconv.Atoi(key)
			if err != nil || i < 0 || i >= len(v) {
				return nil, false
			}
			value = v[i]
		default:
			return nil, false
		}
	}
	return value, true
}

func (s *glimmerSchema) resolve(ref string, anchors map[string]any) (any, error) {
	fragment, local := strings.CutPrefix(ref, "#")
	if !local {
		return nil, errors.New("tool schema references must be local fragments")
	}
	if fragment == "" {
		return s.root, nil
	}
	v, found := anchors[fragment]
	if strings.HasPrefix(fragment, "/") {
		pointer, err := url.PathUnescape(fragment)
		if err != nil {
			pointer = fragment
		}
		parts := strings.Split(pointer[1:], "/")
		for i, part := range parts {
			parts[i] = strings.ReplaceAll(strings.ReplaceAll(part, "~1", "/"), "~0", "~")
		}
		v, found = glimmerPointer(s.root, parts)
	}
	if !found {
		return nil, fmt.Errorf("%s does not exist within %s", glimmerRepr(fragment), glimmerRepr(s.root))
	}
	switch v.(type) {
	case *glimmerObject, bool:
		return v, nil
	}
	return nil, errors.New("tool schema reference must point to a schema")
}

func (s *glimmerSchema) link(node *glimmerObject, anchors map[string]any) error {
	if ref, ok := node.fields["$ref"].(string); ok {
		target, err := s.resolve(ref, anchors)
		if err != nil {
			return err
		}
		node.ref = target
	}
	patterns := node.obj("patternProperties").keys
	if p, ok := node.fields["pattern"].(string); ok {
		patterns = append(patterns, p)
	}
	for _, p := range patterns {
		if s.patterns[p] != nil {
			continue
		}
		re, err := glimmerCompileRegex(p)
		if err != nil {
			return err
		}
		s.patterns[p] = re.(*glimmerPattern)
	}
	return nil
}

// Only schema-bearing keywords create resources. Objects in const, examples
// or vendor metadata must never be treated as declarations.
func (s *glimmerSchema) children(o *glimmerObject, visit func(any, bool)) {
	for _, k := range o.keys {
		v := o.fields[k]
		switch k {
		case "if", "then", "else", "not":
			visit(v, false)
		case "additionalProperties", "propertyNames", "contains":
			visit(v, true)
		case "items":
			if a, ok := v.([]any); ok {
				for _, c := range a {
					visit(c, true)
				}
			} else {
				visit(v, true)
			}
		case "additionalItems":
			if s.draft != js.Draft2020 {
				visit(v, true)
			}
		case "unevaluatedItems", "unevaluatedProperties", "contentSchema":
			if s.draft != js.Draft7 {
				visit(v, k != "contentSchema")
			}
		case "allOf", "anyOf", "oneOf", "prefixItems":
			if k != "prefixItems" || s.draft == js.Draft2020 {
				for _, c := range o.list(k) {
					visit(c, k == "prefixItems")
				}
			}
		case "properties", "patternProperties", "definitions", "$defs", "dependentSchemas", "dependencies":
			if (k == "$defs" || k == "dependentSchemas") && s.draft == js.Draft7 || k == "dependencies" && s.draft != js.Draft7 {
				continue
			}
			m := o.obj(k)
			for _, key := range m.keys {
				child := m.fields[key]
				if _, list := child.([]any); !list {
					visit(child, k != "dependentSchemas" && k != "dependencies")
				}
			}
		}
	}
}

func (s *glimmerSchema) expand(value any, anchors map[string]any, keys map[any]bool, seen map[*glimmerObject]int, depth int, n *int) error {
	(*n)++
	if *n > 4096 {
		return errors.New("tool schema exceeds 4096 expanded schema nodes")
	}
	o, ok := value.(*glimmerObject)
	if !ok {
		return nil
	}
	if prev, exists := seen[o]; exists {
		if prev == depth {
			return errors.New("tool schema contains a non-descending reference cycle")
		}
		return nil
	}
	seen[o] = depth
	defer delete(seen, o)
	for _, k := range []string{"properties", "dependentSchemas", "dependencies"} {
		for _, key := range o.obj(k).keys {
			keys[key] = true
		}
	}
	var err error
	s.children(o, func(v any, descend bool) {
		if err != nil {
			return
		}
		d := depth
		if descend {
			d++
		}
		err = s.expand(v, anchors, keys, seen, d, n)
	})
	if err != nil {
		return err
	}
	// A pointer may target an object outside a schema-bearing keyword. Its
	// nested patterns and local references still use the root's dialect.
	if o.has("$ref") && o.ref == nil || o.has("pattern") || o.has("patternProperties") {
		if err := s.link(o, anchors); err != nil {
			return err
		}
	}
	if o.ref != nil {
		return s.expand(o.ref, anchors, keys, seen, depth, n)
	}
	return nil
}
