package parsers

import (
	"slices"

	js "github.com/santhosh-tekuri/jsonschema/v6"
)

// Both admission and output walk exactly the same projection and alternative
// generator. During admission all dependencies and patterns are considered;
// no search is performed and the nil key covers an undeclared property.
type glimmerCoercion struct {
	*glimmerSchema
	*glimmerBudget
	keys      map[any]bool
	preflight bool
}

func (c *glimmerCoercion) estimate() {
	c.attempts(func(schema any) bool {
		for k := range c.keys {
			prop := c.property(schema, k)
			for _, t := range []string{"null", "string", "boolean", "integer", "number"} {
				c.declares(prop, t)
			}
			if c.err != nil {
				return false
			}
		}
		return true
	})
}

// Count the product before constructing any projection. Dependency schemas
// used only by coercion can refer to an ancestor without forming a validation
// cycle, so both this walk and the actual generator track their current path.
func (s *glimmerSchema) variantCount(value any, ancestors []*glimmerObject, visits *int) int {
	o, ok := value.(*glimmerObject)
	if !ok || slices.Contains(ancestors, o) {
		return 1
	}
	(*visits)++
	if *visits > glimmerVisits {
		return 1024
	}
	ancestors = append(ancestors, o)
	countChild := func(v any) int { return s.variantCount(v, ancestors, visits) }
	count := 1
	if o.ref != nil {
		count = countChild(o.ref)
		if s.draft == js.Draft7 {
			return count
		}
	}
	for _, branch := range o.list("allOf") {
		count *= countChild(branch)
		if count > 1023 {
			return 1024
		}
	}
	for _, k := range []string{"dependentSchemas", "dependencies"} {
		m := o.obj(k)
		for _, key := range m.keys {
			count *= countChild(m.fields[key])
			if count > 1023 {
				return 1024
			}
		}
	}
	for _, k := range []string{"anyOf", "oneOf"} {
		if !o.has(k) {
			continue
		}
		n := 0
		for _, child := range o.list(k) {
			n += countChild(child)
			if n > 1023 {
				return 1024
			}
		}
		count *= n
		if count > 1023 {
			return 1024
		}
	}
	if o.has("if") {
		count *= countChild(o.fields["if"])*countChild(o.fields["then"]) + countChild(o.fields["else"])
	}
	return min(count, 1024)
}

func (c *glimmerCoercion) attempts(yield func(any) bool) {
	if yield(c.root) {
		c.variants(c.root, nil, yield)
	}
}

func (c *glimmerCoercion) variants(value any, ancestors []*glimmerObject, yield func(any) bool) bool {
	if !c.spend(1) {
		return false
	}
	o, ok := value.(*glimmerObject)
	if !ok || slices.Contains(ancestors, o) {
		return yield(value)
	}
	ancestors = append(ancestors, o)
	var groups [][]any
	if o.ref != nil {
		if c.draft == js.Draft7 {
			return c.variants(o.ref, ancestors, yield)
		}
		groups = append(groups, []any{o.ref})
	}
	for _, branch := range o.list("allOf") {
		groups = append(groups, []any{branch})
	}
	for _, k := range []string{"anyOf", "oneOf"} {
		if o.has(k) {
			groups = append(groups, o.list(k))
		}
	}
	if o.has("if") {
		then, ok := o.fields["then"]
		if !ok {
			then = &glimmerObject{}
		}
		otherwise, ok := o.fields["else"]
		if !ok {
			otherwise = &glimmerObject{}
		}
		groups = append(groups, []any{
			glimmerSingle("allOf", []any{o.fields["if"], then}),
			glimmerSingle("allOf", []any{glimmerSingle("not", o.fields["if"]), otherwise}),
		})
	}
	for _, k := range []string{"dependentSchemas", "dependencies"} {
		m := o.obj(k)
		for _, key := range m.keys {
			_, object := m.fields[key].(*glimmerObject)
			if c.keys[key] && (k != "dependencies" || object) {
				groups = append(groups, []any{m.fields[key]})
			}
		}
	}
	// Only the property-bearing fields of the base are ever projected. Parts
	// lives for the duration of the synchronous yield, never across attempts.
	base := &glimmerObject{}
	for _, k := range []string{"properties", "patternProperties", "additionalProperties"} {
		if o.has(k) {
			base.set(k, o.fields[k])
		}
	}
	parts := make([]any, len(groups)+1)
	parts[0] = base
	var combine func(int) bool
	combine = func(i int) bool {
		if !c.spend(1) {
			return false
		}
		if i == len(groups) {
			return yield(glimmerSingle("allOf", parts))
		}
		for _, choice := range groups[i] {
			if !c.variants(choice, ancestors, func(v any) bool { parts[i+1] = v; return combine(i + 1) }) {
				return false
			}
		}
		return true
	}
	return combine(0)
}

func (c *glimmerCoercion) property(value, key any) *glimmerObject {
	o, ok := value.(*glimmerObject)
	if !c.spend(1) || !ok {
		return &glimmerObject{}
	}
	var pieces []any
	if o.ref != nil {
		ref := c.property(o.ref, key)
		if c.draft == js.Draft7 {
			return ref
		}
		pieces = append(pieces, ref)
	}
	name, known := key.(string)
	props := o.obj("properties")
	matched := known && props.has(name)
	if matched {
		pieces = append(pieces, props.fields[name])
	}
	patterns := o.obj("patternProperties")
	for _, p := range patterns.keys {
		if c.preflight || c.search(p, name) {
			matched = true
			pieces = append(pieces, patterns.fields[p])
		}
		if c.err != nil {
			return &glimmerObject{}
		}
	}
	if (c.preflight || !matched) && o.has("additionalProperties") {
		pieces = append(pieces, o.fields["additionalProperties"])
	}
	for _, k := range []string{"anyOf", "oneOf", "allOf"} {
		if !o.has(k) {
			continue
		}
		var branches []any
		for _, child := range o.list(k) {
			branches = append(branches, c.property(child, key))
			if c.err != nil {
				return &glimmerObject{}
			}
		}
		// Exclusivity applies to the object, not one property.
		if k == "oneOf" {
			k = "anyOf"
		}
		pieces = append(pieces, glimmerSingle(k, branches))
	}
	if len(pieces) == 0 {
		return &glimmerObject{}
	}
	return glimmerSingle("allOf", pieces)
}

func (c *glimmerCoercion) declares(value any, t string) bool {
	o, ok := value.(*glimmerObject)
	if !c.spend(1) || !ok {
		return false
	}
	if c.draft == js.Draft7 && o.ref != nil {
		return c.declares(o.ref, t)
	}
	if o.fields["type"] == t || slices.Contains(o.list("type"), any(t)) {
		return true
	}
	if t == "string" {
		if _, ok := o.fields["const"].(string); ok {
			return true
		}
		for _, v := range o.list("enum") {
			if _, ok := v.(string); ok {
				return true
			}
		}
	}
	if o.ref != nil && c.declares(o.ref, t) {
		return true
	}
	for _, k := range []string{"anyOf", "oneOf", "allOf"} {
		for _, child := range o.list(k) {
			if c.declares(child, t) {
				return true
			}
			if c.err != nil {
				return false
			}
		}
	}
	return false
}
