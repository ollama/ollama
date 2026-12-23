package parsers

import (
	"strconv"
	"unicode/utf8"

	js "github.com/santhosh-tekuri/jsonschema/v6"
)

// Validation follows schema insertion order. jsonschema.iter_errors normally
// stops at the first failure, except that anyOf and oneOf exhaust each failed
// branch until the first match. Only the first error needs to be retained.
type glimmerViolation struct {
	keyword string
	path    []string // added on the way back out of descend
}

type glimmerCheck struct {
	*glimmerCoercion
	all   bool
	first *glimmerViolation
}

func (v *glimmerCheck) fail(keyword string) {
	if v.first == nil {
		v.first = &glimmerViolation{keyword: keyword}
	}
}

func (v *glimmerCheck) done() bool { return v.err != nil || v.first != nil && !v.all }

func (v *glimmerCheck) descend(child, value any, path ...string) bool {
	if v.done() {
		return true
	}
	if err := v.validate(child, value, v.all); err != nil && v.first == nil {
		// jsonschema's false-schema shortcut yields before pushing the path.
		if child != false {
			err.path = append(err.path, path...)
		}
		v.first = err
	}
	return v.done()
}

func (c *glimmerCoercion) valid(schema, value any) bool {
	return c.validate(schema, value, false) == nil && c.err == nil
}

func (c *glimmerCoercion) validate(schema, value any, all bool) *glimmerViolation {
	if schema == false {
		return &glimmerViolation{}
	}
	o, ok := schema.(*glimmerObject)
	if !ok || c.err != nil {
		return nil
	}
	v := glimmerCheck{glimmerCoercion: c, all: all}
	for _, k := range o.keys {
		if c.draft == js.Draft7 && o.ref != nil && k != "$ref" || !c.keyword(k) {
			continue
		}
		if !c.spend(1) {
			break
		}
		v.check(o, k, value)
		if v.done() {
			break
		}
	}
	return v.first
}

func (s *glimmerSchema) keyword(k string) bool {
	switch k {
	case "dependencies":
		return s.draft == js.Draft7
	case "dependentSchemas", "dependentRequired", "unevaluatedItems", "unevaluatedProperties":
		return s.draft != js.Draft7
	case "additionalItems":
		return s.draft != js.Draft2020
	case "prefixItems":
		return s.draft == js.Draft2020
	case "$ref", "type", "const", "enum", "format", "allOf", "anyOf", "oneOf", "if", "not",
		"pattern", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
		"properties", "patternProperties", "additionalProperties", "required", "propertyNames", "minProperties", "maxProperties",
		"items", "contains", "minItems", "maxItems", "uniqueItems":
		return true
	}
	return false
}

func (v *glimmerCheck) check(o *glimmerObject, k string, value any) {
	rule := o.fields[k]
	switch k {
	case "$ref":
		v.descend(o.ref, value)
	case "type":
		if name, ok := rule.(string); ok && glimmerTypeMatches(value, name) {
			return
		}
		for _, t := range o.list(k) {
			if name, ok := t.(string); ok && glimmerTypeMatches(value, name) {
				return
			}
		}
		v.fail(k)
	case "const":
		if v.comparisonKey(value) != v.comparisonKey(rule) {
			v.fail(k)
		}
	case "enum":
		key := v.comparisonKey(value)
		for _, option := range o.list(k) {
			if v.err != nil || key == v.comparisonKey(option) {
				return
			}
		}
		v.fail(k)
	case "allOf":
		for _, branch := range o.list(k) {
			if v.descend(branch, value) {
				return
			}
		}
	case "anyOf", "oneOf":
		matches := 0
		for _, branch := range o.list(k) {
			if v.validate(branch, value, matches == 0) == nil {
				matches++
				if k == "anyOf" {
					break
				}
			}
			if v.err != nil {
				return
			}
		}
		if matches != 1 {
			v.fail(k)
		}
	case "not":
		if v.valid(rule, value) {
			v.fail(k)
		}
	case "if":
		branch := "else"
		if v.valid(rule, value) {
			branch = "then"
		}
		if o.has(branch) {
			v.descend(o.fields[branch], value)
		}
	case "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf":
		if !glimmerNumericCheck(k, value, rule) {
			v.fail(k)
		}
	case "pattern":
		if text, ok := value.(string); ok {
			if p, ok := rule.(string); ok && !v.search(p, text) {
				v.fail(k)
			}
		}
	case "minLength", "maxLength":
		if text, ok := value.(string); ok {
			v.bound(k, utf8.RuneCountInString(text), rule)
		}
	default:
		switch x := value.(type) {
		case *glimmerObject:
			v.object(o, k, x)
		case []any:
			v.array(o, k, x)
		}
	}
}

func (v *glimmerCheck) bound(k string, n int, rule any) {
	op := "minimum"
	if k[:3] == "max" {
		op = "maximum"
	}
	if !glimmerNumericCheck(op, n, rule) {
		v.fail(k)
	}
}

func (c *glimmerCoercion) matches(patterns *glimmerObject, key string) bool {
	for _, p := range patterns.keys {
		if c.search(p, key) {
			return true
		}
		if c.err != nil {
			break
		}
	}
	return false
}

func (v *glimmerCheck) object(o *glimmerObject, k string, x *glimmerObject) {
	rule := o.fields[k]
	switch k {
	case "minProperties", "maxProperties":
		v.bound(k, len(x.keys), rule)
	case "required":
		for _, item := range o.list(k) {
			if key, ok := item.(string); ok && !x.has(key) {
				v.fail(k)
				return
			}
		}
	case "propertyNames":
		for _, key := range x.keys {
			if v.descend(rule, key) {
				return
			}
		}
	case "properties":
		props := o.obj(k)
		for _, key := range props.keys {
			if x.has(key) && v.descend(props.fields[key], x.fields[key], key) {
				return
			}
		}
	case "patternProperties":
		patterns := o.obj(k)
		for _, p := range patterns.keys {
			for _, key := range x.keys {
				if (v.search(p, key) && v.descend(patterns.fields[p], x.fields[key], key)) || v.err != nil {
					return
				}
			}
		}
	case "additionalProperties":
		props, patterns := o.obj("properties"), o.obj("patternProperties")
		for _, key := range x.keys {
			if !props.has(key) && !v.matches(patterns, key) && v.descend(rule, x.fields[key], key) {
				return
			}
		}
	case "unevaluatedProperties":
		keys := map[string]bool{}
		v.evaluatedKeys(o, x, keys)
		for _, key := range x.keys {
			if !keys[key] && v.descend(rule, x.fields[key], key) {
				return
			}
		}
	case "dependencies", "dependentRequired", "dependentSchemas":
		deps := o.obj(k)
		for _, key := range deps.keys {
			if !x.has(key) {
				continue
			}
			if required, ok := deps.fields[key].([]any); ok {
				for _, item := range required {
					if name, ok := item.(string); ok && !x.has(name) {
						v.fail(k)
						if v.done() {
							return
						}
					}
				}
			} else if v.descend(deps.fields[key], x) {
				return
			}
		}
	}
}

func (v *glimmerCheck) array(o *glimmerObject, k string, x []any) {
	rule := o.fields[k]
	switch k {
	case "minItems", "maxItems":
		v.bound(k, len(x), rule)
	case "uniqueItems":
		if rule != true {
			return
		}
		seen := map[string]bool{}
		for _, item := range x {
			key := v.comparisonKey(item)
			if v.err != nil {
				return
			}
			if seen[key] {
				v.fail(k)
				return
			}
			seen[key] = true
		}
	case "prefixItems", "items", "additionalItems":
		if tuple, ok := rule.([]any); ok {
			for i, child := range tuple {
				if i >= len(x) || v.descend(child, x[i], strconv.Itoa(i)) {
					return
				}
			}
			return
		}
		start := 0
		if k == "additionalItems" {
			tuple, ok := o.fields["items"].([]any)
			if !ok {
				return
			}
			start = len(tuple)
		} else if v.draft == js.Draft2020 {
			start = len(o.list("prefixItems"))
		}
		if rule == false && (k == "additionalItems" || v.draft == js.Draft2020) && len(x) > start {
			v.fail(k)
			return
		}
		for i := start; i < len(x); i++ {
			if v.descend(rule, x[i], strconv.Itoa(i)) {
				return
			}
		}
	case "contains":
		hits := 0
		for _, item := range x {
			if v.valid(rule, item) {
				hits++
				if v.draft == js.Draft7 {
					return
				}
				if o.has("maxContains") && !glimmerNumericCheck("maximum", hits, o.fields["maxContains"]) {
					v.fail("maxContains")
					return
				}
			}
			if v.err != nil {
				return
			}
		}
		if v.draft != js.Draft7 && o.has("minContains") {
			if glimmerNumericCheck("minimum", hits, o.fields["minContains"]) {
				return
			}
			if hits > 0 {
				v.fail("minContains")
				return
			}
		}
		if hits == 0 {
			v.fail(k)
		}
	case "unevaluatedItems":
		evaluated := make([]bool, len(x))
		v.evaluatedItems(o, x, evaluated)
		for _, ok := range evaluated {
			if !ok {
				v.fail(k)
				return
			}
		}
	}
}
