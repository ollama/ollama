package parsers

import js "github.com/santhosh-tekuri/jsonschema/v6"

// Annotation collection has its own traversal in the Python validator. A
// successful branch can be visited twice; searches share the output deadline.
func (c *glimmerCoercion) evaluatedKeys(schema any, x *glimmerObject, keys map[string]bool) {
	o, ok := schema.(*glimmerObject)
	if !c.spend(1) || !ok {
		return
	}
	collect := func(child any) { c.evaluatedKeys(child, x, keys) }
	if o.ref != nil {
		collect(o.ref)
	}
	for _, k := range []string{"properties", "additionalProperties", "unevaluatedProperties"} {
		if !o.has(k) {
			continue
		}
		if c.draft == js.Draft2019 || k == "properties" {
			child := o.obj(k)
			for _, name := range x.keys {
				if o.fields[k] == true || child.has(name) {
					keys[name] = true
				}
			}
		} else {
			for _, name := range x.keys {
				if c.valid(o.fields[k], x.fields[name]) {
					keys[name] = true
				}
				if c.err != nil {
					return
				}
			}
		}
	}
	patterns := o.obj("patternProperties")
	for _, name := range x.keys {
		if c.matches(patterns, name) {
			keys[name] = true
		}
		if c.err != nil {
			return
		}
	}
	deps := o.obj("dependentSchemas")
	for _, name := range deps.keys {
		if x.has(name) {
			collect(deps.fields[name])
		}
	}
	for _, k := range []string{"allOf", "anyOf", "oneOf"} {
		for _, child := range o.list(k) {
			if c.valid(child, x) {
				collect(child)
			}
			if c.err != nil {
				return
			}
		}
	}
	if o.has("if") {
		if c.valid(o.fields["if"], x) {
			collect(o.fields["if"])
			collect(o.fields["then"])
		} else {
			collect(o.fields["else"])
		}
	}
}

func (c *glimmerCoercion) evaluatedItems(schema any, x []any, indices []bool) {
	o, ok := schema.(*glimmerObject)
	if !ok || c.err != nil {
		return
	}
	collect := func(child any) { c.evaluatedItems(child, x, indices) }
	if c.draft == js.Draft2019 && o.ref != nil {
		collect(o.ref)
	}
	prefix := len(o.list("prefixItems"))
	if o.has("items") {
		tuple, ok := o.fields["items"].([]any)
		if !ok || o.has("additionalItems") || c.draft == js.Draft2020 {
			for i := range indices {
				indices[i] = true
			}
			return
		}
		prefix = len(tuple)
	}
	if c.draft == js.Draft2020 && o.ref != nil {
		collect(o.ref)
	}
	for i := range min(len(x), prefix) {
		indices[i] = true
	}
	if o.has("if") {
		if c.valid(o.fields["if"], x) {
			collect(o.fields["if"])
			collect(o.fields["then"])
		} else {
			collect(o.fields["else"])
		}
	}
	for _, k := range []string{"contains", "unevaluatedItems"} {
		if o.has(k) {
			for i, item := range x {
				if c.valid(o.fields[k], item) {
					indices[i] = true
				}
				if c.err != nil {
					return
				}
			}
		}
	}
	for _, k := range []string{"allOf", "oneOf", "anyOf"} {
		for _, child := range o.list(k) {
			if c.valid(child, x) {
				collect(child)
			}
			if c.err != nil {
				return
			}
		}
	}
}
