package parsers

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
)

func (cache *glimmerSchemas) arguments(fn api.ToolFunction, values []glimmerArgument) (api.ToolCallFunctionArguments, error) {
	args := api.NewToolCallFunctionArguments()
	s, err := cache.schema(fn)
	if err != nil {
		return args, err
	}
	keys := make(map[any]bool, len(values))
	for _, a := range values {
		if keys[a.key] {
			return args, errors.New("Malformed ATEM tool call")
		}
		keys[a.key] = true
	}
	c := glimmerCoercion{s, &cache.output, keys, false}
	var accepted *glimmerObject
	var last error
	index := 0
	c.attempts(func(schema any) bool {
		if index >= 1024 {
			last = errors.New("Tool argument coercion exceeded 1024 schema alternatives")
			return false
		}
		index++
		candidate := &glimmerObject{}
		for _, a := range values {
			candidate.set(a.key, c.coerce(schema, a))
			if c.err != nil {
				return false
			}
		}
		// Reject nonfinite containers only after charging the entire argument
		// walk. A later alternative can legitimately select the original text.
		if !c.walk(candidate) {
			last = fmt.Errorf("Tool %s returned invalid arguments", glimmerRepr(fn.Name))
			return c.err == nil
		}
		if e := c.validate(s.root, candidate, false); e != nil {
			keyword := "None"
			if e.keyword != "" {
				keyword = glimmerRepr(e.keyword)
			}
			slices.Reverse(e.path)
			last = fmt.Errorf("Tool %s arguments violate %s at /%s", glimmerRepr(fn.Name), keyword, strings.Join(e.path, "/"))
			return c.err == nil
		}
		accepted = candidate
		return false
	})
	if c.err != nil {
		return args, c.err
	}
	if accepted == nil {
		if last == nil {
			last = fmt.Errorf("Tool %s has no valid argument schema", glimmerRepr(fn.Name))
		}
		return args, last
	}
	for _, a := range values {
		v := accepted.fields[a.key]
		args.Set(a.key, glimmerPlain(v))
		switch v.(type) {
		case *glimmerObject, []any:
			if err := args.SetJSONOrder(a.key, []byte(glimmerJSONConstants(glimmerTrim(a.value)))); err != nil {
				return api.NewToolCallFunctionArguments(), err
			}
		}
	}
	return args, nil
}

func (c *glimmerCoercion) coerce(schema any, arg glimmerArgument) any {
	prop := c.property(schema, arg.key)
	raw := arg.value
	stripped := glimmerTrim(raw)
	if stripped == "null" && c.declares(prop, "null") && c.valid(prop, nil) {
		return nil
	}
	if c.declares(prop, "string") && c.valid(prop, raw) {
		return raw
	}
	if c.declares(prop, "boolean") {
		switch strings.ToLower(stripped) {
		case "true":
			return true
		case "false":
			return false
		}
	}
	if c.err != nil {
		return nil
	}
	v, err := glimmerReadJSON(glimmerJSONConstants(stripped))
	if err != nil {
		if err == errGlimmerDeep {
			c.err = err
			return nil
		}
		numeric := c.declares(prop, "integer") || c.declares(prop, "number")
		if !numeric || !glimmerNumber.MatchString(stripped) {
			return raw
		}
		var ok bool
		v, ok = glimmerNumeric(stripped)
		if !ok {
			return raw
		}
	}
	// A quoted JSON string is not a request to remove quotes. Non-finite
	// scalar values can be text; non-finite numbers inside containers cannot.
	switch v.(type) {
	case string, float64:
		return raw
	}
	return v
}
