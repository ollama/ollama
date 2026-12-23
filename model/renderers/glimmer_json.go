package renderers

import (
	"bytes"
	"encoding/json"
	"maps"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/internal/toolargs"
)

// Use the declaration, not the validator's normalized schema. In 1.0 omitted,
// null and {} have three different renderings. In 1.5 all three receive the
// closed empty-object default.
func (r *GlimmerRenderer) toolParameters(p api.ToolFunctionParameters) (string, error) {
	raw := p.OriginalJSON()
	if raw == nil {
		// Constructed or edited SDK tools have no usable raw declaration. The
		// ordinary API encoder invents type:"" and properties:null for them.
		fields := orderedmap.New[string, any]()
		if p.Type != "" {
			fields.Set("type", p.Type)
		}
		if p.Defs != nil {
			fields.Set("$defs", p.Defs)
		}
		if p.Items != nil {
			fields.Set("items", p.Items)
		}
		if p.Required != nil {
			fields.Set("required", p.Required)
		}
		if p.Properties != nil {
			fields.Set("properties", p.Properties)
		}
		for _, k := range slices.Sorted(maps.Keys(p.Extra)) {
			fields.Set(k, p.Extra[k])
		}
		if fields.Len() == 0 {
			fields.Set("type", "object")
			fields.Set("properties", api.NewToolPropertiesMap())
		}
		var err error
		raw, err = json.Marshal(fields)
		if err != nil {
			return "", err
		}
	}
	return glimmerJSON(raw, r.v15)
}

// The bundled 1.0 template only defaults absent descriptions. The 1.5
// template defaults falsey ones too, then optionally renders a deferred stub.
func (r *GlimmerRenderer) toolDescription(fn api.ToolFunction, deferred bool) (string, error) {
	var description any = fn.Description
	if fn.Description == "" && len(fn.DescriptionValue) != 0 {
		dec := json.NewDecoder(bytes.NewReader(fn.DescriptionValue))
		dec.UseNumber()
		v, err := glimmerJSONValue(dec)
		if err != nil {
			return "", err
		}
		if !r.v15 || toolargs.PythonTruthy(v) {
			description = v
		}
	}
	if deferred {
		// Jinja's ~ converts containers to their Python representation
		// before tojson. Even a missing description contributes one space.
		const note = "[deferred: use tool_search to load full schema]"
		var mode string
		if raw := r.TemplateKwargs["deferred_render_mode"]; len(raw) > 0 {
			_ = json.Unmarshal(raw, &mode)
		}
		if mode == "tool_name_only" {
			return pythonScalar(note)
		}
		text, isString := description.(string)
		if !isString {
			var b strings.Builder
			writeGlimmerValue(&b, description, true)
			text = b.String()
		}
		return pythonScalar(text + " " + note)
	}
	if s, ok := description.(string); ok {
		return pythonScalar(s)
	}
	var b strings.Builder
	writeGlimmerJSON(&b, description)
	return b.String(), nil
}

// Like Transformers' tojson, retain object order, the last value of a repeated
// key, and the distinction between integers and floats. Do not apply the
// generic renderer's 64-level cutoff to already-decoded Muse inputs.
func glimmerJSON(raw json.RawMessage, closeSchema bool) (string, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	value, err := glimmerJSONValue(dec)
	if err != nil {
		return "", err
	}
	if closeSchema {
		fields, _ := value.(*orderedmap.Map[string, any])
		if fields.Len() == 0 {
			return `{"type": "object", "properties": {}, "additionalProperties": false}`, nil
		}
		if _, ok := fields.Get("additionalProperties"); !ok {
			fields.Set("additionalProperties", false)
		}
	}
	var sb strings.Builder
	sb.Grow(len(raw))
	writeGlimmerJSON(&sb, value)
	return sb.String(), nil
}

func glimmerJSONValue(dec *json.Decoder) (any, error) {
	token, err := dec.Token()
	if err != nil {
		return nil, err
	}
	delim, ok := token.(json.Delim)
	if !ok {
		return token, nil
	}
	var list []any
	var fields *orderedmap.Map[string, any]
	if delim == '{' {
		fields = orderedmap.New[string, any]()
	}
	for dec.More() {
		var key json.Token
		if fields != nil {
			key, err = dec.Token()
			if err != nil {
				return nil, err
			}
		}
		child, err := glimmerJSONValue(dec)
		if err != nil {
			return nil, err
		}
		if fields != nil {
			fields.Set(key.(string), child)
		} else {
			list = append(list, child)
		}
	}
	_, err = dec.Token()
	if fields != nil {
		return fields, err
	}
	return list, err
}

func writeGlimmerJSON(sb *strings.Builder, value any) { writeGlimmerValue(sb, value, false) }

func writeGlimmerValue(sb *strings.Builder, value any, repr bool) {
	switch v := value.(type) {
	case *orderedmap.Map[string, any]:
		sb.WriteByte('{')
		first := true
		for key, child := range v.All() {
			if !first {
				sb.WriteString(", ")
			}
			first = false
			writeGlimmerValue(sb, key, repr)
			sb.WriteString(": ")
			writeGlimmerValue(sb, child, repr)
		}
		sb.WriteByte('}')
	case []any:
		sb.WriteByte('[')
		for i, child := range v {
			if i != 0 {
				sb.WriteString(", ")
			}
			writeGlimmerValue(sb, child, repr)
		}
		sb.WriteByte(']')
	default:
		if repr {
			switch value := v.(type) {
			case nil:
				sb.WriteString("None")
				return
			case bool:
				if value {
					sb.WriteString("True")
				} else {
					sb.WriteString("False")
				}
				return
			case string:
				sb.WriteString(toolargs.PythonStringRepr(value))
				return
			}
		}
		// Decoder.Token supplies only valid JSON scalars here.
		s, _ := pythonScalar(v)
		sb.WriteString(s)
	}
}
