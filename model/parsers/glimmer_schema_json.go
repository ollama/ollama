package parsers

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/internal/toolargs"
)

// A schema and an argument object both need insertion order. Assignment of a
// duplicate replaces the value without moving the key, as in json.loads.
type glimmerObject struct {
	keys   []string
	fields map[string]any
	ref    any // resolved target, only on schema objects
}

func (o *glimmerObject) set(k string, v any) {
	if o.fields == nil {
		o.fields = make(map[string]any)
	}
	if !o.has(k) {
		o.keys = append(o.keys, k)
	}
	o.fields[k] = v
}

func (o *glimmerObject) remove(k string) {
	if i := slices.Index(o.keys, k); i >= 0 {
		o.keys = slices.Delete(o.keys, i, i+1)
		delete(o.fields, k)
	}
}

func (o *glimmerObject) has(k string) bool { _, ok := o.fields[k]; return ok }

func (o *glimmerObject) obj(k string) *glimmerObject {
	if m, ok := o.fields[k].(*glimmerObject); ok {
		return m
	}
	return &glimmerObject{}
}

func (o *glimmerObject) list(k string) []any { a, _ := o.fields[k].([]any); return a }

func glimmerSingle(k string, v any) *glimmerObject { o := &glimmerObject{}; o.set(k, v); return o }

// Token, unlike Decode into interface{}, retains key order and integer text.
func glimmerReadJSON(text string) (any, error) {
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	v, err := glimmerReadValue(dec, 0)
	if err != nil {
		return nil, err
	}
	if _, err = dec.Token(); err != io.EOF {
		return nil, errors.New("trailing JSON data")
	}
	return v, nil
}

var errGlimmerDeep = errors.New("Tool parameter JSON is nested too deeply")

func glimmerReadValue(dec *json.Decoder, depth int) (any, error) {
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch x := tok.(type) {
	case json.Number:
		v, ok := glimmerNumeric(x.String())
		if !ok {
			return nil, errors.New("invalid number")
		}
		return v, nil
	case json.Delim:
		if depth >= 65536 {
			return nil, errGlimmerDeep
		}
		var obj *glimmerObject
		arr := []any{}
		if x == '{' {
			obj = &glimmerObject{}
		}
		for dec.More() {
			var key string
			if obj != nil {
				k, err := dec.Token()
				if err != nil {
					return nil, err
				}
				key = k.(string)
			}
			value, err := glimmerReadValue(dec, depth+1)
			if err != nil {
				return nil, err
			}
			if obj != nil {
				obj.set(key, value)
			} else {
				arr = append(arr, value)
			}
		}
		_, err = dec.Token()
		if obj != nil {
			return obj, err
		}
		return arr, err
	}
	return tok, nil
}

func glimmerPlain(value any) any {
	switch v := value.(type) {
	case *glimmerObject:
		m := make(map[string]any, len(v.keys))
		for _, k := range v.keys {
			m[k] = glimmerPlain(v.fields[k])
		}
		return m
	case []any:
		a := make([]any, len(v))
		for i, item := range v {
			a[i] = glimmerPlain(item)
		}
		return a
	}
	return value
}

// Match repr for declaration diagnostics and tool names, not argument data.
func glimmerRepr(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case bool:
		if x {
			return "True"
		}
		return "False"
	case string:
		return toolargs.PythonStringRepr(x)
	case []any:
		a := make([]string, len(x))
		for i, item := range x {
			a[i] = glimmerRepr(item)
		}
		return "[" + strings.Join(a, ", ") + "]"
	case *glimmerObject:
		a := make([]string, len(x.keys))
		for i, k := range x.keys {
			a[i] = glimmerRepr(k) + ": " + glimmerRepr(x.fields[k])
		}
		return "{" + strings.Join(a, ", ") + "}"
	}
	return fmt.Sprint(v)
}

var glimmerNumber = regexp.MustCompile(`^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$`)

func glimmerNumeric(s string) (any, bool) {
	if strings.ContainsAny(s, ".eE") {
		f, err := strconv.ParseFloat(s, 64)
		if math.IsInf(f, 0) {
			return f, true
		}
		if err != nil {
			return nil, false
		}
		// Python's JSON encoder preserves the distinction between 10 and 10.0.
		format := byte('f')
		if a := math.Abs(f); a >= 1e16 || a > 0 && a < 1e-4 {
			format = 'e'
		}
		text := strconv.FormatFloat(f, format, -1, 64)
		if format == 'f' && !strings.Contains(text, ".") {
			text += ".0"
		}
		return json.Number(text), true
	}
	if len(strings.TrimLeft(s, "+-")) > 4300 {
		return nil, false
	}
	if i, err := strconv.Atoi(s); err == nil {
		return i, true
	}
	sign := ""
	if strings.HasPrefix(s, "-") {
		sign = "-"
	}
	digits := strings.TrimLeft(strings.TrimLeft(s, "+-"), "0")
	if digits == "" {
		return 0, true
	}

	return json.Number(sign + digits), true
}

// json.loads accepts three extra constants. Replace only whole, unquoted
// values with a syntactically valid overflow; malformed JSON still falls back
// to text, and a later duplicate object key can replace an earlier infinity.
var glimmerConstants = regexp.MustCompile(`"(?:[^"\\]|\\.)*"|(?:^|[\[,:])\s*(?:-?Infinity|NaN)`)

func glimmerJSONConstants(s string) string {
	if !strings.Contains(s, "NaN") && !strings.Contains(s, "Infinity") {
		return s
	}
	return glimmerConstants.ReplaceAllStringFunc(s, func(m string) string {
		if m[0] == '"' {
			return m
		}
		// Keep any trailing digits separate so NaN0 is still malformed.
		return m[:strings.IndexAny(m, "-NI")] + "1e400 "
	})
}
