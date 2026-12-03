package renderers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// marshalWithSpaces marshals v to JSON and adds a space after each ':' and ','
// that appears outside of string values. This matches the formatting expected
// by certain model architectures.
func marshalWithSpaces(v any) ([]byte, error) {
	b, err := marshalJSON(v)
	if err != nil {
		return nil, err
	}
	return AddJSONSpaces(b), nil
}

// marshalJSON is json.Marshal without HTML escaping. Chat templates render
// JSON with tojson, which writes <, > and & as is, while encoding/json writes
// them as \u003c, \u003e and \u0026. Disabling escaping on an encoder is not
// enough: ordered maps such as api.ToolPropertiesMap marshal their values with
// json.Marshal, so the escapes are undone on the output instead.
func marshalJSON(v any) ([]byte, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return unescapeHTMLJSON(b), nil
}

// unescapeHTMLJSON rewrites the escapes encoding/json adds for HTML safety
// (\u003c, \u003e, \u0026, \u2028 and \u2029) inside the string values of
// valid JSON as the characters themselves. Other escapes are kept.
func unescapeHTMLJSON(b []byte) []byte {
	if !bytes.Contains(b, []byte(`\u`)) {
		return b
	}
	out := make([]byte, 0, len(b))
	for i := 0; i < len(b); i++ {
		if b[i] != '\\' || i+1 >= len(b) {
			out = append(out, b[i])
			continue
		}
		if b[i+1] == 'u' && i+6 <= len(b) {
			switch string(b[i+2 : i+6]) {
			case "003c":
				out = append(out, '<')
				i += 5
				continue
			case "003e":
				out = append(out, '>')
				i += 5
				continue
			case "0026":
				out = append(out, '&')
				i += 5
				continue
			case "2028":
				out = append(out, "\u2028"...)
				i += 5
				continue
			case "2029":
				out = append(out, "\u2029"...)
				i += 5
				continue
			}
		}
		// keep any other escape, including an escaped backslash, intact
		out = append(out, b[i], b[i+1])
		i++
	}
	return out
}

// AddJSONSpaces adds Python-style separator spaces to compact JSON without
// changing string values or escaping.
func AddJSONSpaces(b []byte) []byte {
	out := make([]byte, 0, len(b)+len(b)/8)
	inStr, esc := false, false
	for _, c := range b {
		if inStr {
			out = append(out, c)
			if esc {
				esc = false
				continue
			}
			if c == '\\' {
				esc = true
				continue
			}
			if c == '"' {
				inStr = false
			}
			continue
		}
		switch c {
		case '"':
			inStr = true
			out = append(out, c)
		case ':':
			out = append(out, ':', ' ')
		case ',':
			out = append(out, ',', ' ')
		default:
			out = append(out, c)
		}
	}
	return out
}

const maxPythonJSONDepth = 64

// PythonJSON renders v like Python's json.dumps(v, ensure_ascii=False),
// indented by indent spaces if indent > 0.
func PythonJSON(v any, indent int) (string, error) {
	sep := ", "
	if indent > 0 {
		sep = ","
	}
	return pythonJSON(v, indent, sep, ": ")
}

// PythonJSONCompact renders v like json.dumps(v, ensure_ascii=False, separators=(",", ":")).
func PythonJSONCompact(v any) (string, error) {
	return pythonJSON(v, 0, ",", ":")
}

func pythonJSON(v any, indent int, sep, colon string) (string, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return "", err
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var render func(int) (string, error)
	render = func(depth int) (string, error) {
		if depth > maxPythonJSONDepth {
			return "", fmt.Errorf("JSON nesting exceeds %d levels", maxPythonJSONDepth)
		}
		token, err := dec.Token()
		if err != nil {
			return "", err
		}
		delim, ok := token.(json.Delim)
		if !ok {
			return pythonScalar(token)
		}
		var parts []string
		for dec.More() {
			var part string
			if indent > 0 {
				part = "\n" + strings.Repeat(" ", indent*(depth+1))
			}
			if delim == '{' {
				key, err := dec.Token()
				if err != nil {
					return "", err
				}
				quoted, _ := pythonScalar(key)
				part += quoted + colon
			}
			value, err := render(depth + 1)
			if err != nil {
				return "", err
			}
			parts = append(parts, part+value)
		}
		end, err := dec.Token()
		if err != nil {
			return "", err
		}
		closing := fmt.Sprint(end)
		if indent > 0 && len(parts) > 0 {
			closing = "\n" + strings.Repeat(" ", indent*depth) + closing
		}
		return delim.String() + strings.Join(parts, sep) + closing, nil
	}
	return render(0)
}

func pythonScalar(token json.Token) (string, error) {
	switch v := token.(type) {
	case nil:
		return "null", nil
	case bool:
		return strconv.FormatBool(v), nil
	case string:
		var b strings.Builder
		b.WriteByte('"')
		for _, r := range v {
			switch r {
			case '"', '\\':
				b.WriteByte('\\')
				b.WriteRune(r)
			case '\b':
				b.WriteString(`\b`)
			case '\f':
				b.WriteString(`\f`)
			case '\n':
				b.WriteString(`\n`)
			case '\r':
				b.WriteString(`\r`)
			case '\t':
				b.WriteString(`\t`)
			default:
				if r < 0x20 {
					fmt.Fprintf(&b, `\u%04x`, r)
				} else {
					b.WriteRune(r)
				}
			}
		}
		b.WriteByte('"')
		return b.String(), nil
	case json.Number:
		if !strings.ContainsAny(string(v), ".eE") {
			if v == "-0" {
				return "0", nil
			}
			return string(v), nil
		}
		n, err := v.Float64()
		if math.IsInf(n, 0) {
			if n < 0 {
				return "-Infinity", nil
			}
			return "Infinity", nil
		}
		if err != nil {
			return "", err
		}
		if a := math.Abs(n); a >= 1e16 || (a != 0 && a < 1e-4) {
			return strconv.FormatFloat(n, 'e', -1, 64), nil
		}
		s := strconv.FormatFloat(n, 'f', -1, 64)
		if !strings.ContainsRune(s, '.') {
			s += ".0"
		}
		return s, nil
	default:
		return "", fmt.Errorf("unsupported JSON value %T", token)
	}
}
