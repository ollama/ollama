package template

import (
	"bytes"
	"encoding/json"
)

// marshalJSON is json.Marshal without HTML escaping. Chat templates render
// JSON with tojson, which writes <, > and & as is, while encoding/json writes
// them as \u003c, \u003e and \u0026. Turning escaping off on an encoder is
// not enough, because ordered maps such as api.ToolPropertiesMap marshal
// their values with json.Marshal, so the escapes are undone on the output.
func marshalJSON(v any) ([]byte, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return unescapeHTMLJSON(b), nil
}

// unescapeHTMLJSON rewrites the escapes encoding/json adds for HTML safety
// (\u003c, \u003e, \u0026, \u2028 and \u2029) as the characters themselves.
// Every other escape, including an escaped backslash, is kept.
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
			var r string
			switch string(b[i+2 : i+6]) {
			case "003c":
				r = "<"
			case "003e":
				r = ">"
			case "0026":
				r = "&"
			case "2028":
				r = "\u2028"
			case "2029":
				r = "\u2029"
			}
			if r != "" {
				out = append(out, r...)
				i += 5
				continue
			}
		}

		out = append(out, b[i], b[i+1])
		i++
	}
	return out
}
