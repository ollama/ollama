package toolargs

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"

	"github.com/ollama/ollama/internal/orderedmap"
)

// PythonStringRepr quotes a string as it appears inside a Python container
// or diagnostic. Unlike JSON, repr chooses its delimiter and escapes
// non-printable Unicode code points, including non-breaking spaces.
func PythonStringRepr(x string) string {
	quote := '\''
	if strings.Contains(x, "'") && !strings.Contains(x, `"`) {
		quote = '"'
	}
	var b strings.Builder
	b.WriteRune(quote)
	for _, r := range x {
		switch r {
		case quote, '\\':
			b.WriteByte('\\')
			b.WriteRune(r)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			switch {
			case unicode.IsPrint(r):
				b.WriteRune(r)
			case r <= 255:
				fmt.Fprintf(&b, `\x%02x`, r)
			case r <= 65535:
				fmt.Fprintf(&b, `\u%04x`, r)
			default:
				fmt.Fprintf(&b, `\U%08x`, r)
			}
		}
	}
	b.WriteRune(quote)
	return b.String()
}

// PythonTruthy tests values produced by encoding/json and the ordered tool
// schema reader. Jinja tests arbitrary JSON values as booleans, so even
// the nonempty string "false" is true, while empty arrays and objects are not.
func PythonTruthy(value any) bool {
	switch v := value.(type) {
	case nil:
		return false
	case bool:
		return v
	case string:
		return v != ""
	case map[string]any:
		return len(v) != 0
	case float64:
		return v != 0
	case *orderedmap.Map[string, any]:
		return v.Len() != 0
	case []any:
		return len(v) != 0
	case json.Number:
		n, _ := v.Float64()
		return n != 0
	default:
		return true
	}
}
