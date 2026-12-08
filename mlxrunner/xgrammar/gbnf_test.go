package xgrammar

import "testing"

func TestNULRegexPositions(t *testing.T) {
	for _, tc := range []struct {
		name, schema string
		want         bool
	}{
		{"pattern", `{"pattern":"a\\x00b"}`, true},
		{"pattern property", `{"patternProperties":{"\\u{00}":{"type":"string"}}}`, true},
		{"nested schema", `{"properties":{"path":{"items":{"pattern":"\\0"}}}}`, true},
		{"printable regex escape", `{"pattern":"\\\\0"}`, false},
		{"nonzero Unicode character", `{"pattern":"\\u{01}"}`, false},
		{"description", `{"description":"use \\0"}`, false},
		{"example", `{"examples":[{"pattern":"\\0"}]}`, false},
		{"enum value", `{"enum":[{"patternProperties":{"\\x00":"value"}}]}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tag := `{"type":"structural_tag","format":{"content":{"type":"json_schema","json_schema":` + tc.schema + `}}}`
			if got := hasNULRegex(tag); got != tc.want {
				t.Fatalf("hasNULRegex() = %t, want %t", got, tc.want)
			}
		})
	}
}
