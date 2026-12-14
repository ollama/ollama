package parsers

import (
	"strconv"
	"testing"
)

func TestDeepSeekStyleToolDelimitersInJSON(t *testing.T) {
	tests := []struct {
		parser  string
		open    string
		call    string
		jsonEnd string
	}{
		{"deepseek3", deepseekToolCallsBeginTag, deepseekToolCallBeginTag + "say" + deepseekToolSepTag, ""},
		{"cogito", cogitoToolCallsBeginTag, cogitoToolCallBeginTag + "function" + cogitoToolSepTag + "say\n```json\n", "\n```"},
	}
	for _, tt := range tests {
		t.Run(tt.parser, func(t *testing.T) {
			want := `before "雪" ` + deepseekToolCallEndTag + ` \` + deepseekToolCallsEndTag
			first := tt.call + `{"text":` + strconv.Quote(want) + "}" + tt.jsonEnd + deepseekToolCallEndTag
			second := tt.call + `{"text":"second"}` + tt.jsonEnd + deepseekToolCallEndTag
			body := first + second + deepseekToolCallsEndTag + "Tail."
			check := func(t *testing.T, chunks []string) {
				t.Helper()
				p := ParserForName(tt.parser)
				p.Init(nil, nil, nil)
				content, thought, calls, err := p.Add("Lead."+tt.open, false)
				if err != nil || content != "Lead." || thought != "" || len(calls) != 0 {
					t.Fatalf("initial frame: content=%q thinking=%q calls=%v error=%v", content, thought, calls, err)
				}
				for i, part := range chunks {
					text, thought, parsed, err := p.Add(part, i == len(chunks)-1)
					if err != nil || thought != "" {
						t.Fatalf("chunk %d: thinking=%q error=%v", i, thought, err)
					}
					content += text
					calls = append(calls, parsed...)
				}
				if content != "Lead.Tail." || len(calls) != 2 {
					t.Fatalf("content=%q calls=%v", content, calls)
				}
				for i, wantText := range []string{want, "second"} {
					call := calls[i].Function
					if got, _ := call.Arguments.Get("text"); got != wantText || call.Name != "say" || call.Index != i {
						t.Fatalf("call %d: name=%q index=%d text=%#v, want say(%q)", i, call.Name, call.Index, got, wantText)
					}
				}
			}
			for split := 0; split <= len(body); split++ {
				t.Run(strconv.Itoa(split), func(t *testing.T) { check(t, []string{body[:split], body[split:]}) })
			}
			chunks := make([]string, len(body)+1)
			for i := range len(body) {
				chunks[i] = body[i : i+1]
			}
			t.Run("byte-by-byte", func(t *testing.T) { check(t, chunks) })
		})
	}
}
