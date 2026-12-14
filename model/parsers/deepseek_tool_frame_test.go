package parsers

import (
	"strconv"
	"testing"
)

var deepSeekStyleToolTestCases = []struct {
	parser  string
	open    string
	call    string
	jsonEnd string
}{
	{"deepseek3", deepseekToolCallsBeginTag, deepseekToolCallBeginTag + "say" + deepseekToolSepTag, ""},
	{"cogito", cogitoToolCallsBeginTag, cogitoToolCallBeginTag + "function" + cogitoToolSepTag + "say\n```json\n", "\n```"},
}

func TestDeepSeekStyleToolDelimitersInJSON(t *testing.T) {
	for _, tt := range deepSeekStyleToolTestCases {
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

func TestDeepSeekStyleToolListRecovery(t *testing.T) {
	const end = deepseekToolCallEndTag + deepseekToolCallsEndTag
	for _, tt := range deepSeekStyleToolTestCases {
		t.Run(tt.parser, func(t *testing.T) {
			t.Run("malformed quote at EOF", func(t *testing.T) {
				for _, payload := range []string{`{"text":"unterminated}`, `{"text":"closed"}"`} {
					for _, tail := range []string{"Tail.", `A 3/4" bolt.`} {
						p := ParserForName(tt.parser)
						p.Init(nil, nil, nil)
						input := tt.open + tt.call + payload + tt.jsonEnd + end + tail
						content, _, calls, err := p.Add(input, true)
						if err != nil || content != tail || len(calls) != 0 {
							t.Fatalf("payload=%q content=%q calls=%v error=%v, want %q and no calls", payload, content, calls, err, tail)
						}
					}
				}
			})
			t.Run("valid payload without wrapper", func(t *testing.T) {
				p := ParserForName(tt.parser)
				p.Init(nil, nil, nil)
				input := tt.open + tt.call + `{"text":` + strconv.Quote("literal "+end+" after") + "}" + tt.jsonEnd
				content, _, calls, err := p.Add(input, true)
				if err != nil || content != "" || len(calls) != 0 {
					t.Fatalf("content=%q calls=%v error=%v, want no content or calls", content, calls, err)
				}
			})
			t.Run("close before incomplete call in the next list", func(t *testing.T) {
				p := ParserForName(tt.parser)
				p.Init(nil, nil, nil)
				_, _, calls, err := p.Add(tt.open, false)
				if err != nil || len(calls) != 0 {
					t.Fatalf("initial list returned calls=%v error=%v", calls, err)
				}
				content, _, calls, err := p.Add(deepseekToolCallsEndTag+"Between."+tt.open+tt.call+`{"text":`, false)
				if err != nil || content != "Between." || len(calls) != 0 {
					t.Fatalf("between lists: content=%q calls=%v error=%v", content, calls, err)
				}
				_, _, calls, err = p.Add(`"second"}`+tt.jsonEnd+end, true)
				if err != nil || len(calls) != 1 {
					t.Fatalf("second list returned calls=%v error=%v", calls, err)
				}
			})
		})
	}
}
