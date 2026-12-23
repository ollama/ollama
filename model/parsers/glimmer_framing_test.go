package parsers

import (
	"strings"
	"testing"
)

// A pending line, tag, or run of boundary whitespace must not copy its
// entire prefix on every callback. Exercise the outer byte assembler too.
func TestGlimmerEventsLongHold(t *testing.T) {
	const invoke = `<atem:invoke name="demo">`
	for _, tc := range []struct {
		name, prefix, unit, suffix string
		header                     bool
	}{
		{"recipient", " to=", "a", glimmerMessageTag + "answer", true},
		{"constraint", " to=user constrain=", "Z", glimmerMessageTag + "answer", true},
		{"spaces", "hello", " ", "world", false},
		{"fence", "```", "z", "\nend\n```", false},
		{"padding", glimmerInvoke, " ", `name="f">`, false},
		{"after-attribute", `<atem:invoke name="x"`, " ", ">", false},
		{"parameter-padding", invoke + `<atem:parameter name="q">x` + glimmerParamEnd, " ", glimmerInvokeEnd, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := tc.prefix + strings.Repeat(tc.unit, 4096) + tc.suffix
			want := raw
			if tc.header {
				want = "answer"
			}
			n := testing.AllocsPerRun(2, func() {
				p := &GlimmerParser{}
				p.Init(nil, nil, nil)
				var out strings.Builder
				for i := 0; i <= len(raw); i++ {
					events, err := p.AddEvents(raw[i:min(i+1, len(raw))], i == len(raw))
					if err != nil {
						t.Fatal(err)
					}
					for _, d := range events {
						if d.Content == "" || d.Thinking != "" || len(d.ToolCalls) > 0 {
							t.Fatalf("unexpected event at %d", i)
						}
						out.WriteString(d.Content)
					}
				}
				if out.String() != want {
					t.Fatalf("wanted %d bytes, got %d", len(want), out.Len())
				}
			})
			if n > 256 {
				t.Fatalf("%.0f allocations for a pending span", n)
			}
		})
	}
}
