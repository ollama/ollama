package parsers

import (
	"reflect"
	"testing"

	"github.com/ollama/ollama/api"
)

const (
	glimmerToUser = " to=user" + glimmerMessageTag
	glimmerToSelf = " to=self" + glimmerMessageTag
	glimmerNext   = glimmerEndMessageTag + glimmerAssistantHeaderPrefix
)

func TestGlimmerEventsChannelOrder(t *testing.T) {
	parts := []string{glimmerToUser + "One", glimmerNext + glimmerToSelf + "Two", glimmerNext + glimmerToUser + "Three"}
	for _, renderer := range []string{"glimmer", "glimmer-1.5"} {
		p := ParserForRenderer("glimmer", renderer).(*GlimmerParser)
		for _, show := range []bool{true, false} {
			var want []api.Message
			want = append(want, api.Message{Content: "One"})
			if show {
				want = append(want, api.Message{Thinking: "Two"})
			}
			want = append(want, api.Message{Content: "\n\nThree"})
			p.Init(nil, nil, &api.ThinkValue{Value: show})
			got, err := p.AddEvents(parts[0]+parts[1]+parts[2], false)
			if err != nil || !reflect.DeepEqual(got, want) {
				t.Fatalf("%s show=%t: got %#v, %v; want %#v", renderer, show, got, err, want)
			}
			for range 2 {
				if tail, err := p.AddEvents("", true); err != nil || len(tail) != 0 {
					t.Fatalf("unexpected tail: %v, %v", tail, err)
				}
			}
			p.Init(nil, nil, &api.ThinkValue{Value: show})
			for i, s := range parts {
				got, err := p.AddEvents(s, i == len(parts)-1)
				if !show && i == 1 {
					if err != nil || len(got) != 0 {
						t.Fatalf("hidden thought: %v, %v", got, err)
					}
					continue
				}
				if err != nil || !reflect.DeepEqual(got, want[:1]) {
					t.Fatalf("step %d: got %#v, %v; want %#v", i, got, err, want[:1])
				}
				want = want[1:]
			}
		}
	}
}

func TestGlimmerEventsEndFollowedByProse(t *testing.T) {
	for _, tc := range []struct {
		input string
		want  []api.Message
	}{
		{glimmerToSelf + "first   " + glimmerEndMessageTag + "  more  ", []api.Message{{Thinking: "first"}, {Thinking: "     more"}, {Thinking: "  "}}},
		{glimmerToSelf + "first   " + glimmerEndMessageTag + "  more" + glimmerToUser + "literal", []api.Message{{Thinking: "first"}, {Thinking: "     more" + glimmerToUser + "literal"}}},
		{glimmerToSelf + "first   " + glimmerEndMessageTag + "  " + glimmerToUser + "next", []api.Message{{Thinking: "first"}, {Thinking: "   "}, {Content: "next"}}},
	} {
		p := &GlimmerParser{}
		p.Init(nil, nil, nil)
		got, err := p.AddEvents(tc.input, true)
		if err != nil || !reflect.DeepEqual(got, tc.want) {
			t.Errorf("input %q: got %#v, %v; want %#v", tc.input, got, err, tc.want)
		}
	}
}

func TestGlimmerEventsPreparedTurn(t *testing.T) {
	p := &GlimmerParser{}
	tools := []api.Tool{glimmerTestTool("lookup", nil)}
	p.Init(tools, nil, nil)
	if err := p.PrepareTools(); err != nil {
		t.Fatal(err)
	}
	// Admission and validation must share the same compiled declaration.
	tools[0].Function.Parameters.Type = "not-a-type"
	if err := p.PrepareTools(); err != nil {
		t.Fatal(err)
	}
	p.SetPreamble(glimmerToSelf)
	got, err := p.AddEvents("thought"+glimmerNext+" to=lookup"+glimmerMessageTag+glimmerTestATEM("lookup", ""), true)
	if err != nil || len(got) != 2 || got[0].Thinking != "thought" || len(got[1].ToolCalls) != 1 || got[1].ToolCalls[0].Function.Name != "lookup" {
		t.Fatalf("got %v, %v", got, err)
	}
	p.Init(tools, nil, nil)
	if err := p.PrepareTools(); err == nil {
		t.Fatal("did not reject unused schema on next turn")
	}
	for _, stream := range []bool{false, true} {
		for _, prefix := range []string{"", glimmerToSelf, "prose" + glimmerToSelf, glimmerToUser + glimmerNext + glimmerToSelf} {
			p.Init(nil, nil, nil)
			p.SetResponseMode(stream, "stop")
			p.SetPreamble(prefix)
			got, err := p.AddEvents("text", true)
			want := api.Message{Content: "text"}
			if prefix == glimmerToSelf {
				want = api.Message{Thinking: "text"}
			}
			if err != nil || !reflect.DeepEqual(got, []api.Message{want}) {
				t.Fatalf("stream %v prefix %q: got %v, %v", stream, prefix, got, err)
			}
		}
	}
}

func TestGlimmerEventsPartialEOF(t *testing.T) {
	for _, tc := range []struct{ suffix, feed, finish string }{
		{" <|sta", "answer", ""},
		{" to=", "answer", " to="},
		{" <|unknown|>", "answer <|unknown|>", ""},
		{" <", "answer", " <"},
	} {
		for _, stream := range []bool{false, true} {
			p := &GlimmerParser{}
			p.Init(nil, nil, nil)
			p.SetResponseMode(stream, "stop")
			text := "answer" + tc.suffix
			want := []string{tc.feed, tc.finish}
			if !stream {
				want = []string{"", text}
			}
			for i, s := range []string{text, ""} {
				got, err := p.AddEvents(s, i == 1)
				var expected []api.Message
				if want[i] != "" {
					expected = []api.Message{{Content: want[i]}}
				}
				if err != nil || !reflect.DeepEqual(got, expected) {
					t.Fatalf("stream %v, %q step %d: got %v, %v; want %v", stream, text, i, got, err, expected)
				}
			}
		}
	}
}

func TestGlimmerEventsQuotedInvokeClose(t *testing.T) {
	const open = `<atem:invoke name="demo">`
	const param = `<atem:parameter name="q">` + glimmerEndMessageTag + glimmerToSelf + `literal` + glimmerParamEnd
	p := &GlimmerParser{}
	p.Init(nil, nil, nil)
	for i, tc := range []struct {
		chunk string
		want  []api.Message
	}{
		{glimmerToUser + open + param + "</atem:invoke", []api.Message{{Content: open}}},
		{">", []api.Message{{Content: param}, {Content: glimmerInvokeEnd}}},
		{"!", []api.Message{{Content: "!"}}},
		{"", nil},
	} {
		got, err := p.AddEvents(tc.chunk, i == 3)
		if err != nil || !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("step %d got %v, %v; want %v", i, got, err, tc.want)
		}
	}
}

func TestGlimmerEventsPendingFenceLine(t *testing.T) {
	for _, code := range []string{"`q`", "``q``", "~q~"} {
		for _, split := range []bool{false, true} {
			p := &GlimmerParser{}
			p.Init(nil, nil, nil)
			parts := []string{glimmerToSelf + "Use\n" + code, glimmerEndMessageTag}
			want := [][]api.Message{{{Thinking: "Use\n" + code}}, nil}
			if split {
				parts = []string{glimmerToSelf + "Use\n" + code[:1], code[1:], glimmerEndMessageTag[:4], glimmerEndMessageTag[4:]}
				want = [][]api.Message{{{Thinking: "Use"}}, nil, nil, {{Thinking: "\n" + code}}}
			}
			for i, s := range parts {
				got, err := p.AddEvents(s, false)
				if err != nil || !reflect.DeepEqual(got, want[i]) {
					t.Errorf("split %t %q step %d: got %v, %v; want %v", split, code, i, got, err, want[i])
				}
			}
		}
	}
}

func TestGlimmerEventsStopEvidence(t *testing.T) {
	const partial = `<atem:invoke name="lookup"><atem:parameter name="q">x`
	const complete = `<atem:invoke name="lookup"></atem:invoke>`
	const malformed = glimmerATEMCallsOpen + glimmerATEMCallsClose
	const invalid = "Incomplete ATEM tool call"
	stop, none, native := "STOP", "", glimmerEndTurnTag
	stops := []string{stop}
	p := &GlimmerParser{}
	for _, tc := range []struct {
		name, finish string
		stops        []string
		matched      *string
		last         string
		wantErr      string
		incomplete   bool
		calls        int
	}{
		{"legacy", "stop", stops, nil, partial, "", true, 0},
		{"legacy-no-stops", "stop", nil, nil, partial, invalid, false, 0},
		{"none", "stop", stops, &none, partial, invalid, false, 0},
		{"native", "stop", stops, &native, partial, invalid, false, 0},
		{"actual", "stop", stops, &stop, partial, "", true, 0},
		{"overlap", "stop", []string{"<|eo"}, &native, partial, "", true, 0},
		{"limit", "length", nil, &none, partial, "", true, 0},
		{"limit-complete", "length", nil, &none, complete, "", false, 2},
		{"closed-invalid", "stop", stops, &stop, malformed, "Closed ATEM block has no complete invocation", false, 0},
	} {
		for _, stream := range []bool{true, false} {
			p.Init([]api.Tool{glimmerTestTool("lookup", nil)}, nil, nil)
			p.SetResponseMode(stream, tc.finish)
			p.SetStops(tc.stops)
			p.SetMatchedStop(tc.matched)
			got, err := p.AddEvents(glimmerToSelf+"safe"+glimmerNext+" to=lookup"+glimmerMessageTag+complete+"\n"+tc.last, true)
			msg := ""
			if err != nil {
				msg = err.Error()
			}
			if msg != tc.wantErr || p.Incomplete() != tc.incomplete || p.Stopped() {
				t.Fatalf("%s stream=%t: error %q, incomplete %t, stopped %t", tc.name, stream, msg, p.Incomplete(), p.Stopped())
			}
			if stream || err == nil {
				if len(got) == 0 || !reflect.DeepEqual(got[0], api.Message{Thinking: "safe"}) {
					t.Fatalf("%s: missing safe prefix: %v", tc.name, got)
				}
				got = got[1:]
			}
			if len(got) != tc.calls {
				t.Fatalf("%s: want %d calls, got %v", tc.name, tc.calls, got)
			}
			for i, event := range got {
				if len(event.ToolCalls) != 1 || event.ToolCalls[0].Function.Index != i || event.ToolCalls[0].Function.Name != "lookup" || event.Content != "" || event.Thinking != "" {
					t.Fatalf("bad call %d: %v", i, event)
				}
			}
		}
	}
}

func TestGlimmerEventsStreamStops(t *testing.T) {
	p := &GlimmerParser{}
	for _, show := range []bool{true, false} {
		p.Init(nil, nil, &api.ThinkValue{Value: show})
		p.SetStops([]string{"", "STOP!", "STOP"})
		for i, tc := range []struct {
			chunk string
			want  []api.Message
			cut   bool
		}{
			{glimmerToSelf + "privateSTOP", []api.Message{{Thinking: "privateSTOP"}}, false},
			{glimmerNext + glimmerToUser + "answer ST", []api.Message{{Content: "answer "}}, false},
			{"OPmore" + glimmerNext + glimmerToSelf + "discard", nil, true},
			{"", nil, true},
			{"queued", nil, true},
		} {
			if !show && i == 0 {
				tc.want = nil
			}
			got, err := p.AddEvents(tc.chunk, i >= 3)
			if err != nil || !reflect.DeepEqual(got, tc.want) || p.Stopped() != tc.cut {
				t.Fatalf("show=%t step %d: got %v, %v stopped=%t", show, i, got, err, p.Stopped())
			}
		}
	}
	p.Init(nil, nil, nil)
	p.SetStops([]string{"STOP"})
	got, err := p.AddEvents("textST"+glimmerNext+glimmerToSelf+"reason", true)
	want := []api.Message{{Content: "text"}, {Thinking: "reason"}, {Content: "ST"}}
	if err != nil || p.Stopped() || !reflect.DeepEqual(got, want) {
		t.Fatalf("unmatched suffix: got %v, %v", got, err)
	}
}

func TestGlimmerEventsRawStops(t *testing.T) {
	const call = `<atem:invoke name="lookup"></atem:invoke>`
	const partial = `<atem:invoke name="lookup"><atem:parameter name="q">a`
	const end = glimmerParamEnd + glimmerInvokeEnd
	const recipient = " to=lookup" + glimmerMessageTag
	none := ""
	for _, stream := range []bool{false, true} {
		for _, tools := range [][]api.Tool{nil, {glimmerTestTool("lookup", nil)}} {
			p := &GlimmerParser{}
			p.Init(tools, nil, nil)
			p.SetResponseMode(stream, "")
			p.SetStops([]string{"STOP", "later"})
			p.SetMatchedStop(&none)
			got, err := p.AddEvents(glimmerToSelf+"ignoredSTOP"+glimmerNext+glimmerToUser+"answerST", false)
			if err != nil || p.Stopped() {
				t.Fatalf("false stop: %v, %v", got, err)
			}
			more, err := p.AddEvents("OPlater"+glimmerNext+recipient+call, false)
			if err != nil || !p.Stopped() {
				t.Fatalf("stream=%v tools=%d: missing stop: %v, %v", stream, len(tools), more, err)
			}
			got = append(got, more...)
			p.SetResponseMode(stream, "stop")
			tail, err := p.AddEvents("", true)
			got = append(got, tail...)
			want := []api.Message{{Thinking: "ignoredSTOP"}, {Content: "answer"}}
			if err != nil || !reflect.DeepEqual(got, want) || p.Incomplete() {
				t.Fatalf("stream=%v tools=%d: got %v, %v", stream, len(tools), got, err)
			}
			if extra, err := p.AddEvents("queued", true); err != nil || len(extra) != 0 {
				t.Fatalf("second drain: %v, %v", extra, err)
			}
			p.Init(tools, nil, nil)
			p.SetResponseMode(stream, "stop")
			p.SetStops([]string{"STOP"})
			text, _, _, err := p.Add("aST"+glimmerEndMessageTag+"OPmore", true)
			if stream && len(tools) == 0 {
				if err != nil || text != "a" || !p.Stopped() {
					t.Fatalf("parsed content stop: %q, %v", text, err)
				}
			} else if err != nil || text != "aSTOPmore" || p.Stopped() {
				t.Fatalf("raw stop across spans: %q, %v", text, err)
			}
		}
		p := &GlimmerParser{}
		p.Init([]api.Tool{glimmerTestTool("lookup", nil)}, nil, nil)
		p.SetResponseMode(stream, "stop")
		p.SetStops([]string{"STOP"})
		p.SetMatchedStop(&none)
		raw := glimmerToUser + "prefix" + glimmerNext + recipient + call + glimmerNext + recipient + partial + "ST"
		got, err := p.AddEvents(raw, false)
		if err != nil || p.Stopped() || len(got) > 0 {
			t.Fatalf("premature output %v, %v", got, err)
		}
		got, err = p.AddEvents("OP"+end, true)
		if err != nil || !p.Stopped() || !p.Incomplete() || !reflect.DeepEqual(got, []api.Message{{Content: "prefix"}}) {
			t.Fatalf("parameter stop: %v, %v, stop=%t incomplete=%t", got, err, p.Stopped(), p.Incomplete())
		}
	}
}

func TestGlimmerEventsInvocationError(t *testing.T) {
	first := glimmerTestATEM("lookup", "")
	for _, tc := range []struct{ name, want string }{
		{"lookup.lookup", ""},
		{"missing", "Model called undefined tool 'missing'"},
		{"user's\\tool\n", `Model called undefined tool "user's\\tool\n"`},
	} {
		p := &GlimmerParser{}
		p.Init([]api.Tool{glimmerTestTool("lookup", nil)}, nil, nil)
		raw := glimmerToSelf + "safe" + glimmerNext + " to=lookup" + glimmerMessageTag + first + "\n" + glimmerTestATEM(tc.name, "")
		got, err := p.AddEvents(raw, true)
		if tc.want == "" {
			if err != nil || len(got) != 3 || got[0].Thinking != "safe" || len(got[1].ToolCalls) != 1 || len(got[2].ToolCalls) != 1 || got[2].ToolCalls[0].Function.Name != "lookup" {
				t.Fatalf("valid pair: %v, %v", got, err)
			}
		} else if err == nil || err.Error() != tc.want || !reflect.DeepEqual(got, []api.Message{{Thinking: "safe"}}) {
			t.Errorf("%q: got %v, %v; want safe reasoning and %q", tc.name, got, err, tc.want)
		}
		if tail, err := p.AddEvents("", true); err != nil || len(tail) != 0 {
			t.Fatal("repeated EOF", tail, err)
		}
	}
}

func TestGlimmerEventsWrapperOwnership(t *testing.T) {
	const quoted = `<atem:function_calls>` + "\n" + `<atem:invoke name="example"></atem:invoke>`
	const call = `<atem:invoke name="lookup"></atem:invoke>`
	const live = glimmerATEMCallsOpen + call + glimmerATEMCallsClose
	const nested = glimmerATEMCallsOpen + live + glimmerATEMCallsClose
	for _, tc := range []struct {
		name, raw, text, problem string
		calls                    int
	}{
		{"same-message", glimmerToUser + quoted + "\n" + call, quoted + "\n" + call, "", 0},
		{"new-message", glimmerToUser + quoted + glimmerNext + " to=lookup" + glimmerMessageTag + live, quoted, "", 1},
		{"after-end", glimmerToUser + quoted + glimmerEndMessageTag + "\n" + call, quoted, "", 1},
		{"quoted-nested", "Example: " + nested + "\n" + live, "Example: " + nested, "", 1},
		{"new-nested", glimmerToUser + quoted + glimmerNext + " to=lookup" + glimmerMessageTag + nested, "", "Nested ATEM call wrappers are malformed", 0},
		{"fenced", "```xml\n" + quoted + glimmerEndMessageTag + "\n" + call + "\n```", "```xml\n" + quoted + glimmerEndMessageTag + "\n" + call + "\n```", "", 0},
	} {
		for _, stream := range []bool{false, true} {
			p := &GlimmerParser{}
			p.Init([]api.Tool{glimmerTestTool("lookup", nil)}, nil, nil)
			p.SetResponseMode(stream, "stop")
			text, thinking, calls, err := p.Add(tc.raw, true)
			problem := ""
			if err != nil {
				problem = err.Error()
			}
			if problem != tc.problem || text != tc.text || thinking != "" || len(calls) != tc.calls || len(calls) > 0 && calls[0].Function.Name != "lookup" {
				t.Errorf("%s stream=%t: got %q, %q, %v, %v", tc.name, stream, text, thinking, calls, err)
			}
		}
	}
}
