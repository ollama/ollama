package mlxrunner

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
)

func selectionFrames(t *testing.T, layout string) *model.ToolCallFrames {
	t.Helper()
	var tools api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"save","parameters":{"type":"object",
		"properties":{"count":{"type":"integer"}},"required":["count"],"additionalProperties":false}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	return renderers.ToolCallFramesForRenderer(layout, tools)
}

func TestToolCallCursor(t *testing.T) {
	t.Run("XML name prefix and literal close in an argument", func(t *testing.T) {
		frames := selectionFrames(t, "qwen3.5")
		cursor := newToolCallCursor(frames, nil)
		var got []toolCallBoundary
		record := func(e toolCallBoundary) { got = append(got, e) }
		for _, token := range []string{
			"plain <tool_", "call>\n<function=save", "_other>\n", "<parameter=message>\n",
			"literal </function>\n</tool_call> here\n", "</parameter>\n</function>\n</tool_call>\n",
			"<tool_call>\n<function=sav", "e>\n<parameter=count>\n", "1\n</parameter>\n</function>\n", "</tool_call>",
		} {
			cursor.feed(token, record)
		}
		if len(got) != 3 || !got[0].close || !got[2].close {
			t.Fatalf("boundaries = %+v", got)
		}
		if start := got[1]; start.frame.Begin != frames.Calls[0].Begin || !start.replay || start.prefix != "e>\n" {
			t.Fatalf("known tool boundary = %+v", start)
		}
	})
	t.Run("Gemma initial and inline thinking", func(t *testing.T) {
		frames := selectionFrames(t, "gemma4-small")
		cursor := newToolCallCursor(frames, []string{frames.ThinkingClose})
		var got []toolCallBoundary
		record := func(e toolCallBoundary) { got = append(got, e) }
		for _, token := range []string{
			"<|tool_call>call:save{count:0}<tool_call|><chan", "nel|>plain <|chan", "nel>thought\n",
			"<|tool_call>call:save{count:0}<tool_call|><channel|><|tool_call>call:sa", "ve{cou", "nt:1}<tool_call|>",
		} {
			cursor.feed(token, record)
		}
		if len(got) != 2 || !got[1].close {
			t.Fatalf("boundaries = %+v", got)
		}
		if start := got[0]; start.frame.Begin != frames.Calls[0].Begin || !start.replay || start.prefix != "ve" {
			t.Fatalf("known tool boundary = %+v", start)
		}
	})
}

func TestToolCallDraftBoundary(t *testing.T) {
	frames := selectionFrames(t, "gemma4-small")
	grammar := selectedToolGrammar{cursor: newToolCallCursor(frames, nil)}
	pieces := []string{"plain", "<|tool_call>call:sa", "ve{", "count:", "1}<tool_call|>"}
	vocabulary := make(map[string]int, len(pieces))
	for i, piece := range pieces {
		vocabulary[piece] = i
	}
	data, err := json.Marshal(map[string]any{"model": map[string]any{"type": "BPE", "vocab": vocabulary}})
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.LoadFromBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if got := grammar.draftLimit(tok, []int32{0, 1, 2, 3, 4}); got != 2 {
		t.Fatalf("draft limit = %d, want 2 before the selected name ends", got)
	}
	if grammar.cursor.phase != toolText || grammar.cursor.pending != "" {
		t.Fatal("draft verification advanced the committed cursor")
	}
	grammar.cursor.feed(pieces[1], func(toolCallBoundary) { t.Fatal("partial name completed") })
	if got := grammar.draftLimit(tok, []int32{2, 3, 4}); got != 0 {
		t.Fatalf("draft limit for first drafted token = %d, want 0", got)
	}
}

func TestToolFormatGrammarDoesNotDependOnCatalog(t *testing.T) {
	for _, layout := range toolGrammarLayouts {
		t.Run(layout, func(t *testing.T) {
			frames := selectionFrames(t, layout)
			before := toolFormatGrammar(frames, nil)
			frames.Calls[0].Begin = frames.Open + "renamed" + frames.Arguments
			frames.Calls[0].Schema = json.RawMessage(`{"type":"object","properties":{"other":{"type":"string"}}}`)
			frames.Calls = append(frames.Calls, frames.Calls[0])
			slices.Reverse(frames.Calls)
			if after := toolFormatGrammar(frames, nil); !bytes.Equal(before, after) {
				t.Fatal("renaming a tool or changing its schema changed the wire format grammar")
			}
			if strings.Contains(string(before), "save") || strings.Contains(string(before), "count") {
				t.Fatal("the tool name or schema reached the format grammar")
			}
		})
	}
}

func TestToolFormatGrammarPreservesNamesAndKeys(t *testing.T) {
	for _, tc := range []struct {
		layout    string
		valid     string
		truncated string
		wrongType string
	}{
		{
			"gemma4-small",
			`{max-depth:2,etiquéta:3}<tool_call|>`,
			`{max-depth:2,etiquéta:3<tool_call|>`,
			`{max-depth:<|"|>two<|"|>,etiquéta:3}<tool_call|>`,
		},
		{
			"qwen3.5", "<parameter=max-depth>\n2\n</parameter>\n<parameter=etiquéta>\n3\n</parameter>\n</function>\n</tool_call>",
			"<parameter=max-depth>\n2\n</function>\n</tool_call>",
			"<parameter=max-depth>\ntwo\n</parameter>\n<parameter=etiquéta>\n3\n</parameter>\n</function>\n</tool_call>",
		},
	} {
		t.Run(tc.layout, func(t *testing.T) {
			frames := selectionFrames(t, tc.layout)
			frame := &frames.Calls[0]
			frame.Begin = frames.Open + "look up" + frames.Arguments
			frame.Schema = json.RawMessage(`{"type":"object","properties":{"max-depth":{"type":"integer"},"etiquéta":{"type":"integer"}},
				"required":["max-depth","etiquéta"],"additionalProperties":false}`)
			pair := newToolConformancePair(tc.layout, nil, frames)
			valid, incomplete := frame.Begin+tc.valid, frame.Begin+tc.truncated
			wrongType := frame.Begin + tc.wrongType
			unknown := frames.Open + "another tool" + frames.Arguments + tc.valid
			sample := valid + incomplete + unknown + wrongType
			type nameCase struct {
				name    string
				allowed bool
			}
			var nameCases []nameCase
			if tc.layout == "qwen3.5" {
				nameCases = []nameCase{
					{"look  up", true},
					{"look\u00a0\u2004up", true},
					{" look", false},
					{"look\u00a0", false},
					{"look\tup", false},
					{"", false},
				}
			}
			for _, tcName := range nameCases {
				sample += frames.Open + tcName.name + frames.Arguments
			}
			vocab := newToolVocabulary(pair, sample)
			compiler := toolTestCompiler(t, vocab)
			text, err := (&Client{}).prepareToolFormat(t.Context(), &toolGrammarRequest{Frames: frames, Layout: tc.layout})
			if err != nil || text == "" {
				t.Fatalf("cannot convert framing: %v", err)
			}
			tag, err := textGrammar(text)
			if err != nil {
				t.Fatal(err)
			}
			for _, wire := range []string{valid, unknown, wrongType} {
				if err := vocab.accept(compileToolTestMatcher(t, compiler, json.RawMessage(tag)), wire, true); err != nil {
					t.Fatalf("format grammar rejected %q: %v", wire, err)
				}
			}
			if err := vocab.accept(compileToolTestMatcher(t, compiler, json.RawMessage(tag)), incomplete, true); err == nil {
				t.Fatal("format grammar accepted an incomplete call")
			}
			for _, tcName := range nameCases {
				wire := frames.Open + tcName.name + frames.Arguments + tc.valid
				if err := vocab.accept(compileToolTestMatcher(t, compiler, json.RawMessage(tag)), wire, true); (err == nil) != tcName.allowed {
					t.Errorf("format grammar accepting name %q: got error %v, want acceptance %t", tcName.name, err, tcName.allowed)
				}
			}
			engine := &grammarEngine{compiler: compiler}
			newMatcher := func(frame model.ToolCallFrame) *xgrammar.Matcher {
				m, err := engine.compileSelectedArguments(frame, "")
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(m.Close)
				return m
			}
			if err := vocab.accept(newMatcher(*frame), tc.valid, true); err != nil {
				t.Fatalf("argument grammar rejected the same property names: %v", err)
			}
			if err := vocab.accept(newMatcher(*frame), tc.wrongType, true); err == nil {
				t.Fatal("selected argument grammar accepted a string for an integer")
			}
			if tc.layout == "gemma4-small" {
				frame.Schema = json.RawMessage(`{"type":"object","properties":{"value":{"type":"string"}},
					"required":["value"],"additionalProperties":false}`)
				if err := vocab.accept(newMatcher(*frame), `{value:<|"|>text<|"|>}<tool_call|>`, true); err != nil {
					t.Fatalf("argument grammar rejected a string: %v", err)
				}
				for _, marker := range frame.Excludes {
					wire := `{value:<|"|>text` + marker + `<|"|>}<tool_call|>`
					if err := vocab.accept(newMatcher(*frame), wire, true); err == nil {
						t.Fatalf("argument grammar accepted reserved marker %q in a string", marker)
					}
				}
			}
		})
	}
}

func TestGemmaToolFormatMatchesParserWithoutSelectedSchema(t *testing.T) {
	frames := selectionFrames(t, "gemma4-small")
	pair := newToolConformancePair("gemma4-small", nil, frames)
	cases := []struct {
		name, call string
		valid      bool
	}{
		{"nested Unicode keys", `another{rows:[{日本語٣:1},{étiquette:2}]}`, true},
		{"Unicode symbol key", `another{★:1}`, true},
		{"partial marker in string", `another{text:<|"|>a<tool_call|b<|"|>}`, true},
		{"thought marker in string", `another{text:<|"|>a<|channel>b<|"|>}`, true},
		{"closing marker in string", `another{text:<|"|>a<tool_call|>b<|"|>}`, false},
		{"unparseable bare key", `another{$schema:1}`, false},
		{"whitespace-only name", " \u00a0{}", false},
	}
	var sample strings.Builder
	for _, tc := range cases {
		sample.WriteString(frames.Open + tc.call + frames.Calls[0].End)
	}
	vocab := newToolVocabulary(pair, sample.String())
	compiler := toolTestCompiler(t, vocab)
	text, err := gemmaToolFormatGBNF(frames, nil)
	if err != nil {
		t.Fatal(err)
	}
	source, err := textGrammar(text)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			matcher, err := compiler.Compile(source)
			if err != nil {
				t.Fatal(err)
			}
			defer matcher.Close()
			wire := frames.Open + tc.call + frames.Calls[0].End
			if err := vocab.accept(matcher, wire, true); (err == nil) != tc.valid {
				t.Fatalf("grammar acceptance error = %v, want accepted: %t", err, tc.valid)
			}
			if tc.valid {
				content, _, calls, err := pair.newParser(false).Add(wire, true)
				if err != nil || content != "" || len(calls) != 1 || calls[0].Function.Name != "another" {
					t.Fatalf("parser returned content %q, calls %v, error %v", content, calls, err)
				}
			}
		})
	}
}
