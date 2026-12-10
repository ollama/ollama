package mlxrunner

import (
	"encoding/json"
	"errors"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/renderers"
)

// Add a renderer and its pinned Jinja template here when enabling a new
// grammar layout. Give format-specific cases their own named subtests.
var toolGrammarTemplates = map[string]string{
	"gemma4-large": "gemma4_31b_chat_template.jinja2",
	"gemma4-small": "gemma4_e2b_chat_template.jinja2",
	"lfm3-omni":    "lfm3_omni_chat_template.jinja2",
	"mimo-v2.6":    "mimo_v26_chat_template.jinja",
	// Qwen/Qwen3.5-2B at eea2971, SHA-256
	// 273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80.
	"qwen3.5": "qwen35_chat_template.jinja",
	"qwen3.8": "qwen38_chat_template.jinja",
}

var toolGrammarLayouts = slices.Sorted(maps.Keys(toolGrammarTemplates))

const toolExampleToolsJSON = "[" + toolCallFixtureObjects + `,{"type":"function","function":{"name":"configure","parameters":{"type":"object","additionalProperties":false,
		"properties":{
			"labels":{"type":"object","additionalProperties":{"type":"string"}},
			"target":{"anyOf":[{"type":"null"},{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}]},
			"variant":{"oneOf":[{"type":"integer"},{"type":"object","properties":{"value":{"type":"string"}},"required":["value"],"additionalProperties":false}]}
		},
		"required":["target"]
	}}}]`

func toolExampleTools(t *testing.T) api.Tools {
	t.Helper()
	var tools api.Tools
	if err := json.Unmarshal([]byte(toolExampleToolsJSON), &tools); err != nil {
		t.Fatal(err)
	}
	return tools
}

var toolCallExamples = []struct {
	name, calls string
}{
	{"nested-and-successive", `[{"function":{"name":"get","arguments":{"city":"Paris","days":3,"enabled":true,"mode":"fast","offset":-1.25,"point":{"x":2},"rows":[{"ok":true,"weights":[0.25,-2]},{"ok":false,"weights":[]}]}}},{"function":{"name":"get_next","arguments":{}}},{"function":{"name":"mcp__files__read-file","arguments":{"path":"notes.md"}}}]`},
	{"required-only", `[{"function":{"name":"get","arguments":{"city":"Paris","days":0,"mode":"slow"}}}]`},
	{"empty-and-literal-null-strings", `[{"function":{"name":"get","arguments":{"city":"","days":0,"mode":"slow"}}},{"function":{"name":"mcp__files__read-file","arguments":{"path":"null"}}}]`},
	{"string-delimiters", `[{"function":{"name":"mcp__files__read-file","arguments":{"path":"é, {x: \"y\"}\n日🙂 literal </tool_call>"}}}]`},
	{"schema-object-branch", `[{"function":{"name":"configure","arguments":{"labels":{"alpha":"blue","beta":"green"},"target":{"id":6},"variant":{"value":"safe"}}}}]`},
	{"schema-null-branch", `[{"function":{"name":"configure","arguments":{"target":null,"variant":2}}}]`},
}

// toolCallExamples holds the expected decoded calls. The Go renderer and,
// with VERIFY_JINJA2=1, the publisher template both supply wire text for the
// same matcher and parser checks.
func TestToolCallExamples(t *testing.T) {
	tools := toolExampleTools(t)
	for _, layout := range toolGrammarLayouts {
		t.Run(layout, func(t *testing.T) {
			pair := newToolConformancePair(layout, tools, renderers.ToolCallFramesForRenderer(layout, tools))
			vocab := newToolVocabulary(pair, renderToolExample(t, pair, decodeToolExample(t, toolCallExamples[0].calls)))
			compiler := toolTestCompiler(t, vocab)
			grammar := portableToolTestSource(t, pair.grammar(false, "parameter"))

			var reference map[string]string
			if os.Getenv("VERIFY_JINJA2") != "" {
				reference = renderPublisherToolExamples(t, layout)
			}
			for _, tc := range toolCallExamples {
				t.Run(tc.name, func(t *testing.T) {
					want := decodeToolExample(t, tc.calls)
					wire := renderToolExample(t, pair, want)
					checkDecodedToolCalls(t, pair, want, wire)
					if err := vocab.accept(compileToolTestMatcher(t, compiler, grammar), wire, true); err != nil {
						t.Fatalf("Go renderer: %v", err)
					}
					if reference == nil {
						return
					}
					ref, ok := reference[tc.name]
					if !ok {
						t.Fatal("missing publisher output")
					}
					checkDecodedToolCalls(t, pair, want, ref)
					// Qwen 3.5 Jinja uses Python spellings for top-level
					// booleans and null. The mask emits their JSON forms.
					normalized := ref
					if layout == "qwen3.5" {
						normalized = strings.NewReplacer(
							"<parameter=enabled>\nTrue\n", "<parameter=enabled>\ntrue\n",
							"<parameter=target>\nNone\n", "<parameter=target>\nnull\n",
						).Replace(ref)
					}
					if err := vocab.accept(compileToolTestMatcher(t, compiler, grammar), normalized, true); err != nil {
						t.Fatalf("publisher template: %v", err)
					}
				})
			}
		})
	}
}

func decodeToolExample(t *testing.T, calls string) []api.ToolCall {
	t.Helper()
	var got []api.ToolCall
	if err := json.Unmarshal([]byte(calls), &got); err != nil {
		t.Fatal(err)
	}
	return got
}

func renderToolExample(t *testing.T, pair toolConformancePair, calls []api.ToolCall) string {
	t.Helper()
	wire, err := pair.render(calls)
	if err != nil {
		t.Fatal(err)
	}
	return wire
}

func checkDecodedToolCalls(t *testing.T, pair toolConformancePair, calls []api.ToolCall, wire string) {
	t.Helper()
	// Replay both a complete output and a stream split inside delimiters
	// and multibyte characters.
	for _, chunk := range []int{len(wire), 1} {
		parser := pair.newParser(false)
		var content, thought strings.Builder
		var got []api.ToolCall
		for i := 0; i < len(wire); i += chunk {
			end := min(i+chunk, len(wire))
			text, reasoning, parsed, err := parser.Add(wire[i:end], end == len(wire))
			if err != nil {
				t.Fatalf("chunk size %d: %v", chunk, err)
			}
			content.WriteString(text)
			thought.WriteString(reasoning)
			got = append(got, parsed...)
		}
		if strings.TrimSpace(content.String()) != "" || thought.Len() != 0 {
			t.Errorf("chunk size %d leaked content %q or thinking %q", chunk, content.String(), thought.String())
		}
		if diff := cmp.Diff(callJSON(calls), callJSON(got)); diff != "" {
			t.Fatalf("chunk size %d, decoded calls (-want +got):\n%s", chunk, diff)
		}
	}
}

func requireToolMaskRejection(t *testing.T, compiler *xgrammar.Compiler, vocab toolVocabulary, grammar json.RawMessage, wire string) {
	t.Helper()
	err := vocab.accept(compileToolTestMatcher(t, compiler, grammar), wire, true)
	var rejection *toolMaskRejection
	if !errors.As(err, &rejection) {
		t.Fatalf("expected the token mask to block %q, got %v", wire, err)
	}
}

func TestToolCallGrammarMasksMistakes(t *testing.T) {
	tools := toolExampleTools(t)
	for _, layout := range toolGrammarLayouts {
		t.Run(layout, func(t *testing.T) {
			pair := newToolConformancePair(layout, tools, renderers.ToolCallFramesForRenderer(layout, tools))
			render := func(name, args string) string {
				calls := decodeToolExample(t, `[{"function":{"name":"`+name+`","arguments":`+args+`}}]`)
				return renderToolExample(t, pair, calls)
			}
			valid := render("get", `{"city":"Paris","days":0,"mode":"slow"}`)
			wrongType := render("get", `{"city":"Paris","days":"three","mode":"slow"}`)
			vocab := newToolVocabulary(pair, valid)
			compiler := toolTestCompiler(t, vocab)
			parameter := portableToolTestSource(t, pair.grammar(false, "parameter"))
			function := portableToolTestSource(t, pair.grammar(false, "function"))

			multiple := renderToolExample(t, pair, decodeToolExample(t, toolCallExamples[0].calls))
			first := pair.frames.Calls[0]
			read := render("mcp__files__read-file", `{"path":"notes.md"}`)
			readFrame := pair.frames.Calls[2]
			arg := strings.TrimPrefix(strings.TrimSuffix(read, readFrame.End), readFrame.Begin)
			duplicate := arg + arg
			if readFrame.Style == "gemma" {
				duplicate = strings.TrimSuffix(arg, "}") + "," + strings.TrimPrefix(arg, "{")
			}

			for _, tc := range []struct {
				name, wire     string
				functionAllows bool
			}{
				{"undeclared-tool", strings.Replace(valid, "get", "zzz", 1), false},
				{"undeclared-second-tool", strings.Replace(multiple, "get_next", "get_ne", 1), false},
				{"truncated-frame", strings.TrimSuffix(valid, first.End), false},
				{"nested-tool-frame", first.Begin + valid + strings.TrimPrefix(valid, first.Begin), false},
				{"duplicate-argument", readFrame.Begin + duplicate + readFrame.End, true},
				{"missing-required", render("get", `{"days":0,"mode":"slow"}`), true},
				{"undeclared-argument", render("get", `{"city":"Paris","unknown":"Paris","days":0,"mode":"slow"}`), true},
				{"wrong-scalar-type", wrongType, true},
				{"invalid-enum", render("get", `{"city":"Paris","days":0,"mode":"other"}`), true},
				{"wrong-nested-type", render("get", `{"city":"Paris","days":0,"mode":"slow","rows":[{"ok":2}]}`), true},
				{"wrong-dynamic-property-type", render("configure", `{"labels":{"alpha":2},"target":{"id":6}}`), true},
				{"missing-required-in-union-branch", render("configure", `{"target":{}}`), true},
				{"outside-one-of", render("configure", `{"target":{"id":6},"variant":"other"}`), true},
			} {
				t.Run(tc.name, func(t *testing.T) {
					requireToolMaskRejection(t, compiler, vocab, parameter, tc.wire)
					if tc.functionAllows {
						if err := vocab.accept(compileToolTestMatcher(t, compiler, function), tc.wire, true); err != nil {
							t.Fatalf("function mode should allow schema violations: %v", err)
						}
					} else {
						requireToolMaskRejection(t, compiler, vocab, function, tc.wire)
					}
				})
			}

			t.Run("masks-invalid-choice-and-premature-eos", func(t *testing.T) {
				// Both continuations share a prefix up to the value of days.
				i := 0
				for i < min(len(valid), len(wrongType)) && valid[i] == wrongType[i] {
					i++
				}
				if i == min(len(valid), len(wrongType)) {
					t.Fatal("expected distinct value tokens")
				}
				m := compileToolTestMatcher(t, compiler, parameter)
				if err := vocab.accept(m, valid[:i], false); err != nil {
					t.Fatal(err)
				}
				mask := make([]int32, (len(vocab.pieces)+31)/32)
				masked, err := m.Fill(mask)
				if err != nil || !masked {
					t.Fatalf("expected an active token mask: %v", err)
				}
				bad, good := vocab.ids[wrongType[i:i+1]], vocab.ids[valid[i:i+1]]
				if toolTokenAllowed(mask, bad) || toolTokenAllowed(mask, vocab.eos) || !toolTokenAllowed(mask, good) {
					t.Fatalf("mask must block %q and EOS and allow %q after %q", vocab.pieces[bad], vocab.pieces[good], valid[:i])
				}
				if err := vocab.accept(m, valid[i:], true); err != nil {
					t.Fatalf("valid completion: %v", err)
				}
			})
			t.Run("plain-text", func(t *testing.T) {
				const prose = "I can answer without using a tool."
				for _, grammar := range []json.RawMessage{parameter, function} {
					if err := vocab.accept(compileToolTestMatcher(t, compiler, grammar), prose, true); err != nil {
						t.Fatal(err)
					}
				}
				got, _, calls, err := pair.newParser(false).Add(prose, true)
				if err != nil || got != prose || len(calls) != 0 {
					t.Fatalf("plain text parsed as content %q, calls %v, error %v", got, calls, err)
				}
			})
			if readFrame.Style == "gemma" {
				t.Run("reserved-markers-inside-string", func(t *testing.T) {
					for _, marker := range []string{"<|tool_call>", "<tool_call|>", "<|tool_response>", "<|channel>", "<channel|>"} {
						bad := strings.Replace(read, "notes.md", marker+"notes.md", 1)
						requireToolMaskRejection(t, compiler, vocab, parameter, bad)
						requireToolMaskRejection(t, compiler, vocab, function, bad)
					}
				})
			}
		})
	}
}

func renderPublisherToolExamples(t *testing.T, layout string) map[string]string {
	t.Helper()
	python := os.Getenv("JINJA_PYTHON")
	if python == "" {
		python = "python3"
	}
	cases := make(map[string]json.RawMessage)
	for _, tc := range toolCallExamples {
		cases[tc.name] = json.RawMessage(tc.calls)
	}
	// Keep the inputs to the publisher template independent of Ollama's
	// JSON decoding and schema normalization.
	data, err := json.Marshal(map[string]any{"tools": json.RawMessage(toolExampleToolsJSON), "cases": cases})
	if err != nil {
		t.Fatal(err)
	}
	template := filepath.Join("..", "model", "renderers", "testdata", toolGrammarTemplates[layout])
	cmd := exec.CommandContext(t.Context(), python, "-c", toolPublisherJinja, template)
	cmd.Stdin = strings.NewReader(string(data))
	out, err := cmd.Output()
	if err != nil {
		if exit, ok := err.(*exec.ExitError); ok {
			t.Fatalf("%s: %v\n%s", template, err, exit.Stderr)
		}
		t.Fatal(err)
	}
	var got map[string]string
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("reading rendered cases: %v\n%s", err, out)
	}
	return got
}

const toolPublisherJinja = `
import json
from pathlib import Path
import sys
from transformers.utils.chat_template_utils import _compile_jinja_template

source = Path(sys.argv[1]).read_text(encoding="utf-8")
render = _compile_jinja_template(source).render
data = json.load(sys.stdin)
question = "Check the requested tools."
results = {}
for name, calls in data["cases"].items():
    messages = [{"role": "user", "content": question},
                {"role": "assistant", "content": "", "tool_calls": calls}]
    prompt = render(messages=messages, tools=data["tools"], enable_thinking=False,
                    add_generation_prompt=False, bos_token="<s>", eos_token="</s>")
    turn = prompt.rsplit(question, 1)[1]
    for opening, closing in (("<tool_call>", "</tool_call>"), ("<|tool_call>", "<tool_call|>")):
        if opening in turn:
            results[name] = turn[turn.index(opening):turn.rindex(closing)+len(closing)]
            break
    else:
        raise ValueError("no tool call in publisher output: " + repr(turn))
print(json.dumps(results))
`
