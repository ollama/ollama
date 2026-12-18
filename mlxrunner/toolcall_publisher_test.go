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
)

// Add a renderer and its pinned Jinja template here when enabling a new
// grammar layout. Give format-specific cases their own named subtests.
var toolGrammarTemplates = map[string]struct{ template, parser string }{
	"gemma4-large": {"gemma4_31b_chat_template.jinja2", "gemma4"},
	"gemma4-small": {"gemma4_e2b_chat_template.jinja2", "gemma4"},
	"lfm3-omni":    {"lfm3_omni_chat_template.jinja2", "lfm3-omni"},
	"mimo-v2.6":    {"mimo_v26_chat_template.jinja", "qwen3.5"},
	// Qwen/Qwen3.5-2B at eea2971, SHA-256
	// 273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80.
	"qwen3.5": {"qwen35_chat_template.jinja", "qwen3.5"},
	"qwen3.8": {"qwen38_chat_template.jinja", "qwen3.5"},
}

var toolGrammarLayouts = slices.Sorted(maps.Keys(toolGrammarTemplates))

const toolExampleToolsJSON = "[" + toolCallFixtureObjects + "]"

func toolExampleTools(t *testing.T) api.Tools {
	t.Helper()
	return decodeToolFixture[api.Tools](t, toolExampleToolsJSON)
}

var toolCallExamples = []struct {
	name, calls, xmlDecoded string
}{
	{"nested-and-successive", `[{"function":{"name":"get","arguments":{"city":"Paris","days":3,"enabled":true,"mode":"fast","offset":-1.25,"point":{"x":2},"rows":[{"ok":true,"weights":[0.25,-2]},{"ok":false,"weights":[]}]}}},{"function":{"name":"get_next","arguments":{}}},{"function":{"name":"mcp__files__read-file","arguments":{"path":"notes.md"}}}]`, ""},
	{"required-only", `[{"function":{"name":"get","arguments":{"city":"Paris","days":0,"mode":"slow"}}}]`, ""},
	{"empty-and-literal-null-strings", `[{"function":{"name":"get","arguments":{"city":"","days":0,"mode":"slow"}}},{"function":{"name":"mcp__files__read-file","arguments":{"path":"null"}}}]`, `[{"function":{"name":"get","arguments":{"city":"","days":0,"mode":"slow"}}},{"function":{"name":"mcp__files__read-file","arguments":{"path":null}}}]`},
	{"string-delimiters", `[{"function":{"name":"mcp__files__read-file","arguments":{"path":"é, {x: \"y\"}\n日🙂 literal </tool_cal>"}}}]`, ""},
}

// toolCallExamples holds the expected decoded calls. The Go renderer and,
// with VERIFY_JINJA2=1, the publisher template both supply wire text for the
// same matcher and parser checks.
func TestToolCallExamples(t *testing.T) {
	tools := toolExampleTools(t)
	for _, layout := range toolGrammarLayouts {
		t.Run(layout, func(t *testing.T) {
			pair := newToolConformancePair(t, layout, toolGrammarTemplates[layout].parser, tools)
			vocab := newToolVocabulary(pair, pair.render(t, decodeToolFixture[[]api.ToolCall](t, toolCallExamples[0].calls)))
			compiler := toolTestCompiler(t, vocab)
			grammar := pair.grammar(t, false)

			var reference map[string]string
			if os.Getenv("VERIFY_JINJA2") != "" {
				reference = renderPublisherToolExamples(t, layout)
			}
			for _, tc := range toolCallExamples {
				t.Run(tc.name, func(t *testing.T) {
					calls := decodeToolFixture[[]api.ToolCall](t, tc.calls)
					wire := pair.render(t, calls)
					want := calls
					// XML values are unquoted, so the parser normalizes literal null.
					if pair.frames.Style == "qwen_xml" && tc.xmlDecoded != "" {
						want = decodeToolFixture[[]api.ToolCall](t, tc.xmlDecoded)
					}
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
					if err := vocab.accept(compileToolTestMatcher(t, compiler, grammar), ref, true); err != nil {
						t.Fatalf("publisher template: %v", err)
					}
				})
			}
		})
	}
}

func decodeToolFixture[T any](t *testing.T, fixture string) T {
	t.Helper()
	var got T
	if err := json.Unmarshal([]byte(fixture), &got); err != nil {
		t.Fatal(err)
	}
	return got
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

func requireToolMaskRejection(t *testing.T, compiler *xgrammar.Compiler, vocab toolVocabulary, grammar string, wire string) {
	t.Helper()
	err := vocab.accept(compileToolTestMatcher(t, compiler, grammar), wire, true)
	var rejection *toolMaskRejection
	if !errors.As(err, &rejection) {
		t.Fatalf("expected the token mask to block %q, got %v", wire, err)
	}
}

func TestToolCallGrammarMasksMistakes(t *testing.T) {
	for _, layout := range toolGrammarLayouts {
		t.Run(layout, func(t *testing.T) {
			pair := newToolConformancePair(t, layout, toolGrammarTemplates[layout].parser, toolExampleTools(t))
			f := pair.frames
			valid := f.Open + "unlisted" + f.Arguments + f.Close
			brokenValue := f.Open + "unlisted" + f.Arguments + "<parameter=x>hidden</tool_call></parameter>" + f.Close
			literalThenCall := "The opener is " + f.Trigger + ". "
			var keys string
			if f.Style == "gemma" {
				valid = f.Open + "unlisted{extra:{rows:[1,{flag:true}]},file.name:<|\"|>é<|\"|>}" + f.Close
				brokenValue = f.Open + "unlisted{extra:{rows:[1,]}}" + f.Close
				keys = f.Open + `unlisted{display name:"Ada",$filter:<|"|>active<|"|>,"a\u003cb":{nested key:true}}` + f.Close
			}
			vocab := newToolVocabulary(pair, valid+brokenValue+keys+literalThenCall)
			compiler := toolTestCompiler(t, vocab)
			source := pair.grammar(t, false)
			partialTrigger := f.Trigger[:len(f.Trigger)-1]
			for _, sample := range []string{
				"plain answer", "<tool_cal", "<é<some markdown", valid,
				"before" + valid + valid + "after", partialTrigger + valid + partialTrigger,
				literalThenCall, literalThenCall + valid,
			} {
				if err := vocab.accept(compileToolTestMatcher(t, compiler, source), sample, true); err != nil {
					t.Fatalf("valid format %q: %v", sample, err)
				}
			}
			for _, sample := range []string{
				f.Open + " wrong opener", partialTrigger + f.Open + " wrong opener",
				valid[:len(valid)-len(f.Close)], brokenValue,
			} {
				requireToolMaskRejection(t, compiler, vocab, source, sample)
			}
			if f.Style == "qwen_xml" {
				literalJSON := f.Trigger + ` {"example": "wire syntax"}`
				if err := vocab.accept(compileToolTestMatcher(t, compiler, source), literalJSON, true); err != nil {
					t.Fatalf("literal markup followed by a JSON example: %v", err)
				}
				prefix := f.Open + "unlisted" + f.Arguments + "<parameter="
				for _, malformed := range []string{
					"</tool_call>", "x>before<parameter=y>", "x>before<function=y>", "x>before\x01",
				} {
					requireToolMaskRejection(t, compiler, vocab, source, prefix+malformed+"</parameter>"+f.Close)
				}
				literal := prefix + "x>ordinary <note> and </function></parameter>" + f.Close
				if err := vocab.accept(compileToolTestMatcher(t, compiler, source), literal, true); err != nil {
					t.Fatalf("literal markup in a value: %v", err)
				}
			}
			if f.Style == "gemma" {
				if err := vocab.accept(compileToolTestMatcher(t, compiler, source), keys, true); err != nil {
					t.Fatalf("required property keys: %v", err)
				}
				requireToolMaskRejection(t, compiler, vocab, source, f.Open+"unlisted({}"+f.Close)
				thought := "reasoning " + f.Trigger + " must stay text" + f.ThinkingClose + valid
				if err := vocab.accept(compileToolTestMatcher(t, compiler, pair.grammar(t, true)), thought, true); err != nil {
					t.Fatalf("initial thinking followed by a call: %v", err)
				}
				if err := vocab.accept(compileToolTestMatcher(t, compiler, source), f.ThinkingOpen+thought, true); err != nil {
					t.Fatalf("explicit thinking followed by a call: %v", err)
				}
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
	template := filepath.Join("..", "model", "renderers", "testdata", toolGrammarTemplates[layout].template)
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
