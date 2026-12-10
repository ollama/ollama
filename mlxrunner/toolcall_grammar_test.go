package mlxrunner

import (
	"encoding/json"
	"io"
	"net/http"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
)

func toolGrammar(frames *model.ToolCallFrames, thinkingClose []string, level string) json.RawMessage {
	region := toolCallRegion(frames)
	// The renderer has already selected each tool's accepted argument orders.
	// Sort only the emitted alternatives so the prompt's tool order cannot
	// change the cache key for equivalent frames.
	calls := slices.SortedFunc(slices.Values(frames.Calls), func(a, b model.ToolCallFrame) int {
		return strings.Compare(a.Begin, b.Begin)
	})
	var originalSchemas map[*grammarNode]json.RawMessage
	for _, call := range calls {
		if level == "function" {
			call.Schema, call.AlternateSchema = nil, nil
		}
		content, original := toolArgumentSchema(call)
		if original != nil {
			if originalSchemas == nil {
				originalSchemas = make(map[*grammarNode]json.RawMessage)
			}
			originalSchemas[content] = original
		}
		region.Tags = append(region.Tags, &grammarNode{Type: "tag", Begin: call.Begin, End: call.End, Content: content})
	}

	body := region
	if len(thinkingClose) > 0 {
		body = grammarAfterThinking(region, thinkingClose, region.Triggers)
	}
	grammar := marshalGrammar(body)
	if len(grammar) > maxGrammarBytes && len(originalSchemas) > 0 {
		// Preserve parameter constraints if alternate orders exceed the cap.
		for node, schema := range originalSchemas {
			node.Schema = schema
		}
		grammar = marshalGrammar(body)
	}
	return grammar
}

func TestToolCallGrammarCompile(t *testing.T) {
	tools, _ := toolConformanceFixture(t)
	frames := renderers.ToolCallFramesForRenderer("qwen3.5", tools)
	pair := newToolConformancePair("qwen3.5", tools, frames)
	vocab := newToolVocabulary(pair, "")
	engine := &grammarEngine{compiler: toolTestCompiler(t, vocab)}
	client := &Client{}
	valid := toolGrammar(frames, nil, "parameter")
	frames.Calls[0].Schema = json.RawMessage(`{"type":"object","properties":{"city":{"enum":[]}},"required":["city"]}`)
	bad := toolGrammar(frames, nil, "parameter")
	oversize := json.RawMessage(`{"type":"structural_tag","format":` + strings.Repeat(" ", maxGrammarBytes) + `{}}`)
	frames.Calls[0].Schema = json.RawMessage(`{"type":"object","properties":{"city":{"enum":[9007199254740992]}},"required":["city"]}`)
	wideEnum := toolGrammar(frames, nil, "parameter")
	if _, err := parseGrammarInput(wideEnum, true); err == nil {
		t.Fatal("accepted an ambiguous large integer in a tool schema")
	}
	for _, tc := range []struct {
		name   string
		source json.RawMessage
		valid  bool
	}{
		{"ordinary schema", valid, true},
		{"unsupported schema", bad, false},
		{"missing grammar", nil, false},
		{"over byte cap", oversize, false},
		{"unsafe numeric enum", wideEnum, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			metadata := &toolGrammarRequest{Layout: "qwen3.5", Count: len(tools)}
			text, err := client.prepareToolGBNF(t.Context(), tc.source, metadata)
			if !tc.valid {
				if text != "" || err != nil {
					t.Fatalf("invalid tool grammar must fall back, text present = %t, error = %v", text != "", err)
				}
				return
			}
			if err != nil || text == "" {
				t.Fatalf("valid tag did not produce GBNF: %v", err)
			}
			job, err := engine.prepare(nil, text, metadata)
			if err != nil {
				t.Fatal(err)
			}
			defer job.close()
			g, err := job.resolve(t.Context())
			if err != nil || g == nil {
				t.Fatalf("valid GBNF did not compile: %v", err)
			}
		})
	}
}

func portableToolTestSource(t testing.TB, tag json.RawMessage) json.RawMessage {
	t.Helper()
	text, err := (&Client{}).prepareToolGBNF(t.Context(), tag, &toolGrammarRequest{})
	if text == "" || err != nil {
		t.Fatalf("could not generate plain tool grammar: %v", err)
	}
	source, err := textGrammar(text)
	if err != nil {
		t.Fatal(err)
	}
	return json.RawMessage(source)
}

func TestPortableToolCallGrammar(t *testing.T) {
	tools := toolExampleTools(t)
	for _, layout := range toolGrammarLayouts {
		t.Run(layout, func(t *testing.T) {
			pair := newToolConformancePair(layout, tools, renderers.ToolCallFramesForRenderer(layout, tools))
			wires := []string{"Ordinary text including é, 日 and 🙂."}
			for _, tc := range toolCallExamples {
				wires = append(wires, renderToolExample(t, pair, decodeToolExample(t, tc.calls)))
			}
			call := wires[1]
			wires = append(wires, strings.Replace(call, "get", "bad_fn", 1))
			if open := pair.frames.ThinkingOpen; open != "" {
				wires = append(wires, open+"thought "+pair.frames.Triggers[0]+pair.frames.ThinkingClose+call)
			}
			vocab := newToolVocabulary(pair, strings.Join(wires, ""))
			compiler := toolTestCompiler(t, vocab)
			for _, think := range []bool{false, true} {
				tag := pair.grammar(think, "parameter")
				text, err := xgrammar.ToolCallGBNF(filepath.Dir(compiler.Path()), string(tag), maxGrammarBytes)
				if err != nil || text == "" {
					t.Fatalf("portable grammar (think=%v) unavailable: %v", think, err)
				}
				converted, err := textGrammar(text)
				if err != nil {
					t.Fatal(err)
				}
				for _, wire := range wires {
					original := compileToolTestMatcher(t, compiler, tag)
					compact := compileToolTestMatcher(t, compiler, json.RawMessage(converted))
					masks := [2][]int32{make([]int32, (len(vocab.pieces)+31)/32), make([]int32, (len(vocab.pieces)+31)/32)}
					var prefix strings.Builder
					tokens := vocab.tokenize(wire)
					if len(tokens) == 0 {
						t.Fatalf("could not tokenize %q", wire)
					}
					for _, token := range append(tokens, vocab.eos) {
						for i, matcher := range []*xgrammar.Matcher{original, compact} {
							apply, err := matcher.Fill(masks[i])
							if err != nil {
								t.Fatal(err)
							}
							if !apply {
								for j := range masks[i] {
									masks[i][j] = -1
								}
							}
						}
						if !slices.Equal(masks[0], masks[1]) {
							t.Fatalf("think=%v: tool mask changed after %q, input %q", think, prefix.String(), wire)
						}
						if !toolTokenAllowed(masks[0], token) {
							break
						}
						if err := original.Accept(token); err != nil {
							t.Fatal(err)
						}
						if err := compact.Accept(token); err != nil {
							t.Fatal(err)
						}
						prefix.WriteString(vocab.pieces[token])
					}
				}
			}
		})
	}
}

func TestToolGrammarRejectsStructuralTagOnWire(t *testing.T) {
	tools, _ := toolConformanceFixture(t)
	frames := renderers.ToolCallFramesForRenderer("qwen3.5", tools)
	pair := newToolConformancePair("qwen3.5", tools, frames)
	engine := &grammarEngine{compiler: toolTestCompiler(t, newToolVocabulary(pair, ""))}
	tag := toolGrammar(frames, nil, "parameter")
	g, err := engine.compileToolGrammar(string(tag), &toolGrammarRequest{})
	if g != nil || err == nil {
		t.Fatalf("structural tag accepted as a wire grammar")
	}
}

func TestPortableToolGrammarRejectsEmbeddedNUL(t *testing.T) {
	frames := &model.ToolCallFrames{Triggers: []string{"<tool>"}}
	for i := range 16 {
		frames.Calls = append(frames.Calls, model.ToolCallFrame{
			Begin: "<tool>tool" + strconv.Itoa(i) + ":", End: "</tool>", Style: "qwen_xml",
			Schema: json.RawMessage(`{"type":"object","properties":{"p":{"enum":["abc\u0000def"]}},"required":["p"],"additionalProperties":false}`),
		})
	}
	const wire = "<tool>tool0:<parameter=p>\nabc\x00def\n</parameter>\n</tool>"
	truncated := strings.ReplaceAll(wire, "\x00def", "")
	vocab := newToolVocabulary(toolConformancePair{parser: "qwen3.5", frames: frames}, wire)
	compiler := toolTestCompiler(t, vocab)
	tag := string(toolGrammar(frames, nil, "parameter"))
	control := strings.ReplaceAll(tag, `\u0000`, "X")
	if text, err := xgrammar.ToolCallGBNF(filepath.Dir(compiler.Path()), control, maxGrammarBytes); err != nil || text == "" {
		t.Fatalf("the same grammar with an ordinary literal did not convert: %v", err)
	}
	for _, escaped := range []string{`\\0`, `\\u0000`} {
		printable := strings.ReplaceAll(tag, `\u0000`, escaped)
		if text, err := xgrammar.ToolCallGBNF(filepath.Dir(compiler.Path()), printable, maxGrammarBytes); err != nil || text == "" {
			t.Fatalf("printable escape %q prevented conversion: %v", escaped, err)
		}
	}
	if text, _ := xgrammar.ToolCallGBNF(filepath.Dir(compiler.Path()), tag, maxGrammarBytes); text != "" {
		t.Fatal("converted a tag whose literal would be truncated at an embedded NUL")
	}
	for _, sample := range []string{wire, truncated} {
		matcher := compileToolTestMatcher(t, compiler, json.RawMessage(tag))
		if err := vocab.accept(matcher, sample, true); (err == nil) != (sample == wire) {
			t.Fatalf("unexpected native match result for %q: %v", sample, err)
		}
	}
}

type completionTransport func(*http.Request) (*http.Response, error)

func (f completionTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	return f(request)
}

func TestToolCallGrammarAndStructuredFormat(t *testing.T) {
	tools, _ := toolConformanceFixture(t)
	frames := renderers.ToolCallFramesForRenderer("qwen3.5", tools)
	pair := newToolConformancePair("qwen3.5", tools, frames)
	vocab := newToolVocabulary(pair, "")
	compiler := toolTestCompiler(t, vocab)
	for _, tc := range []struct {
		name            string
		format          json.RawMessage
		wantToolGrammar bool
	}{
		{name: "structured output", format: json.RawMessage(`"json"`)},
		{name: "automatic tool grammar", wantToolGrammar: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got CompletionRequest
			client := &Client{client: &http.Client{Transport: completionTransport(func(r *http.Request) (*http.Response, error) {
				defer r.Body.Close()
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
					t.Fatal(err)
				}
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(""))}, nil
			})}}
			grammar := &llm.ToolCallGrammar{Frames: frames}
			if err := client.Completion(t.Context(), llm.CompletionRequest{Format: tc.format, ToolGrammar: grammar, ThinkingClose: []string{"</think>"}}, func(llm.CompletionResponse) {}); err != nil {
				t.Fatal(err)
			}
			if (got.ToolGrammar != nil) != tc.wantToolGrammar || (got.Grammar != "") != tc.wantToolGrammar {
				t.Fatalf("tool grammar selection: %+v, %s", got.ToolGrammar, got.Grammar)
			}
			if got.ToolGrammar != nil && len(got.ToolGrammar.Frames.Calls) != len(frames.Calls) {
				t.Fatal("runner transport omitted the tool schemas")
			}
			if tc.wantToolGrammar && string(got.Format) != "null" {
				t.Fatal("tool grammar populated the structured-output field")
			}
			if tc.wantToolGrammar {
				if !strings.Contains(got.Grammar, "root ::=") || strings.Contains(got.Grammar, "TagDispatch(") || strings.Contains(got.Grammar, "structural_tag") {
					t.Fatal("runner transport did not contain plain GBNF")
				}
				source, err := textGrammar(got.Grammar)
				if err != nil {
					t.Fatal(err)
				}
				matcher, err := compiler.Compile(source)
				if err != nil {
					t.Fatal(err)
				}
				matcher.Close()
			}
			if !tc.wantToolGrammar && (!strings.Contains(string(got.Format), `"value":"\u003c/think\u003e"`) || !strings.Contains(string(got.Format), `"json_schema":{"type":"object"}`)) {
				t.Errorf("structured-output framing missing: %s", got.Format)
			}
		})
	}
}

func TestToolGrammarSchemaTrimsOnlySchemaKeywords(t *testing.T) {
	raw := json.RawMessage(`{"description":"root","type":"object","properties":{"second":{"pattern":"^a","description":"field","type":"string"},"description":{"properties":{"pattern":{"pattern":"^b","description":"nested"}}}},"required":["second"],"const":{"description":"literal","pattern":"literal"}}`)
	for _, tt := range []struct {
		name, want string
		xml        bool
	}{
		{"Gemma", `{"type":"object","properties":{"second":{"pattern":"^a","type":"string"},"description":{"properties":{"pattern":{"pattern":"^b"}}}},"required":["second"],"const":{"description":"literal","pattern":"literal"}}`, false},
		{"XML", `{"type":"object","properties":{"second":{"type":"string"},"description":{"properties":{"pattern":{}}}},"required":["second"],"const":{"description":"literal","pattern":"literal"}}`, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := schemaWithoutKeyword(raw, "description")
			if tt.xml {
				got = schemaWithoutKeyword(got, "pattern")
			}
			if string(got) != tt.want {
				t.Fatalf("schema = %s, want %s", got, tt.want)
			}
		})
	}

	// The native schema parser can resolve pointers to a non-annotation object.
	ref := json.RawMessage(`{"description":{"type":"integer"},"properties":{"id":{"$ref":"#/description"}}}`)
	if got := schemaWithoutKeyword(ref, "description"); string(got) != string(ref) {
		t.Fatalf("schema reference target changed: %s", got)
	}

	const unknown = `{"type":"structural_tag","format":{"type":"json_schema","json_schema":{"description":"annotation","type":"string"},"unknown":true}}`
	if got := toolGrammarWithoutDescriptions(unknown); got != unknown {
		t.Fatalf("unrecognized structural tag changed: %s", got)
	}
}

func TestSelectedArgumentGrammarReusesEquivalentSchemas(t *testing.T) {
	call := model.ToolCallFrame{
		Begin:  "<|tool_call>call:fetch",
		End:    "<tool_call|>",
		Style:  "gemma",
		Schema: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string","enum":["Oslo"]}}}`),
	}
	source := toolGrammarWithoutDescriptions(string(selectedArgumentGrammar(call, "")))
	call.Begin = "<|tool_call>call:fetch_more"
	call.Schema = json.RawMessage(`{"type":"object","properties":{"city":{"description":"Updated documentation","type":"string","enum":["Oslo"]}}}`)
	if got := toolGrammarWithoutDescriptions(string(selectedArgumentGrammar(call, ""))); got != source {
		t.Fatal("the tool name or description changed the argument grammar")
	}
	call.Schema = json.RawMessage(strings.ReplaceAll(string(call.Schema), "Oslo", "Paris"))
	if got := toolGrammarWithoutDescriptions(string(selectedArgumentGrammar(call, ""))); got == source {
		t.Fatal("the new enum was not reflected in the argument grammar")
	}
}

func TestToolGrammarSourceCachePromotesHits(t *testing.T) {
	var client Client
	var tags [len(client.toolGrammars)]json.RawMessage
	for i := range client.toolGrammars {
		value := string(rune('a' + i))
		tags[i] = json.RawMessage(`{"type":"structural_tag","format":{"type":"const_string","value":"` + value + `"}}`)
		client.toolGrammars[i] = toolGrammarSource{tag: string(tags[i]), text: value}
	}
	if text, err := client.prepareToolGBNF(t.Context(), tags[2], &toolGrammarRequest{}); text != "c" || err != nil {
		t.Fatalf("cache hit returned %q, %v", text, err)
	}
	for i, want := range []string{"c", "a", "b", "d"} {
		if got := client.toolGrammars[i].text; got != want {
			t.Errorf("cache entry %d is %q, want %q", i, got, want)
		}
	}
}

func TestGemmaToolGrammarChecksKeysOnlyInSchemas(t *testing.T) {
	for _, tc := range []struct {
		name   string
		schema string
		fits   bool
	}{
		{"example", `{"type":"object","examples":[{"properties":{"a b":"value"}}]}`, true},
		{"const", `{"type":"object","properties":{"x":{"const":{"properties":{"a b":"value"}}}}}`, true},
		{"nested property", `{"type":"object","properties":{"x":{"items":{"properties":{"a b":{}}}}}}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var tools api.Tools
			input := `[{"type":"function","function":{"name":"inspect","parameters":` + tc.schema + `}}]`
			if err := json.Unmarshal([]byte(input), &tools); err != nil {
				t.Fatal(err)
			}
			frames := renderers.ToolCallFramesForRenderer("gemma4-small", tools)
			if frames == nil || len(toolGrammar(frames, nil, "function")) == 0 {
				t.Fatal("lost function framing")
			}
			got := len(frames.Calls[0].Schema) != 0
			if got != tc.fits {
				t.Fatalf("enforceable argument schema = %t, want %t", got, tc.fits)
			}
		})
	}
}

func TestGemmaToolGrammarPreservesPropertyChoices(t *testing.T) {
	var tools api.Tools
	if err := json.Unmarshal([]byte(`[{"type":"function","function":{"name":"inspect","parameters":{
		"type":"object","additionalProperties":false,"required":["id","limits"],"properties":{
			"id":{"type":"integer"},
			"label":{"type":"boolean"},
			"limits":{"type":"object","additionalProperties":false,"required":["max_depth","include_hidden"],
				"properties":{"max_depth":{"type":"integer"},"include_hidden":{"type":"boolean"}}}
		}
	}}}]`), &tools); err != nil {
		t.Fatal(err)
	}
	frames := renderers.ToolCallFramesForRenderer("gemma4", tools)
	pair := newToolConformancePair("gemma4", tools, frames)
	tag := pair.grammar(false, "parameter")
	const prefix = "<|tool_call>call:inspect{"
	const suffix = "}<tool_call|>"
	vocab := newToolVocabulary(pair, prefix+"id:1,limits:{include_hidden:false,max_depth:2}"+suffix)
	compiler := toolTestCompiler(t, vocab)
	if err := vocab.accept(compileToolTestMatcher(t, compiler, tag), "<|channel>"+prefix+"id:1,limits:{include_hidden:false,max_depth:2}"+suffix, true); err == nil {
		t.Fatal("an assistant response must not reopen an unmodeled thinking channel")
	}
	for _, tt := range []struct {
		name, properties string
		wantAccepted     bool
	}{
		{"sorted order", "id:1,limits:{include_hidden:false,max_depth:2}", true},
		{"declared nested order", "id:1,limits:{max_depth:2,include_hidden:false}", true},
		{"alternate root and nested order", "limits:{max_depth:2,include_hidden:true},id:1", true},
		{"optional property first", "label:false,limits:{include_hidden:false,max_depth:2},id:1", true},
		{"optional property last", "id:1,limits:{include_hidden:false,max_depth:2},label:false", true},
		{"missing root property", "limits:{max_depth:2,include_hidden:false}", false},
		{"duplicate root property", "id:1,limits:{max_depth:2,include_hidden:false},id:1", false},
		{"unknown root property", "id:1,limits:{max_depth:2,include_hidden:false},extra:0", false},
		{"missing nested property", "id:1,limits:{max_depth:2}", false},
		{"duplicate nested property", "id:1,limits:{max_depth:2,max_depth:2}", false},
		{"unknown nested property", "id:1,limits:{max_depth:2,include_hidden:false,extra:0}", false},
		{"wrong type", "id:1,limits:{max_depth:2,include_hidden:0}", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			match := compileToolTestMatcher(t, compiler, tag)
			err := vocab.accept(match, prefix+tt.properties+suffix, true)
			if (err == nil) != tt.wantAccepted {
				t.Fatalf("accepted=%t, want %t, matcher error: %v", err == nil, tt.wantAccepted, err)
			}
		})
	}
}

func TestToolGrammarKeepsOriginalSchemaWhenAlternateExceedsLimit(t *testing.T) {
	tools, _ := toolConformanceFixture(t)
	frames := renderers.ToolCallFramesForRenderer("gemma4", tools)
	original := toolGrammar(frames, nil, "parameter")
	frames.Calls[0].AlternateSchema = json.RawMessage(`{"description":"` + strings.Repeat("a", maxGrammarBytes) + `"}`)
	if got := toolGrammar(frames, nil, "parameter"); string(got) != string(original) {
		t.Fatalf("grammar changed when alternate schema exceeded the limit, lengths %d and %d", len(got), len(original))
	}
}
