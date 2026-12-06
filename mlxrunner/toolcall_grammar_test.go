package mlxrunner

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/renderers"
)

func TestToolCallGrammarCompile(t *testing.T) {
	tools, _ := toolConformanceFixture(t)
	frames := renderers.ToolCallFramesForRenderer("qwen3.5", tools)
	pair := newToolConformancePair("qwen3.5", tools, frames)
	vocab := newToolVocabulary(pair, "")
	engine := &grammarEngine{compiler: toolTestCompiler(t, vocab)}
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
		for _, mode := range []struct {
			name, level string
		}{{"automatic", ""}, {"explicit", "parameter"}} {
			t.Run(tc.name+"/"+mode.name, func(t *testing.T) {
				job, err := engine.prepare(tc.source, &toolGrammarRequest{
					Layout: "qwen3.5", Level: mode.level, Count: len(tools),
				})
				if err != nil {
					t.Fatal(err)
				}
				defer job.close()
				g, err := job.resolve(t.Context())
				if mode.level == "parameter" && !tc.valid {
					var status api.StatusError
					if g != nil || !errors.As(err, &status) || status.StatusCode != http.StatusBadRequest {
						t.Fatalf("grammar = %v, error = %v, want HTTP 400", g, err)
					}
				} else if err != nil || (g != nil) != tc.valid {
					t.Fatalf("grammar present = %t, error = %v, want present = %t", g != nil, err, tc.valid)
				}
			})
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
	for _, tc := range []struct {
		name            string
		format          json.RawMessage
		level           string
		wantToolGrammar bool
	}{
		{name: "structured output", format: json.RawMessage(`"json"`), level: "parameter"},
		{name: "automatic tool grammar", wantToolGrammar: true},
		{name: "required parameter grammar", level: "parameter", wantToolGrammar: true},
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
			grammar := &llm.ToolCallGrammar{Frames: frames, Level: tc.level}
			if err := client.Completion(t.Context(), llm.CompletionRequest{Format: tc.format, ToolGrammar: grammar, ThinkingClose: []string{"</think>"}}, func(llm.CompletionResponse) {}); err != nil {
				t.Fatal(err)
			}
			if (got.ToolGrammar != nil) != tc.wantToolGrammar || strings.Contains(string(got.Format), "triggered_tags") != tc.wantToolGrammar {
				t.Fatalf("tool grammar selection: %+v, %s", got.ToolGrammar, got.Format)
			}
			if got.ToolGrammar != nil && got.ToolGrammar.Level != tc.level {
				t.Fatalf("completion transported tool mode %q, want %q", got.ToolGrammar.Level, tc.level)
			}
			if tc.wantToolGrammar && !strings.Contains(string(got.Format), "<tool_call>") {
				t.Fatal("completion transport changed the tool grammar's byte encoding")
			}
			if tc.wantToolGrammar && !strings.Contains(string(got.Format), `"required":`) {
				t.Fatal("tool call grammar omitted required parameters")
			}
			if !tc.wantToolGrammar && (!strings.Contains(string(got.Format), `"value":"\u003c/think\u003e"`) || !strings.Contains(string(got.Format), `"json_schema":{"type":"object"}`)) {
				t.Errorf("structured-output framing missing: %s", got.Format)
			}
		})
	}
}

func TestXMLPatternRemovalPreservesProperties(t *testing.T) {
	raw := json.RawMessage(`{"type":"object","properties":{"second":{"pattern":"^a","type":"string"},"pattern":{"properties":{"first":{"pattern":"^b"}}}},"required":["second"]}`)
	want := `{"type":"object","properties":{"second":{"type":"string"},"pattern":{"properties":{"first":{}}}},"required":["second"]}`
	if got := schemaWithoutXMLPatterns(raw); string(got) != want {
		t.Fatalf("schema = %s, want %s", got, want)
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
			source := toolGrammar(frames, nil, "parameter")
			if (len(source) != 0) != tc.fits {
				t.Fatalf("parameter grammar present = %t, want %t", len(source) != 0, tc.fits)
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
