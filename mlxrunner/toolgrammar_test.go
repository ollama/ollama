package mlxrunner

import (
	"encoding/json"
	"errors"
	"io/fs"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
)

var gemma4TestTokens = []string{"<|tool_call>", "<tool_call|>", `<|"|>`, "<|channel>", "<channel|>", "<eos>", "\n", "\t", "é", "数", "量", "☃"}

// gemma4TestVocab has Gemma 4's markers as single tokens and every
// printable ASCII character so the matcher sees partial markers too.
func gemma4TestVocab() []string {
	vocab := slices.Clone(gemma4TestTokens)
	for c := byte(' '); c <= '~'; c++ {
		vocab = append(vocab, string(c))
	}
	return vocab
}

func gemma4Tokenize(t *testing.T, vocab []string, s string) []int32 {
	t.Helper()
	var ids []int32
	for s != "" {
		n := 1
		for _, special := range gemma4TestTokens {
			if strings.HasPrefix(s, special) {
				n = len(special)
			}
		}
		id := slices.Index(vocab, s[:n])
		if id < 0 {
			t.Fatalf("no token for %q", s[:n])
		}
		ids = append(ids, int32(id))
		s = s[n:]
	}
	return ids
}

func gemma4TestEngine(t *testing.T) (*grammarEngine, []string) {
	t.Helper()
	path, err := mlx.LoadedLibraryPath()
	if err != nil {
		t.Skipf("native MLX payload is not built: %v", err)
	}
	vocab := gemma4TestVocab()
	eos := int32(slices.Index(vocab, "<eos>"))
	compiler, err := xgrammar.New(filepath.Dir(path), vocab, len(vocab), []int32{eos}, 8, 128<<20)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("native xgrammar payload is not built: %v", err)
	} else if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(compiler.Close)

	return &grammarEngine{compiler: compiler, words: (len(vocab) + 31) / 32}, vocab
}

func checkGemma4Grammar(t *testing.T, req llm.CompletionRequest, input string, valid bool) {
	t.Helper()
	engine, vocab := gemma4TestEngine(t)
	compilation, err := engine.prepare(nil, req.Grammar, gemma4Tokenize(t, vocab, req.GrammarPrefix))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(compilation.close)
	g, err := compilation.resolve(t.Context())
	if err != nil {
		t.Fatalf("%v\n%s", err, req.Grammar)
	}
	if g == nil {
		t.Fatal("missing tool grammar")
	}
	matcher := g.m

	ids := gemma4Tokenize(t, vocab, input)
	// A speculative pass must roll back and agree with one token at a time.
	draft := make([]int32, (len(ids)+1)*engine.words)
	if _, err := engine.fill(g, draft, ids); err != nil {
		t.Fatal(err)
	}
	mask := make([]int32, engine.words)
	for i, id := range ids {
		active, err := matcher.Fill(mask)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(mask, draft[i*engine.words:(i+1)*engine.words]) {
			t.Fatalf("%q: draft mask differs before token %d (%q)", input, i, vocab[id])
		}
		// Invalid fixtures end on the first forbidden token.
		want := valid || i < len(ids)-1
		allowed := !active || mask[id/32]&(1<<uint(id%32)) != 0
		if err := matcher.Accept(id); allowed != want || (err == nil) != want {
			t.Fatalf("%q: token %d (%q) allowed=%v, accept error=%v, want allowed=%v", input, i, vocab[id], allowed, err, want)
		}
	}
	if valid && !matcher.Terminated() {
		t.Fatalf("%q: not terminated", input)
	}
}

func TestToolGrammarFallback(t *testing.T) {
	engine, vocab := gemma4TestEngine(t)
	const invalid = "root ::= missing"
	for _, tc := range []struct{ name, grammar, prefix string }{
		{"compile error", invalid, ""},
		{"invalid prefix", `root ::= "ok"`, "x"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, err := engine.prepare(nil, tc.grammar, gemma4Tokenize(t, vocab, tc.prefix))
			if err != nil {
				t.Fatal(err)
			}
			defer c.close()
			if g, err := c.resolve(t.Context()); err != nil || g != nil {
				t.Fatalf("expected unconstrained fallback, got grammar %v, error %v", g, err)
			}
		})
	}

	// The same failure in an explicit format is still a request error.
	c, err := engine.prepare(json.RawMessage(toolGrammarTag(invalid)), `root ::= "ok"`, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer c.close()
	var status api.StatusError
	if _, err := c.resolve(t.Context()); !errors.As(err, &status) || status.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected bad request, got %v", err)
	}
}

func TestGemma4ToolGrammar(t *testing.T) {
	p := parsers.ParserForName("gemma4").(*parsers.Gemma4Parser)
	p.Init(api.Tools{{Type: "function", Function: api.ToolFunction{Name: "get_weather"}}}, nil, nil)
	var req llm.CompletionRequest
	req.Grammar, req.GrammarPrefix = p.ToolCallGrammar("", true)

	// Text is free and calls only need the right format: any tool name,
	// keys in any order and any well-formed values pass.
	accepted := []string{
		"Just text, <b>, a <| and even <|tool_call without the close.<eos>",
		"<|channel>thought\nThinking.<channel|>Sure.<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|><eos>",
		"<|tool_call>call:get_weather{days:3,location:<|\"|>a<|b <<c\n\"d\"<|\"|>}<tool_call|>" +
			"<|tool_call>call:search{filters:{tags:[<|\"|>x<|\"|>,<|\"|>y<|\"|>]},limit:null,query:<|\"|>q<|\"|>}<tool_call|><eos>",
		"<|tool_call>call:mcp.other-tool{zeta:-1.5e-3,my key:true,o:{},a:[],unit:<|\"|>kelvin<|\"|>}<tool_call|>done<eos>",
		"<|tool_call>call:now{}<tool_call|><eos>",
		"Literal <|tool_call>. Also <|tool_call>caller and <|tool_call><eos>",
		`<|tool_call>call:record  card{"a:b":"say \"hi\" \u2603","":"<tool_call|>",x:["true",null]}<tool_call|><eos>`,
		`<|tool_call>call<|tool_call>call:record{"a\"b":"c\\d"}<tool_call|><eos>`,
		`<é<|tool_call>call:数量{é:"☃",rows:[1,{数量:true}]}<tool_call|><eos>`,
		`<|tool_call>call:f{a:[{},{b:[[],{c:1]},{d:2,e:3],g:null}<tool_call|><eos>`, // "]" closing open objects
	}
	// Each ends at the first token the grammar must refuse.
	rejected := []string{
		"<|tool_call>call:{",                                        // no name
		"<|tool_call>call:get_weather(",                             // name with a parenthesis (#20022)
		"<|tool_call>call: ",                                        // leading space in a name
		"<|tool_call>call:f {",                                      // trailing space in a name
		`<|tool_call>call:f{a:"\q`,                                  // invalid escape
		`<|tool_call>call:f{a:"\u12x`,                               // invalid Unicode escape
		`<|tool_call>call:f{a:"open<eos>`,                           // unclosed JSON string
		"<|tool_call>call:grep{glob:*",                              // unquoted string
		"<|tool_call>call:get_weather{location:'",                   // single quotes
		`<|tool_call>call:f{"bad\x`,                                 // invalid escape in a quoted key
		"<|tool_call>call:f{ ",                                      // leading space in a key
		"<|tool_call>call:f{a :",                                    // trailing space in a key
		"<|tool_call>call:f{a\\",                                    // unescaped backslash
		"<|tool_call>call:f{a: ",                                    // space after a key
		"<|tool_call>call:f{a:1,}",                                  // trailing comma
		"<|tool_call>call:f{rows:[1,]",                              // nested trailing comma
		"<|tool_call>call:f{rows:[{a:1,]",                           // trailing comma in an open object
		"<|tool_call>call:f{a:\"a\n",                                // unescaped newline
		"<|tool_call>call:f\t",                                      // control character in name
		"<|tool_call>call:f{}<eos>",                                 // missing close tag
		"<|tool_call>call:f{a:y",                                    // not a value
		"<|tool_call>call:f{a:1} ",                                  // text before the close
		"<|tool_call>call:f{a:<|\"|>b}<tool_call|><eos>",            // unclosed string
		"<|tool_call>call:f{a:1}<tool_call|><|tool_call>call:<eos>", // call cut short
	}
	for _, s := range accepted {
		checkGemma4Grammar(t, req, s, true)
	}
	for _, s := range rejected {
		checkGemma4Grammar(t, req, s, false)
	}
}

// gemma4:12b left out the "}" before "]" in this edit. The grammar has to let it
// through: blocked there, the model fills the list with junk or never ends it.
func TestGemma4ToolGrammarUnclosedEdit(t *testing.T) {
	const oldText = "func greet(w io.Writer, name string) error {\n\t_, err := fmt.Fprintf(w, \"Helo, %s!\\n\", name)\n\treturn err\n}"
	newText := strings.Replace(oldText, "Helo", "Hello", 1)
	raw := `<|tool_call>call:edit{edits:[{newText:<|"|>` + newText + `<|"|>,oldText:<|"|>` + oldText + `<|"|>],path:<|"|>greet.go<|"|>}<tool_call|>`

	p := parsers.ParserForName("gemma4").(*parsers.Gemma4Parser)
	p.Init(api.Tools{{Type: "function", Function: api.ToolFunction{Name: "edit"}}}, nil, nil)
	var req llm.CompletionRequest
	req.Grammar, req.GrammarPrefix = p.ToolCallGrammar("", true)

	_, _, calls, err := p.Add(raw, true)
	if err != nil || len(calls) != 1 {
		t.Fatalf("calls %v, error %v", calls, err)
	}
	want := map[string]any{"edits": []any{map[string]any{"newText": newText, "oldText": oldText}}, "path": "greet.go"}
	if diff := cmp.Diff(want, calls[0].Function.Arguments.ToMap()); diff != "" {
		t.Errorf("arguments (-want +got):\n%s", diff)
	}
	checkGemma4Grammar(t, req, raw+"<eos>", true)
}

func TestGemma4ToolGrammarReuse(t *testing.T) {
	const open = "<|channel>thought\n"
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "record"}}}
	think := &api.ThinkValue{Value: true}
	p := parsers.ParserForName("gemma4").(*parsers.Gemma4Parser)
	var first, followup llm.CompletionRequest
	p.Init(tools, &api.Message{Role: "user"}, think)
	first.Grammar, first.GrammarPrefix = p.ToolCallGrammar("<|turn>model\n", true)
	p.Init(tools, &api.Message{Role: "tool"}, think)
	followup.Grammar, followup.GrammarPrefix = p.ToolCallGrammar("<tool_response|>"+open, true)

	// XGrammar caches the serialized structural tag.
	if first.Grammar == "" || toolGrammarTag(first.Grammar) != toolGrammarTag(followup.Grammar) {
		t.Fatal("tool result changed the MLX grammar cache key")
	}
	if first.GrammarPrefix != "" || followup.GrammarPrefix != open {
		t.Fatalf("unexpected grammar prefixes %q and %q", first.GrammarPrefix, followup.GrammarPrefix)
	}
	t.Run("prefilled matcher", func(t *testing.T) {
		checkGemma4Grammar(t, followup, "<|tool_call>call:", false)
		checkGemma4Grammar(t, followup, "<eos>", false)
		checkGemma4Grammar(t, followup, "<channel|><|tool_call>call:record{}<tool_call|><eos>", true)
	})
}

func TestGemma4ToolRoundTrip(t *testing.T) {
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "record"}}}
	var calls []api.ToolCall
	if err := json.Unmarshal([]byte(`[
		{"function":{"name":"record","arguments":{"display name":"Ada","$filter":true,"x-y":[{"user.id":3},null]}}},
		{"function":{"index":1,"name":"record","arguments":{"text":"before <tool_call|> <|channel> <|tool_call>call:f{}<tool_call|> after"}}},
		{"function":{"index":2,"name":"record card","arguments":{"a:b":"<|\"|>","数量":"☃","nested":[{"":"empty key"," x ":"spaced","a\\b":"path","\"":"quote","x,y":"comma","a<b":"bracket","type":"string"}]}}}
	]`), &calls); err != nil {
		t.Fatal(err)
	}
	// The renderer sorts argument keys.
	args := cmp.Transformer("Arguments", func(a api.ToolCallFunctionArguments) map[string]any { return a.ToMap() })

	for _, tc := range []struct {
		name, renderer, thought string
		followup                bool
	}{
		{"plain", "gemma4-small", "", false},
		{"thinking", "gemma4-large", "Checking <circle> <|chanx> <|tool_caller> and <|tool_call>.", false},
		{"after tool result", "gemma4-large", "", true},
		{"thinking after tool result", "gemma4-small", "Checking again.", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			think := &api.ThinkValue{Value: tc.thought != ""}
			messages := []api.Message{{Role: "user", Content: "Record these."}}
			if tc.followup {
				messages = append(messages, api.Message{Role: "assistant", ToolCalls: calls[:1]}, api.Message{Role: "tool", Content: "ok"})
			}
			render := func(messages []api.Message) string {
				t.Helper()
				text, err := renderers.RenderWithRenderer(tc.renderer, messages, tools, think)
				if err != nil {
					t.Fatal(err)
				}
				return text
			}
			prompt := render(messages)
			want := api.Message{Role: "assistant", Thinking: tc.thought, ToolCalls: calls}
			full := render(append(messages, want))

			// Only the generated part of the turn goes through the parser.
			reply, ok := strings.CutPrefix(full, prompt)
			if !ok {
				t.Fatalf("rendered turn does not start with the generation prompt: %q", full)
			}
			reply, ok = strings.CutSuffix(reply, "<|tool_response>")
			if !ok {
				t.Fatalf("missing tool response boundary in %q", reply)
			}

			newParser := func() *parsers.Gemma4Parser {
				p := parsers.ParserForName("gemma4").(*parsers.Gemma4Parser)
				p.Init(tools, &messages[len(messages)-1], think)
				return p
			}
			t.Run("grammar", func(t *testing.T) {
				for _, canPrefill := range []bool{false, true} {
					var req llm.CompletionRequest
					req.Grammar, req.GrammarPrefix = newParser().ToolCallGrammar(prompt, canPrefill)
					checkGemma4Grammar(t, req, reply+"<eos>", true)
					if think.Bool() {
						prefix, _, _ := strings.Cut(reply, "<channel|>")
						checkGemma4Grammar(t, req, prefix+"<|tool_call>call:", false)
					}
				}
			})

			for _, size := range []int{len(reply), 1} {
				p := newParser()
				got := api.Message{Role: "assistant"}
				for i := 0; i < len(reply); i += size {
					end := min(i+size, len(reply))
					text, reasoning, chunk, err := p.Add(reply[i:end], end == len(reply))
					if err != nil {
						t.Fatal(err)
					}
					got.Content += text
					got.Thinking += reasoning
					got.ToolCalls = append(got.ToolCalls, chunk...)
				}
				if diff := cmp.Diff(want, got, args); diff != "" {
					t.Errorf("chunk size %d (-want +got):\n%s", size, diff)
				}
			}
		})
	}
}
