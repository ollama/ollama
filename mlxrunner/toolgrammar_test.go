package mlxrunner

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math/rand"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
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

func checkGemma4Grammar(t *testing.T, grammar, input string, valid bool) {
	t.Helper()
	engine, vocab := gemma4TestEngine(t)
	compilation, err := engine.prepare(nil, grammar)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(compilation.close)
	g, err := compilation.resolve(t.Context())
	if err != nil {
		t.Fatalf("%v\n%s", err, grammar)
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
	engine, _ := gemma4TestEngine(t)
	const invalid = "root ::= missing"
	c, err := engine.prepare(nil, invalid)
	if err != nil {
		t.Fatal(err)
	}
	defer c.close()
	if g, err := c.resolve(t.Context()); err != nil || g != nil {
		t.Fatalf("expected unconstrained fallback, got grammar %v, error %v", g, err)
	}

	// The same failure in an explicit format is still a request error.
	c, err = engine.prepare(json.RawMessage(toolGrammarTag(invalid)), `root ::= "ok"`)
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
	var tools api.Tools
	for _, name := range []string{"get_weather", "search", "mcp.other-tool", "now", "record", "record  card", "数量", "f", `quo"te\`, ""} {
		tools = append(tools, api.Tool{Type: "function", Function: api.ToolFunction{Name: name}})
	}
	tools[0].Function.Parameters.Properties = api.NewToolPropertiesMap()
	tools[0].Function.Parameters.Properties.Set("days", api.ToolProperty{})
	p := parsers.ParserForName("gemma4").(*parsers.Gemma4Parser)
	p.Init(tools, nil, nil)

	// Text is free and calls only need the right format: any short tool name,
	// keys in any order and any well-formed values pass.
	accepted := []string{
		"Just text, <b>, a <| and even <|tool_call without the close.<eos>",
		"<|channel>thought\nThinking.<channel|>Sure.<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|><eos>",
		"<|tool_call>call:get_weather{days:3,location:<|\"|>a<|b <<c\n\"d\"<|\"|>}<tool_call|>" +
			"<|tool_call>call:search{filters:{tags:[<|\"|>x<|\"|>,<|\"|>y<|\"|>]},limit:null,query:<|\"|>q<|\"|>}<tool_call|><eos>",
		"<|tool_call>call:mcp.other-tool{zeta:-1.5e-3,my key:true,o:{},a:[],unit:<|\"|>kelvin<|\"|>}<tool_call|>done<eos>",
		"<|tool_call>call:now{}<tool_call|><eos>",
		`<|tool_call>call:quo"te\{}<tool_call|><eos>`,
		"<|tool_call>call:python3:~/tools/calc.py{}<tool_call|><eos>",          // not one of the tools
		"<|tool_call>call:" + strings.Repeat("n", 128) + "{}<tool_call|><eos>", // longest name
		"Literal <|tool_call>. Also <|tool_call> and <|tool_call><eos>",
		`<|tool_call>call:record  card{"a:b":"say \"hi\" \u2603","":"<tool_call|>",x:["true",null]}<tool_call|><eos>`,
		`<|tool_call><|tool_call>call:record{"a\"b":"c\\d"}<tool_call|><eos>`,
		`<é<|tool_call>call:数量{é:"☃",rows:[1,{数量:true}]}<tool_call|><eos>`,
		`<|tool_call>call:f{a:[{},{b:[[],{c:1]},{d:2,e:3],g:null}<tool_call|><eos>`,                  // "]" closing open objects
		`<|tool_call>call:f{a:[{b:1},{c:2},days:[{d:3},days:4}<tool_call|><eos>`,                     // lists without "]"
		`<|tool_call>call:f{a:[{b:1}, {c:2}, 3]}<tool_call|><eos>`,                                   // space between list items
		`<|tool_call>call:f{a:<|"|>b}<tool_call|><|tool_call>call:f{a:<|"|>c<|"|>}<tool_call|><eos>`, // unclosed string
		`<|tool_call>call:f{a:[1,{b:<|"|>c<|"|>},{d:<|"|>e<f}]}<tool_call|>done<eos>`,                // unclosed string in a list
		`<|tool_call>call:f{a:[{b:<|"|>c<|"|>,d:[{e:<|"|>f}]}]}<tool_call|><eos>`,                    // unclosed string in a list in a list
		"Write `<|tool_call>call:tool_name{...}<tool_call|>`, or **`<|tool_call>call{}`**.<eos>",     // shown in inline code
		"Like this:\n```\n<|tool_call>call:tool_name{...}\n```\n  ```json\n  <|tool_call>call{<eos>", // shown in code blocks
		"```\n# Two calls\n<|tool_call>call:a{...}\n<|tool_call>call:b{...}\n```<eos>",               // several in one block
		"```go\nx\n<channel|>```\n<|tool_call>call{<eos>",                                            // block left open in a thought
	}
	// Each ends at the first token the grammar must refuse.
	rejected := []string{
		"<|tool_call>call{",                                         // no colon or name
		"<|tool_call>call:{",                                        // no name
		"<|tool_call>call:grep ",                                    // shell command as a name (#20898)
		"<|tool_call>call:" + strings.Repeat("n", 129),              // name that is too long
		"<|tool_call>call:get_weather(",                             // name with a parenthesis (#20022)
		"<|tool_call>call: ",                                        // leading space in a name
		"<|tool_call>call:f\t",                                      // control character in a name
		`<|tool_call>call:f{a:"\q`,                                  // invalid escape
		`<|tool_call>call:f{a:"\u12x`,                               // invalid Unicode escape
		`<|tool_call>call:f{a:"open<eos>`,                           // unclosed JSON string
		"<|tool_call>call:search{glob:*",                            // unquoted string
		"<|tool_call>call:get_weather{location:'",                   // single quotes
		`<|tool_call>call:f{"bad\x`,                                 // invalid escape in a quoted key
		"<|tool_call>call:f{ ",                                      // leading space in a key
		"<|tool_call>call:f{a :",                                    // trailing space in a key
		"<|tool_call>call:f{a\\",                                    // unescaped backslash
		"<|tool_call>call:f{a: ",                                    // space after a key
		"<|tool_call>call:f{a=",                                     // key=value (#17882)
		"<|tool_call>call:f{a:1,}",                                  // trailing comma
		"<|tool_call>call:f{rows:[1,]",                              // nested trailing comma
		"<|tool_call>call:f{rows:[{a:1},b",                          // list without "]", then no tool's argument
		"<|tool_call>call:f{rows:[{a:1}}",                           // list without "]" at the end of a call
		"<|tool_call>call:f{rows:[{a:1,]",                           // trailing comma in an open object
		"<|tool_call>call:f{a:\"a\n",                                // unescaped newline
		"<|tool_call>call:f{}<eos>",                                 // missing close tag
		"<|tool_call>call:f{a:y",                                    // not a value
		"<|tool_call>call:f{a:1} ",                                  // text before the close
		"<|tool_call>call:f{a:<|\"|>b}<eos>",                        // unclosed string without the close tag
		"<|tool_call>call:f{a:1}<tool_call|><|tool_call>call:<eos>", // call cut short
		"Run `go test`<|tool_call>call{",                            // after inline code
		"Run `cat <<EOF\n1\nEOF`<|tool_call>call{",                  // after inline code over several lines
		"```go\nx\n```<|tool_call>call{",                            // after a code block
		"```go\nx\n```\n<|tool_call>call{",                          // on the line after a code block
		"```md\n```go\nx\n```\n```\n<|tool_call>call{",              // after a block inside a block
	}
	for _, s := range accepted {
		checkGemma4Grammar(t, p.Grammar(), s, true)
	}
	for _, s := range rejected {
		checkGemma4Grammar(t, p.Grammar(), s, false)
	}
}

// The grammar must leave a tag alone wherever the parser takes it as text, or the
// model can't finish showing a call. A call without a name tells the two apart.
func TestGemma4ToolGrammarMatchesParser(t *testing.T) {
	engine, vocab := gemma4TestEngine(t)
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "f"}}}
	pieces := []string{
		"`", "``", "```", "```go\n", "\n```\n", "\n", " ", "(", "a", "b c", "<", "<|tool_call>", "é",
		"<channel|>", "<|channel>thought\n", "<|tool_call>call:f{}<tool_call|>", "call:f{}<tool_call|>",
	}
	rng := rand.New(rand.NewSource(1))
	seen := map[bool]int{}
	for range 1000 {
		var sb strings.Builder
		for range rng.Intn(10) {
			sb.WriteString(pieces[rng.Intn(len(pieces))])
		}
		text := sb.String() + "<|tool_call>call{}"

		p := parsers.ParserForName("gemma4").(*parsers.Gemma4Parser)
		p.Init(tools, &api.Message{Role: "user"}, &api.ThinkValue{Value: true})
		var err error
		for _, id := range gemma4Tokenize(t, vocab, text) {
			if _, _, _, err = p.Add(vocab[id], false); err != nil {
				break
			}
		}
		if err == nil {
			_, _, _, err = p.Add("<tool_call|>", true)
		}

		compilation, cerr := engine.prepare(nil, p.Grammar())
		if cerr != nil {
			t.Fatal(cerr)
		}
		g, cerr := compilation.resolve(t.Context())
		if cerr != nil {
			t.Fatal(cerr)
		}
		refused := slices.ContainsFunc(gemma4Tokenize(t, vocab, text), func(id int32) bool { return g.m.Accept(id) != nil })
		compilation.close()

		seen[refused]++
		if refused && err == nil {
			t.Errorf("%q is text to the parser, but the grammar refuses it", text)
		}
	}
	if seen[true] < 100 || seen[false] < 100 {
		t.Errorf("refused %d texts and allowed %d", seen[true], seen[false])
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

	_, _, calls, err := p.Add(raw, true)
	if err != nil || len(calls) != 1 {
		t.Fatalf("calls %v, error %v", calls, err)
	}
	want := map[string]any{"edits": []any{map[string]any{"newText": newText, "oldText": oldText}}, "path": "greet.go"}
	if diff := cmp.Diff(want, calls[0].Function.Arguments.ToMap()); diff != "" {
		t.Errorf("arguments (-want +got):\n%s", diff)
	}
	checkGemma4Grammar(t, p.Grammar(), raw+"<eos>", true)
}

func TestGemma4ToolRoundTrip(t *testing.T) {
	tools := api.Tools{
		{Type: "function", Function: api.ToolFunction{Name: "record"}},
		{Type: "function", Function: api.ToolFunction{Name: "record card"}},
	}
	var calls []api.ToolCall
	if err := json.Unmarshal([]byte(`[
		{"function":{"name":"record","arguments":{"display name":"Ada","$filter":true,"x-y":[{"user.id":3},null]}}},
		{"function":{"index":1,"name":"record","arguments":{"text":"before <tool_call|> <|channel> <|tool_call>call:f{}<tool_call|> after"}}},
		{"function":{"index":2,"name":"record card","arguments":{"a:b":"<|\"|>","数量":"☃","nested":[{"":"empty key"," x ":"spaced","a\\b":"path","\"":"quote","x,y":"comma","a<b":"bracket","a=b":"equals","type":"string"}]}}}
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
			checkGemma4Grammar(t, newParser().Grammar(), reply+"<eos>", true)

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
