package mlxrunner

import (
	"errors"
	"io/fs"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/parsers"
)

var gemma4Specials = []string{"<|tool_call>", "<tool_call|>", `<|"|>`, "<|channel>", "<channel|>", "<eos>"}

// gemma4TestVocab has Gemma 4's markers as single tokens and every
// printable ASCII character, so any test text tokenizes.
func gemma4TestVocab() []string {
	vocab := slices.Clone(gemma4Specials)
	vocab = append(vocab, "\n")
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
		for _, special := range gemma4Specials {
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

func gemma4ToolGrammarMatcher(t *testing.T) (*xgrammar.Matcher, []string) {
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

	p := parsers.ParserForName("gemma4")
	p.Init([]api.Tool{{Type: "function", Function: api.ToolFunction{Name: "get_weather"}}}, nil, nil)
	grammar := p.(interface{ ToolCallGrammar() string }).ToolCallGrammar()
	matcher, err := compiler.Compile(string(requestGrammar(llm.CompletionRequest{Grammar: grammar})))
	if err != nil {
		t.Fatalf("%v\n%s", err, grammar)
	}
	t.Cleanup(matcher.Close)
	return matcher, vocab
}

func TestGemma4ToolGrammar(t *testing.T) {
	// Text is free and calls only need the right format: any tool name,
	// keys in any order and any well-formed values pass.
	accepted := []string{
		"Just text, <b>, a <| and even <|tool_call without the close.<eos>",
		"<|channel>thought\nThinking.<channel|>Sure.<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|><eos>",
		"<|tool_call>call:get_weather{days:3,location:<|\"|>a<|b <<c\n\"d\"<|\"|>}<tool_call|>" +
			"<|tool_call>call:search{filters:{tags:[<|\"|>x<|\"|>,<|\"|>y<|\"|>]},limit:null,query:<|\"|>q<|\"|>}<tool_call|><eos>",
		"<|tool_call>call:mcp.other-tool{zeta:-1.5e-3,my key:true,o:{},a:[],unit:<|\"|>kelvin<|\"|>}<tool_call|>done<eos>",
		"<|tool_call>call:now{}<tool_call|><eos>",
	}
	// Each ends at the first token the grammar must refuse.
	rejected := []string{
		"<|tool_call>call:{",                                   // no name
		"<|tool_call>call:get_weather(",                        // name with a parenthesis (#20022)
		"<|tool_call>call:get_weather{location:\"",             // JSON quotes
		"<|tool_call>call:grep{glob:*",                         // unquoted string
		"<|tool_call>call:get_weather{location:'",              // single quotes
		"<|tool_call>call:f{\"",                                // quoted key
		"<|tool_call>call:f{a: ",                               // space after a key
		"<|tool_call>call:f{a:1,}",                             // trailing comma
		"<|tool_call>call:f{a:y",                               // not a value
		"<|tool_call>call:f{a:1} ",                             // text before the close
		"<|tool_call>call:f{a:<|\"|>b}<tool_call|><eos>",       // unclosed string
		"<|tool_call>call:f{a:1}<tool_call|><|tool_call><eos>", // call cut short
	}
	for _, s := range accepted {
		matcher, vocab := gemma4ToolGrammarMatcher(t)
		for i, id := range gemma4Tokenize(t, vocab, s) {
			if err := matcher.Accept(id); err != nil {
				t.Fatalf("%q: token %d (%q) rejected: %v", s, i, vocab[id], err)
			}
		}
		if !matcher.Terminated() {
			t.Fatalf("%q: not terminated", s)
		}
	}
	for _, s := range rejected {
		matcher, vocab := gemma4ToolGrammarMatcher(t)
		ids := gemma4Tokenize(t, vocab, s)
		for i, id := range ids {
			err := matcher.Accept(id)
			if err != nil && i == len(ids)-1 {
				break
			}
			if err != nil || i == len(ids)-1 {
				t.Fatalf("%q: token %d (%q) accept error %v; want only the last token rejected", s, i, vocab[id], err)
			}
		}
	}
}
