package mlxrunner

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/gbnf"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
)

const toolCallFixtureObjects = `
	{"type":"function","function":{"name":"get","parameters":{"type":"object","additionalProperties":false,
		"properties":{
			"city":{"type":"string"},
			"days":{"type":"integer"},
			"enabled":{"type":"boolean"},
			"mode":{"type":"string","enum":["fast","slow"]},
			"offset":{"type":"number"},
			"point":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false},
			"rows":{"type":"array","items":{"type":"object","properties":{"ok":{"type":"boolean"},"weights":{"type":"array","items":{"type":"number"}}},"required":["ok"],"additionalProperties":false}}
		},"required":["city","days","mode"]
	}}},
	{"type":"function","function":{"name":"get_next","parameters":{"type":"object","properties":{},"additionalProperties":false}}},
	{"type":"function","function":{"name":"mcp__files__read-file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}
`

type toolConformancePair struct {
	renderer, parser string
	tools            api.Tools
	frames           *gbnf.ToolCallFrames
}

func newToolConformancePair(t *testing.T, name, parser string, tools api.Tools) toolConformancePair {
	t.Helper()
	frames := renderers.ToolCallFramesForRenderer(name, parser)
	if frames == nil {
		t.Fatalf("unregistered renderer/parser pair: %s / %s", name, parser)
	}
	return toolConformancePair{renderer: name, parser: parser, tools: tools, frames: frames}
}

func (p toolConformancePair) grammar(t *testing.T, thinking bool) string {
	t.Helper()
	source, err := gbnf.ToolCallFormatGBNF(p.frames, thinking)
	if err != nil || source == "" {
		t.Fatalf("grammar: %v", err)
	}
	return toolGrammarTag(source)
}

func (p toolConformancePair) newParser(think bool) parsers.Parser {
	parser := parsers.ParserForName(p.parser)
	parser.Init(p.tools, &api.Message{Role: "user"}, &api.ThinkValue{Value: think})
	return parser
}

func (p toolConformancePair) render(t *testing.T, calls []api.ToolCall) string {
	t.Helper()
	user := api.Message{Role: "user", Content: "Can you check the weather?"}
	think := &api.ThinkValue{Value: false}
	prompt, err := renderers.RenderWithRenderer(p.renderer, []api.Message{user}, p.tools, think)
	if err != nil {
		t.Fatal(err)
	}
	response, err := renderers.RenderWithRenderer(p.renderer, []api.Message{user, {Role: "assistant", ToolCalls: calls}}, p.tools, think)
	if err != nil {
		t.Fatal(err)
	}
	if len(calls) == 0 {
		return response
	}
	// Some generation prompts end with an opening marker for a different
	// frame than the completed assistant turn. Anchor both renders at the
	// last user message before looking for the call.
	const question = "Can you check the weather?"
	if !strings.Contains(prompt, question) {
		t.Fatalf("generation prompt omitted the user message")
	}
	i := strings.LastIndex(response, question)
	if i < 0 {
		t.Fatalf("completed prompt omitted the user message")
	}
	i += len(question)
	// Compare from the tool opener through the closing marker. The renderer
	// can append its turn delimiter, which is bypassed by the grammar's EOS.
	start := strings.Index(response[i:], p.frames.Trigger)
	if start < 0 {
		t.Fatalf("rendered continuation has no tool opener: %q", response[i:])
	}
	response = response[i+start:]
	end := strings.LastIndex(response, p.frames.Close)
	if end < 0 {
		t.Fatalf("rendered continuation has no tool closer: %q", response)
	}
	return response[:end+len(p.frames.Close)]
}

func callJSON(calls []api.ToolCall) []string {
	var out []string
	for _, call := range calls {
		// Compare decoded values. Formatting or key order can differ by parser.
		args, _ := json.Marshal(call.Function.Arguments.ToMap())
		out = append(out, call.Function.Name+":"+string(args))
	}
	return out
}

func toolTestCompiler(t testing.TB, vocab toolVocabulary) *xgrammar.Compiler {
	t.Helper()
	return toolTestCompilerForVocab(t, vocab.pieces, []int32{vocab.eos})
}

func toolTestCompilerForVocab(t testing.TB, pieces []string, stops []int32) *xgrammar.Compiler {
	t.Helper()
	path, err := mlx.LoadedLibraryPath()
	if err == nil {
		var c *xgrammar.Compiler
		c, err = xgrammar.New(filepath.Dir(path), pieces, len(pieces), stops, 1, 32<<20)
		if err == nil {
			t.Cleanup(c.Close)
			return c
		}
		if !errors.Is(err, fs.ErrNotExist) {
			t.Fatal(err)
		}
	}
	if runtime.GOOS == "darwin" && os.Getenv("GITHUB_ACTIONS") == "true" {
		t.Fatalf("macOS CI requires the native xgrammar payload: %v", err)
	}
	t.Skipf("native xgrammar payload: %v", err)
	return nil
}

func compileToolTestMatcher(t testing.TB, compiler *xgrammar.Compiler, grammar string) *xgrammar.Matcher {
	t.Helper()
	m, err := compiler.Compile(grammar)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Close)
	return m
}

type toolVocabulary struct {
	pieces []string
	ids    map[string]int32
	eos    int32
}

func newToolVocabulary(p toolConformancePair, sample string) toolVocabulary {
	v := toolVocabulary{ids: map[string]int32{}}
	add := func(piece string) {
		if piece == "" {
			return
		}
		if _, ok := v.ids[piece]; !ok {
			v.ids[piece] = int32(len(v.pieces))
			v.pieces = append(v.pieces, piece)
		}
	}
	for i := range 128 {
		add(string(rune(i)))
	}
	for _, piece := range []string{"é", "日", "🙂", "null", "false", "true", "{}", "[]", "fast", "slow", "Paris", "notes.md"} {
		add(piece)
	}
	parser := p.newParser(true)
	for _, group := range [][]string{parser.PreservedTokens(), parser.ThinkingClose(), {p.frames.Trigger, p.frames.Open, p.frames.Close, p.frames.ThinkingOpen, p.frames.ThinkingClose}} {
		for _, piece := range group {
			add(piece)
		}
	}
	for _, tool := range p.tools {
		for name := range tool.Function.Parameters.Properties.All() {
			add(name)
		}
	}
	// Derive multipart marker tokens using the renderer's sample.
	for _, part := range strings.SplitAfter(sample, ">") {
		if start := strings.LastIndexByte(part, '<'); start >= 0 {
			add(part[start:])
		}
	}
	for _, piece := range slices.Clone(v.pieces) {
		for _, r := range piece {
			add(string(r))
		}
	}
	for _, r := range sample {
		add(string(r))
	}
	add("<tool-grammar-eos>")
	v.eos = v.ids["<tool-grammar-eos>"]
	return v
}

func (v toolVocabulary) tokenize(text string) []int32 {
	var ids []int32
	for len(text) > 0 {
		var piece string
		for _, candidate := range v.pieces {
			if len(candidate) > len(piece) && strings.HasPrefix(text, candidate) {
				piece = candidate
			}
		}
		if piece == "" {
			return nil
		}
		text = text[len(piece):]
		ids = append(ids, v.ids[piece])
	}
	return ids
}

func (v toolVocabulary) accept(m *xgrammar.Matcher, text string, stop bool) error {
	ids := v.tokenize(text)
	if text != "" && len(ids) == 0 {
		return fmt.Errorf("text %q needs a missing token", text)
	}
	if stop {
		ids = append(ids, v.eos)
	}
	var prefix strings.Builder
	mask := make([]int32, (len(v.pieces)+31)/32)
	for _, id := range ids {
		masked, err := m.Fill(mask)
		if err != nil {
			return err
		}
		if masked && !toolTokenAllowed(mask, id) {
			return &toolMaskRejection{v.pieces[id], prefix.String()}
		}
		if err := m.Accept(id); err != nil {
			return fmt.Errorf("accept rejected %q after %q: %w", v.pieces[id], prefix.String(), err)
		}
		prefix.WriteString(v.pieces[id])
	}
	if stop && !m.Terminated() {
		return errors.New("did not terminate at EOS")
	}
	return nil
}

type toolMaskRejection struct {
	token, prefix string
}

func (e *toolMaskRejection) Error() string {
	return fmt.Sprintf("mask rejected %q after %q", e.token, e.prefix)
}

func toolTokenAllowed(mask []int32, id int32) bool {
	return uint32(mask[id/32])&(1<<uint(id%32)) != 0
}
