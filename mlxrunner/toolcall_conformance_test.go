package mlxrunner

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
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

func toolConformanceFixture(t testing.TB) (api.Tools, []api.ToolCall) {
	t.Helper()
	var tools api.Tools
	if err := json.Unmarshal([]byte("["+toolCallFixtureObjects+"]"), &tools); err != nil {
		t.Fatal(err)
	}
	arguments := []string{
		`{"city":"Paris","days":3,"enabled":true,"mode":"fast","offset":-1.25,"point":{"x":2},"rows":[{"ok":true}]}`,
		`{}`,
		`{"path":"notes.md"}`,
	}
	var calls []api.ToolCall
	for i, tool := range tools {
		var args api.ToolCallFunctionArguments
		if err := json.Unmarshal([]byte(arguments[i]), &args); err != nil {
			t.Fatal(err)
		}
		calls = append(calls, api.ToolCall{Function: api.ToolCallFunction{Name: tool.Function.Name, Arguments: args, Index: i}})
	}
	return tools, calls
}

type toolConformancePair struct {
	renderer, parser string
	tools            api.Tools
	frames           *model.ToolCallFrames
}

func newToolConformancePair(name string, tools api.Tools, frames *model.ToolCallFrames) toolConformancePair {
	return toolConformancePair{renderer: name, parser: frames.Parsers[0], tools: tools, frames: frames}
}

func (p toolConformancePair) newParser(think bool) parsers.Parser {
	parser := parsers.ParserForName(p.parser)
	parser.Init(p.tools, &api.Message{Role: "user"}, &api.ThinkValue{Value: think})
	if constrained, ok := parser.(interface{ SetConstrainedToolCalls(bool) }); ok {
		constrained.SetConstrainedToolCalls(true)
	}
	return parser
}

func (p toolConformancePair) render(calls []api.ToolCall) (string, error) {
	user := api.Message{Role: "user", Content: "Can you check the weather?"}
	think := &api.ThinkValue{Value: false}
	prompt, err := renderers.RenderWithRenderer(p.renderer, []api.Message{user}, p.tools, think)
	if err != nil {
		return "", err
	}
	response, err := renderers.RenderWithRenderer(p.renderer, []api.Message{user, {Role: "assistant", ToolCalls: calls}}, p.tools, think)
	if err != nil {
		return "", err
	}
	if len(calls) == 0 {
		return response, nil
	}
	// Some generation prompts end with an opening marker for a different
	// frame than the completed assistant turn. Anchor both renders at the
	// last user message before looking for the call.
	const question = "Can you check the weather?"
	if !strings.Contains(prompt, question) {
		return "", fmt.Errorf("generation prompt omitted the user message")
	}
	i := strings.LastIndex(response, question)
	if i < 0 {
		return "", fmt.Errorf("completed prompt omitted the user message")
	}
	i += len(question)
	// Compare from the tool opener through the closing marker. The renderer
	// can append its turn delimiter, which is bypassed by the grammar's EOS.
	start := -1
	for _, trigger := range p.frames.Triggers {
		if index := strings.Index(response[i:], trigger); index >= 0 && (start < 0 || index < start) {
			start = index
		}
	}
	if start < 0 {
		return "", fmt.Errorf("rendered continuation has no tool opener: %q", response[i:])
	}
	response = response[i+start:]
	end := -1
	for _, frame := range p.frames.Calls {
		if index := strings.LastIndex(response, frame.End); index >= 0 {
			end = max(end, index+len(frame.End))
		}
	}
	if end < 0 {
		return "", fmt.Errorf("rendered continuation has no tool closer: %q", response)
	}
	return response[:end], nil
}

func TestToolCallFrames(t *testing.T) {
	tools, calls := toolConformanceFixture(t)
	for _, name := range toolGrammarLayouts {
		frames := renderers.ToolCallFramesForRenderer(name, tools)
		if frames == nil || len(frames.Parsers) == 0 {
			t.Fatalf("no grammar for %s", name)
		}
		for _, name := range frames.Parsers {
			if parser := parsers.ParserForName(name); parser == nil || !parser.HasToolSupport() {
				t.Fatalf("no tool parser for %s", name)
			}
		}
		pair := newToolConformancePair(name, tools, frames)
		t.Run(name, func(t *testing.T) {
			t.Run("shape", func(t *testing.T) { checkToolFrameShape(t, pair) })
			text, err := pair.render(calls)
			t.Run("sample", func(t *testing.T) {
				if err != nil {
					t.Fatal(err)
				}
				parser := pair.newParser(false)
				_, _, got, err := parser.Add(text, true)
				if err != nil {
					t.Fatal(err)
				}
				if diff := cmp.Diff(callJSON(calls), callJSON(got)); diff != "" {
					t.Fatalf("sample %q changed during parsing (-want +got):\n%s", text, diff)
				}
			})
		})
	}
}

func checkToolFrameShape(t *testing.T, pair toolConformancePair) {
	t.Helper()
	frames := pair.frames
	if got := renderers.ToolCallFramesForRenderer(pair.renderer, pair.tools); !reflect.DeepEqual(frames, got) {
		t.Fatalf("frames changed: %v != %v", frames, got)
	}
	if len(frames.Calls) != len(pair.tools) {
		t.Fatalf("got %d frames for %d tools", len(frames.Calls), len(pair.tools))
	}
	seen := map[string]bool{}
	for i, frame := range frames.Calls {
		if seen[frame.Begin] || frame.End == "" || !strings.Contains(frame.Begin, pair.tools[i].Function.Name) ||
			!slices.ContainsFunc(frames.Triggers, func(trigger string) bool { return trigger != "" && strings.HasPrefix(frame.Begin, trigger) }) {
			t.Errorf("invalid or overlapping frame %+v (triggers: %q)", frame, frames.Triggers)
		}
		seen[frame.Begin] = true
		switch frame.Style {
		case "qwen_xml", "gemma":
		default:
			t.Errorf("unknown style %q", frame.Style)
		}
	}
	bad := slices.Clone(pair.tools)
	bad[0].Function.Name = "bad\nname"
	if got := renderers.ToolCallFramesForRenderer(pair.renderer, bad); got != nil {
		t.Errorf("unrepresentable name produced frames: %+v", got)
	}
}

func (p toolConformancePair) grammar(think bool, level string) json.RawMessage {
	parser := p.newParser(think)
	thinkingClose := parser.ThinkingClose()
	if parser, ok := parser.(interface{ ToolCallThinkingClose() []string }); ok {
		thinkingClose = parser.ToolCallThinkingClose()
	}
	return toolGrammar(p.frames, thinkingClose, level)
}

func TestToolCallThinkingBoundaries(t *testing.T) {
	tools, calls := toolConformanceFixture(t)
	for _, layout := range toolGrammarLayouts {
		t.Run(layout, func(t *testing.T) {
			pair := newToolConformancePair(layout, tools, renderers.ToolCallFramesForRenderer(layout, tools))
			call, err := pair.render(calls[:1])
			if err != nil {
				t.Fatal(err)
			}
			type sample struct {
				name  string
				think bool
				last  api.Message
				text  string
				want  int
			}
			user := api.Message{Role: "user"}
			cases := []sample{
				{"thinking on, direct call", true, user, call, 1},
				{"thinking off, direct call", false, user, call, 1},
				{"assistant prefill", true, api.Message{Role: "assistant", Content: "I will look it up."}, call, 1},
			}
			if pair.frames.ThinkingOpen != "" {
				open, close := pair.frames.ThinkingOpen, pair.frames.ThinkingClose
				thought := open + "thought\n" + pair.frames.Triggers[0] + close
				cases = append(cases,
					sample{"thought then call", true, user, thought + call, 1},
					sample{"discard thought when off", false, user, thought + call, 1},
					sample{"thought between calls", true, user, call + thought + call, 2},
					sample{"finish thought after tool result", true, api.Message{Role: "tool"}, "Checking." + close + call, 1},
				)
			} else if pair.parser == "qwen3.5" {
				cases = append(cases,
					sample{"explicit thought close", true, user, "Checking.</think>" + call, 1},
					sample{"implicit thought close", true, user, "Checking." + call, 1},
					sample{"tool result and implicit close", true, api.Message{Role: "tool"}, "Checking." + call, 1},
				)
			}
			vocab := newToolVocabulary(pair, call)
			compiler := toolTestCompiler(t, vocab)
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					parser := parsers.ParserForName(pair.parser)
					parser.Init(tools, &tc.last, &api.ThinkValue{Value: tc.think})
					if parser, ok := parser.(interface{ SetConstrainedToolCalls(bool) }); ok {
						parser.SetConstrainedToolCalls(true)
					}
					closing := parser.ThinkingClose()
					if parser, ok := parser.(interface{ ToolCallThinkingClose() []string }); ok {
						closing = parser.ToolCallThinkingClose()
					}
					matcher := compileToolTestMatcher(t, compiler, toolGrammar(pair.frames, closing, "parameter"))
					if err := vocab.accept(matcher, tc.text, true); err != nil {
						t.Fatalf("matcher rejected valid continuation %q: %v", tc.text, err)
					}
					_, thought, got, err := parser.Add(tc.text, true)
					if err != nil || len(got) != tc.want || !tc.think && thought != "" {
						t.Fatalf("parsed %d calls, thought %q, error %v", len(got), thought, err)
					}
					for _, parsed := range got {
						if diff := cmp.Diff(callJSON(calls[:1]), callJSON([]api.ToolCall{parsed})); diff != "" {
							t.Fatalf("parsed call differs from rendered call (-want +got):\n%s", diff)
						}
					}
				})
			}
		})
	}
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

func compileToolTestMatcher(t testing.TB, compiler *xgrammar.Compiler, grammar json.RawMessage) *xgrammar.Matcher {
	t.Helper()
	m, err := compiler.Compile(string(grammar))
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
	for _, group := range [][]string{parser.PreservedTokens(), parser.ThinkingClose(), p.frames.Triggers, {p.frames.ThinkingOpen, p.frames.ThinkingClose}} {
		for _, piece := range group {
			add(piece)
		}
	}
	for _, frame := range p.frames.Calls {
		add(frame.Begin)
		add(frame.End)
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

func walkToolCall(pair toolConformancePair, vocab toolVocabulary, m *xgrammar.Matcher, mode string, seed uint64) error {
	rng := rand.New(rand.NewPCG(seed, 0))
	mask := make([]int32, (len(vocab.pieces)+31)/32)
	var text strings.Builder
	frame := pair.frames.Calls[rng.IntN(len(pair.frames.Calls))]
	if mode == "thinking" {
		if pair.frames.ThinkingOpen != "" {
			text.WriteString(pair.frames.ThinkingOpen + "thought\nChecking." + pair.frames.ThinkingClose)
		} else if close := pair.newParser(true).ThinkingClose(); len(close) > 0 {
			text.WriteString("Checking.")
			text.WriteString(close[0])
		}
	}
	text.WriteString(frame.Begin)
	if err := vocab.accept(m, text.String(), false); err != nil {
		return err
	}
	for range 4096 {
		masked, err := m.Fill(mask)
		if err != nil {
			return err
		}
		if !masked || toolTokenAllowed(mask, vocab.eos) {
			if err := m.Accept(vocab.eos); err != nil {
				return fmt.Errorf("EOS after %q: %w", text.String(), err)
			}
			return checkToolWalkOutput(pair, text.String(), mode, rng)
		}
		var allowed []int32
		for i, piece := range vocab.pieces {
			if !toolTokenAllowed(mask, int32(i)) {
				continue
			}
			allowed = append(allowed, int32(i))
			if len(piece) > 1 {
				allowed = append(allowed, int32(i), int32(i))
			}
		}
		if len(allowed) == 0 {
			return fmt.Errorf("empty mask after %q", text.String())
		}
		token := allowed[rng.IntN(len(allowed))]
		if err := m.Accept(token); err != nil {
			return fmt.Errorf("mask admitted %q after %q: %w", vocab.pieces[token], text.String(), err)
		}
		text.WriteString(vocab.pieces[token])
	}
	return fmt.Errorf("walk did not terminate: %q", text.String())
}

func checkToolWalkOutput(pair toolConformancePair, text, mode string, rng *rand.Rand) error {
	think := mode == "thinking"
	parser := pair.newParser(think)
	content, reasoning, calls, err := parser.Add(text, true)
	if err != nil {
		return fmt.Errorf("parse %q: %w", text, err)
	}
	if len(calls) != 1 {
		return fmt.Errorf("parsed %d calls for one grammar entry in %s mode: %q", len(calls), mode, text)
	}
	for _, trigger := range pair.frames.Triggers {
		if strings.Contains(content, trigger) || strings.Contains(reasoning, trigger) {
			return fmt.Errorf("tool trigger leaked outside call: %q", text)
		}
	}
	for _, call := range calls {
		index := slices.IndexFunc(pair.tools, func(tool api.Tool) bool { return tool.Function.Name == call.Function.Name })
		if index < 0 {
			return fmt.Errorf("undeclared tool %q: %q", call.Function.Name, text)
		}
		if pair.frames.Calls[index].Style != "" {
			params := pair.tools[index].Function.Parameters
			if err := checkWalkObject(call.Function.Arguments.ToMap(), params.Properties, params.Required); err != nil {
				return fmt.Errorf("%w: %q", err, text)
			}
		}
	}
	for _, maxChunk := range []int{1, 7} {
		parser := pair.newParser(think)
		var chunked []api.ToolCall
		var body, thought strings.Builder
		for start := 0; start < len(text); {
			end := min(start+1+rng.IntN(maxChunk), len(text))
			c, th, parsed, err := parser.Add(text[start:end], end == len(text))
			if err != nil {
				return fmt.Errorf("chunked parse %q: %w", text, err)
			}
			body.WriteString(c)
			thought.WriteString(th)
			chunked = append(chunked, parsed...)
			start = end
		}
		trim := func(s string) string {
			return strings.Map(func(r rune) rune {
				if unicode.IsSpace(r) {
					return -1
				}
				return r
			}, s)
		}
		if !slices.Equal(callJSON(calls), callJSON(chunked)) || trim(content) != trim(body.String()) || trim(reasoning) != trim(thought.String()) {
			return fmt.Errorf("parse depends on chunking: %q (%v != %v)", text, callJSON(calls), callJSON(chunked))
		}
	}
	return nil
}

func checkWalkObject(args map[string]any, props *api.ToolPropertiesMap, required []string) error {
	for _, key := range required {
		if _, ok := args[key]; !ok {
			return fmt.Errorf("missing argument %q", key)
		}
	}
	for key, value := range args {
		prop, ok := props.Get(key)
		if !ok {
			return fmt.Errorf("unexpected argument %q", key)
		}
		if err := checkWalkValue(prop, value); err != nil {
			return fmt.Errorf("argument %q: %w", key, err)
		}
	}
	return nil
}

func checkWalkValue(prop api.ToolProperty, value any) error {
	if len(prop.Enum) > 0 && !slices.ContainsFunc(prop.Enum, func(option any) bool { return reflect.DeepEqual(value, option) }) {
		return fmt.Errorf("%#v is outside enum %v", value, prop.Enum)
	}
	switch prop.Type.String() {
	case "string":
		if _, ok := value.(string); ok {
			return nil
		}
	case "boolean":
		if _, ok := value.(bool); ok {
			return nil
		}
	case "integer", "number":
		switch v := value.(type) {
		case int, int64:
			return nil
		case json.Number:
			if prop.Type.String() == "number" || !strings.ContainsAny(string(v), ".eE") {
				return nil
			}
		case float64:
			if prop.Type.String() == "number" || v == float64(int64(v)) {
				return nil
			}
		}
	case "object":
		if obj, ok := value.(map[string]any); ok {
			return checkWalkObject(obj, prop.Properties, prop.Required)
		}
	case "array":
		if arr, ok := value.([]any); ok {
			data, err := json.Marshal(prop.Items)
			if err != nil {
				return err
			}
			var item api.ToolProperty
			if err := json.Unmarshal(data, &item); err != nil {
				return err
			}
			for i, element := range arr {
				if err := checkWalkValue(item, element); err != nil {
					return fmt.Errorf("element %d: %w", i, err)
				}
			}
			return nil
		}
	}
	return fmt.Errorf("value %s has type %T, want %s", strconv.Quote(fmt.Sprint(value)), value, prop.Type)
}

func FuzzToolCallWalk(f *testing.F) {
	tools, calls := toolConformanceFixture(f)
	// Each worker loads one compiler per renderer and reuses its grammar cache.
	type testCase struct {
		pair     toolConformancePair
		vocab    toolVocabulary
		compiler *xgrammar.Compiler
	}
	cases := map[string]*testCase{}
	for _, name := range toolGrammarLayouts {
		frames := renderers.ToolCallFramesForRenderer(name, tools)
		if frames == nil {
			continue
		}
		pair := newToolConformancePair(name, tools, frames)
		text, err := pair.render(calls)
		if err != nil {
			f.Fatal(err)
		}
		vocab := newToolVocabulary(pair, text)
		cases[name] = &testCase{pair: pair, vocab: vocab, compiler: toolTestCompiler(f, vocab)}
		f.Add(name, "auto", uint64(0))
		f.Add(name, "thinking", uint64(1))
	}
	f.Fuzz(func(t *testing.T, name, mode string, seed uint64) {
		tc := cases[name]
		if tc == nil {
			return
		}
		switch mode {
		case "auto", "thinking":
		default:
			return
		}
		m := compileToolTestMatcher(t, tc.compiler, tc.pair.grammar(mode == "thinking", "parameter"))
		if err := walkToolCall(tc.pair, tc.vocab, m, mode, seed); err != nil {
			t.Fatalf("%s/%s seed=%d: %v", name, mode, seed, err)
		}
	})
}
