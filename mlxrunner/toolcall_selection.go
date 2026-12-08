package mlxrunner

import (
	"context"
	"errors"
	"log/slog"
	"strings"
	"time"

	"github.com/ollama/ollama/mlx"

	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/types/model"
)

type toolCallSyntax struct {
	open, arguments, delimiter, end string
	thinkingOpen                    string
	thinkingClose                   []string
	initialThinking                 []string
	xml                             bool
	calls                           map[string]model.ToolCallFrame
	nameLimit                       int
}

type toolCallPhase uint8

const (
	toolText toolCallPhase = iota
	toolInitialThinking
	toolThinking
	toolName
	toolLongName
	toolArguments
	toolXMLValue
)

type toolCallCursor struct {
	syntax  *toolCallSyntax
	phase   toolCallPhase
	pending string
}

type toolCallBoundary struct {
	frame  model.ToolCallFrame
	prefix string // bytes before the arguments in the token crossing the boundary
	replay bool
	close  bool
}

func newToolCallCursor(frames *model.ToolCallFrames, initialThinking []string) toolCallCursor {
	first := frames.Calls[0]
	syntax := &toolCallSyntax{
		open: frames.Open, arguments: frames.Arguments, delimiter: frames.Arguments, end: first.End,
		thinkingOpen: frames.ThinkingOpen, initialThinking: initialThinking,
		calls: make(map[string]model.ToolCallFrame, len(frames.Calls)),
		xml:   first.Style == "qwen_xml",
	}
	if frames.ThinkingClose != "" {
		syntax.thinkingClose = []string{frames.ThinkingClose}
	}
	if syntax.delimiter == "" {
		syntax.delimiter = toolObjectOpen
	}
	for _, call := range frames.Calls {
		if len(call.Schema) == 0 {
			continue
		}
		name, ok := strings.CutPrefix(call.Begin, syntax.open)
		if !ok {
			continue
		}
		name, ok = strings.CutSuffix(name, syntax.arguments)
		if ok && name != "" {
			syntax.calls[name] = call
			syntax.nameLimit = max(syntax.nameLimit, len(name))
		}
	}
	cursor := toolCallCursor{syntax: syntax}
	if len(initialThinking) > 0 {
		cursor.phase = toolInitialThinking
	}
	return cursor
}

// feed advances through one token without retaining the response text. Draft
// verification can copy the cursor and inspect a proposed boundary without
// mutating the live matchers or compiling a schema for a guessed tool.
func (c *toolCallCursor) feed(token string, boundary func(toolCallBoundary)) {
	pending := len(c.pending)
	input := c.pending + token
	c.pending = ""
	s := c.syntax
	for rest := input; rest != ""; {
		switch c.phase {
		case toolText:
			open, marker := firstToolMarker(rest, s.open, s.thinkingOpen)
			if open < 0 {
				c.pending = toolMarkerTail(rest, s.open, s.thinkingOpen)
				return
			}
			c.phase = toolName
			if marker == s.thinkingOpen {
				c.phase = toolThinking
			}
			rest = rest[open+len(marker):]
		case toolInitialThinking, toolThinking:
			markers := s.thinkingClose
			if c.phase == toolInitialThinking {
				markers = s.initialThinking
			}
			close, marker := firstToolMarker(rest, markers...)
			if close < 0 {
				c.pending = toolMarkerTail(rest, markers...)
				return
			}
			c.phase = toolText
			rest = rest[close+len(marker):]
		case toolName, toolLongName:
			end := strings.Index(rest, s.delimiter)
			if end < 0 {
				// The longest useful name is one that appears in the catalog.
				if c.phase == toolName && len(rest) <= s.nameLimit+len(s.delimiter)-1 {
					c.pending = strings.Clone(rest)
				} else {
					c.phase = toolLongName
					c.pending = toolMarkerTail(rest, s.delimiter)
				}
				return
			}
			if c.phase == toolName {
				name := rest[:end]
				if !s.xml {
					name = strings.TrimSpace(name)
				}
				if frame, ok := s.calls[name]; ok {
					body := rest[end+len(s.arguments):]
					prefix := len(input) - len(body) - pending
					boundary(toolCallBoundary{frame: frame, prefix: token[:prefix], replay: len(body) != 0})
				}
			}
			c.phase = toolArguments
			rest = rest[end+len(s.delimiter):]
		case toolArguments:
			open := ""
			if s.xml {
				open = toolParameterOpen
			}
			next, marker := firstToolMarker(rest, s.end, open)
			if next < 0 {
				c.pending = toolMarkerTail(rest, s.end, open)
				return
			}
			rest = rest[next+len(marker):]
			if marker == s.end {
				boundary(toolCallBoundary{close: true})
				c.phase = toolText
			} else {
				c.phase = toolXMLValue
			}
		case toolXMLValue:
			close := strings.Index(rest, toolParameterClose)
			if close < 0 {
				c.pending = toolMarkerTail(rest, toolParameterClose)
				return
			}
			c.phase = toolArguments
			rest = rest[close+len(toolParameterClose):]
		}
	}
}

func firstToolMarker(text string, markers ...string) (int, string) {
	first, selected := -1, ""
	for _, marker := range markers {
		if marker == "" {
			continue
		}
		if i := strings.Index(text, marker); i >= 0 && (first < 0 || i < first) {
			first, selected = i, marker
		}
	}
	return first, selected
}

func toolMarkerTail(text string, markers ...string) string {
	n := 0
	for _, marker := range markers {
		for i := min(len(text), len(marker)-1); i > n; i-- {
			if strings.HasSuffix(text, marker[:i]) {
				n = i
				break
			}
		}
	}
	return strings.Clone(text[len(text)-n:])
}

type selectedToolGrammar struct {
	cursor     toolCallCursor
	matcher    *xgrammar.Matcher
	mask       []int32
	setup      *grammarCompilation
	prepared   bool // setup belongs to a sampled token that has yet to be accepted
	token      int32
	mergedOpen bool // one token can contain an entire tool opener
}

func (s *selectedToolGrammar) close() {
	s.setup.close()
	s.setup = nil
	s.closeMatcher()
}

func (s *selectedToolGrammar) closeMatcher() {
	if s.matcher != nil {
		s.matcher.Close()
		s.matcher = nil
	}
}

func (s *selectedToolGrammar) intersect(row []int32, constrained bool) (bool, bool) {
	if len(s.mask) != len(row) {
		s.mask = make([]int32, len(row))
	}
	active, err := s.matcher.Fill(s.mask)
	if err != nil || !active {
		return constrained, err == nil
	}
	overlap := false
	for i, allowed := range s.mask {
		if constrained {
			s.mask[i] = row[i] & allowed
		}
		overlap = overlap || s.mask[i] != 0
	}
	if overlap {
		copy(row, s.mask)
	}
	return constrained || overlap, overlap
}

// A sampled boundary may prepare its schema before the next forward. A
// boundary sampled during draft verification starts its job at commit instead.
func (s *selectedToolGrammar) ready(engine *grammarEngine, pending *mlx.Array) bool {
	if s.setup != nil {
		if !s.setup.ready() {
			return false
		}
		if !s.prepared {
			s.install()
		}
		return true
	}
	if pending == nil {
		return true
	}
	if !s.mergedOpen && s.cursor.pending == "" && s.cursor.phase != toolName {
		return true
	}
	id := pending.Int()
	if engine.tokenizer.IsEOS(id) {
		return true
	}
	cursor := s.cursor
	event := cursor.selection(engine.tokenizer.Decode([]int32{id}))
	if event.frame.Begin == "" {
		return true
	}
	s.setup = engine.startSelectedArguments(event, id)
	s.prepared, s.token = true, id
	return s.setup.ready()
}

func (s *selectedToolGrammar) install() {
	job := s.setup
	s.setup, s.prepared = nil, false
	g, err := job.resolve(context.Background())
	if err != nil {
		slog.Debug("tool argument constraints unavailable", "error", err)
		return
	}
	if g != nil {
		s.closeMatcher()
		s.matcher, g.m = g.m, nil
	}
}

func (c *toolCallCursor) selection(token string) toolCallBoundary {
	var result toolCallBoundary
	closed := false
	c.feed(token, func(event toolCallBoundary) {
		result = event
		closed = closed || event.close
	})
	result.close = closed
	return result
}

func (s *selectedToolGrammar) accept(engine *grammarEngine, id int32) {
	if s.matcher != nil && s.matcher.Accept(id) != nil {
		s.closeMatcher()
	}
	event := s.cursor.selection(engine.tokenizer.Decode([]int32{id}))
	if event.close {
		s.closeMatcher()
	}
	if event.frame.Begin == "" {
		return
	}
	if s.prepared && s.token == id {
		// Cancellation may drain a token while its preparation is pending.
		if s.setup.ready() {
			s.install()
		}
		return
	}
	s.setup.close()
	s.setup = engine.startSelectedArguments(event, id)
	s.prepared = false
}

func (s *selectedToolGrammar) draftLimit(tok *tokenizer.Tokenizer, ids []int32) int {
	cursor := s.cursor
	for i, id := range ids {
		if tok.IsEOS(id) {
			break
		}
		boundary := false
		cursor.feed(tok.Decode([]int32{id}), func(event toolCallBoundary) {
			boundary = boundary || !event.close || s.matcher != nil
		})
		if boundary {
			return i
		}
	}
	return len(ids)
}

func (e *grammarEngine) startSelectedArguments(event toolCallBoundary, id int32) *grammarCompilation {
	return e.compileAsync(func() (*grammar, error) {
		start := time.Now()
		prefix := ""
		if event.replay {
			prefix = event.prefix
		}
		matcher, err := e.compileSelectedArguments(event.frame, prefix)
		if err != nil {
			return nil, err
		}
		if event.replay && matcher.Accept(id) != nil {
			matcher.Close()
			return nil, errors.New("the tool name token already contains incompatible arguments")
		}
		slog.Debug("tool argument grammar", "compile", time.Since(start))
		return &grammar{m: matcher}, nil
	})
}

// compileSelectedArguments runs inside the engine's compilation slot.
func (e *grammarEngine) compileSelectedArguments(frame model.ToolCallFrame, prefix string) (*xgrammar.Matcher, error) {
	tag := selectedArgumentGrammar(frame, prefix)
	input, err := parseGrammarInput(tag, true)
	if err != nil {
		return nil, err
	}
	input = toolGrammarWithoutDescriptions(input)
	if e.compiler == nil {
		return nil, errors.New("grammar engine closed")
	}
	// This matcher is built inside the runner. Keeping native dispatch rules
	// avoids expanding every reserved string marker into GBNF states.
	return e.compiler.Compile(input)
}
