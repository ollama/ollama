package parsers

import (
	"encoding/json"
	"errors"
	"log/slog"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolargs"
	"github.com/ollama/ollama/logutil"
)

type LFM2ParserState int

const (
	// LFM2LookingForThinking is the initial state when thinking is enabled.
	// LFM2 models emit an explicit <think> tag only when they reason; a direct
	// answer has no tag at all. This state waits to see which one the output
	// begins with before committing to thinking or content.
	LFM2LookingForThinking LFM2ParserState = iota
	LFM2CollectingThinking
	LFM2CollectingContent
	LFM2CollectingToolCalls
)

const (
	lfm2ThinkingOpenTag  = "<think>"
	lfm2ThinkingCloseTag = "</think>"
	lfm2ToolCallStartTag = "<|tool_call_start|>"
	lfm2ToolCallEndTag   = "<|tool_call_end|>"
	lfm2JSONOpen         = "<tool_call>"
	lfm2JSONClose        = "</tool_call>"
)

type LFM2Parser struct {
	state                    LFM2ParserState
	buffer                   strings.Builder
	callIndex                int
	hasThinkingSupport       bool
	needsThinkingLeadingTrim bool // trim leading whitespace after <think> tag
	needsContentLeadingTrim  bool // trim leading whitespace after </think> tag
	toolNames                map[string]struct{}
	hasTools                 bool
	toolClose                lfm2DelimiterScanner
	allowJSON                bool
	inlineThinking           bool
}

func (p *LFM2Parser) HasToolSupport() bool {
	return true
}

func (p *LFM2Parser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *LFM2Parser) ThinkingClose() []string {
	if p.state == LFM2LookingForThinking || p.state == LFM2CollectingThinking {
		return []string{lfm2ThinkingCloseTag}
	}
	return nil
}

func (p *LFM2Parser) PreservedTokens() []string {
	return []string{
		lfm2ThinkingOpenTag,
		lfm2ThinkingCloseTag,
		lfm2ToolCallStartTag,
		lfm2ToolCallEndTag,
	}
}

func (p *LFM2Parser) setInitialState(lastMessage *api.Message, thinkValue *api.ThinkValue) {
	prefill := lastMessage != nil && lastMessage.Role == "assistant"

	// Check both model capability AND request preference
	thinkingEnabled := p.HasThinkingSupport() && (thinkValue != nil && thinkValue.Bool())

	if !thinkingEnabled {
		p.state = LFM2CollectingContent
		return
	}

	if prefill && lastMessage.Content != "" {
		p.state = LFM2CollectingContent
		return
	}

	// Thinking is enabled, but the model decides per-turn whether to reason. Wait
	// for a leading <think> tag before treating output as thinking; otherwise it's
	// a direct answer.
	p.state = LFM2LookingForThinking
}

func (p *LFM2Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.toolNames = make(map[string]struct{}, len(tools))
	p.callIndex = 0
	p.toolClose = lfm2DelimiterScanner{}
	p.hasTools = len(tools) > 0
	for _, tool := range tools {
		if tool.Function.Name != "" {
			p.toolNames[tool.Function.Name] = struct{}{}
		}
	}
	p.setInitialState(lastMessage, thinkValue)
	p.allowJSON = len(p.toolNames) > 0 && (lastMessage == nil || lastMessage.Role != "assistant")
	p.inlineThinking = false
	return tools
}

type lfm2Event interface {
	isLFM2Event()
}

type lfm2EventThinkingContent struct {
	content string
}

type lfm2EventContent struct {
	content string
}

type lfm2EventToolCall struct {
	toolCall api.ToolCall
}

func (lfm2EventThinkingContent) isLFM2Event() {}
func (lfm2EventContent) isLFM2Event()         {}
func (lfm2EventToolCall) isLFM2Event()        {}

func (p *LFM2Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buffer.WriteString(s)

	// On the final chunk a partial "<think>" prefix can never complete, so commit
	// the buffered output as a direct answer rather than withholding it.
	if done && p.state == LFM2LookingForThinking {
		trimmed := strings.TrimLeftFunc(p.buffer.String(), unicode.IsSpace)
		if !strings.HasPrefix(trimmed, lfm2ThinkingOpenTag) {
			p.buffer.Reset()
			p.buffer.WriteString(trimmed)
			p.state = LFM2CollectingContent
		}
	}

	events := p.parseEvents()

	var toolCalls []api.ToolCall
	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case lfm2EventToolCall:
			toolCalls = append(toolCalls, event.toolCall)
		case lfm2EventThinkingContent:
			thinkingSb.WriteString(event.content)
		case lfm2EventContent:
			contentSb.WriteString(event.content)
		}
	}

	// A standalone JSON call is only unambiguous at the end of the turn.
	// Flush partial tags and examples followed by prose as ordinary content.
	if done && p.allowJSON && p.state == LFM2CollectingContent && p.buffer.Len() > 0 {
		raw := p.buffer.String()
		p.buffer.Reset()
		if call, ok := p.decodeJSONCall(strings.TrimSpace(raw)); ok {
			toolCalls = append(toolCalls, call)
		} else {
			contentSb.WriteString(raw)
		}
	}

	// Fallback for models that emit bare tool calls without <|tool_call_*|> wrappers.
	if done && len(toolCalls) == 0 && p.hasTools {
		candidate := strings.TrimSpace(contentSb.String())
		if fallbackCalls, parseErr := p.parseToolCallsContent(candidate); parseErr == nil && p.toolCallsAllowed(fallbackCalls) {
			contentSb.Reset()
			toolCalls = append(toolCalls, fallbackCalls...)
		}
	}

	for i := range toolCalls {
		toolCalls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return contentSb.String(), thinkingSb.String(), toolCalls, nil
}

func (p *LFM2Parser) toolCallsAllowed(calls []api.ToolCall) bool {
	if len(calls) == 0 {
		return false
	}
	if len(p.toolNames) == 0 {
		return true
	}
	for _, call := range calls {
		if _, ok := p.toolNames[call.Function.Name]; !ok {
			return false
		}
	}
	return true
}

// With thinking disabled LFM2.5 may still return a leading <think> block.
// Stream it verbatim, keeping just enough to recognize a split closing tag.
func (p *LFM2Parser) inlineThought(s string) ([]lfm2Event, bool) {
	end := strings.Index(s, lfm2ThinkingCloseTag)
	p.inlineThinking = end < 0
	if p.inlineThinking {
		end = len(s) - overlap(s, lfm2ThinkingCloseTag)
	} else {
		end += len(lfm2ThinkingCloseTag)
	}
	p.buffer.Reset()
	p.buffer.WriteString(s[end:])
	return []lfm2Event{lfm2EventContent{s[:end]}}, !p.inlineThinking
}

// Require exactly one name and one arguments object, in either order.
func (p *LFM2Parser) decodeJSONCall(raw string) (api.ToolCall, bool) {
	body, open := strings.CutPrefix(raw, lfm2JSONOpen)
	body, close := strings.CutSuffix(body, lfm2JSONClose)
	if !open || !close {
		return api.ToolCall{}, false
	}

	dec := json.NewDecoder(strings.NewReader(body))
	if first, err := dec.Token(); err != nil || first != json.Delim('{') {
		return api.ToolCall{}, false
	}
	var name string
	var args *api.ToolCallFunctionArguments
	// Consume each field once so duplicate keys cannot override a call.
	fields := map[string]any{"name": &name, "arguments": &args}
	for dec.More() {
		token, err := dec.Token()
		key, _ := token.(string)
		dst, ok := fields[key]
		if err != nil || !ok || dec.Decode(dst) != nil {
			return api.ToolCall{}, false
		}
		delete(fields, key)
	}
	if _, ok := p.toolNames[name]; !ok || args == nil {
		return api.ToolCall{}, false
	}
	if end, err := dec.Token(); err != nil || end != json.Delim('}') || strings.TrimSpace(body[dec.InputOffset():]) != "" {
		return api.ToolCall{}, false
	}
	toolargs.KeepNumbers(args)
	return api.ToolCall{Function: api.ToolCallFunction{Name: name, Arguments: *args}}, true
}

func (p *LFM2Parser) parseEvents() []lfm2Event {
	var all []lfm2Event

	keepLooping := true
	for keepLooping {
		var events []lfm2Event
		events, keepLooping = p.eat()
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	return all
}

func (p *LFM2Parser) eat() ([]lfm2Event, bool) {
	var events []lfm2Event
	bufStr := p.buffer.String()
	if bufStr == "" {
		return events, false
	}

	switch p.state {
	case LFM2LookingForThinking:
		// Decide whether this turn is a reasoning turn (begins with <think>) or a
		// direct answer (no tag). Leading whitespace is ignored either way.
		trimmed := strings.TrimLeftFunc(bufStr, unicode.IsSpace)
		if strings.HasPrefix(trimmed, lfm2ThinkingOpenTag) {
			after := trimmed[len(lfm2ThinkingOpenTag):]
			p.buffer.Reset()
			p.buffer.WriteString(after)
			p.state = LFM2CollectingThinking
			p.needsThinkingLeadingTrim = true
			return events, true
		}
		if trimmed == "" || strings.HasPrefix(lfm2ThinkingOpenTag, trimmed) {
			// Only whitespace so far, or a partial "<think>" prefix; wait for more.
			return events, false
		}
		// Direct answer: no thinking block.
		p.buffer.Reset()
		p.buffer.WriteString(trimmed)
		p.state = LFM2CollectingContent
		return events, true

	case LFM2CollectingThinking:
		// Strip opening <think> tag if present
		if strings.HasPrefix(bufStr, lfm2ThinkingOpenTag) {
			bufStr = bufStr[len(lfm2ThinkingOpenTag):]
			p.needsThinkingLeadingTrim = true
			p.buffer.Reset()
			p.buffer.WriteString(bufStr)
		}

		// Trim leading whitespace after <think> tag (may span multiple chunks)
		if p.needsThinkingLeadingTrim {
			if trimmed := strings.TrimLeftFunc(bufStr, unicode.IsSpace); trimmed != bufStr {
				bufStr = trimmed
				p.buffer.Reset()
				p.buffer.WriteString(bufStr)
			}
			// Clear flag once we have non-whitespace content or buffer is empty
			if len(bufStr) > 0 {
				p.needsThinkingLeadingTrim = false
			}
		}

		if strings.Contains(bufStr, lfm2ThinkingCloseTag) { // thinking[</think>] -> content
			split := strings.SplitN(bufStr, lfm2ThinkingCloseTag, 2)
			thinking := split[0]
			thinking = strings.TrimRightFunc(thinking, unicode.IsSpace)

			remaining := split[1]
			remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = LFM2CollectingContent
			p.needsThinkingLeadingTrim = false
			// Set flag to trim any additional whitespace that may arrive in later chunks
			p.needsContentLeadingTrim = len(remaining) == 0

			if len(thinking) > 0 {
				events = append(events, lfm2EventThinkingContent{content: thinking})
			}
			return events, true
		} else if overlapLen := overlap(bufStr, lfm2ThinkingCloseTag); overlapLen > 0 { // partial </think>
			beforePartialTag := bufStr[:len(bufStr)-overlapLen]
			trailingLen := trailingWhitespaceLen(beforePartialTag)
			ambiguousStart := len(beforePartialTag) - trailingLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, lfm2EventThinkingContent{content: unambiguous})
			}
			return events, false
		} else { // otherwise its thinking content
			whitespaceLen := trailingWhitespaceLen(bufStr)
			ambiguousStart := len(bufStr) - whitespaceLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, lfm2EventThinkingContent{content: unambiguous})
			}
			return events, false
		}

	case LFM2CollectingContent:
		// Trim leading whitespace after </think> tag (may span multiple chunks)
		if p.needsContentLeadingTrim {
			if trimmed := strings.TrimLeftFunc(bufStr, unicode.IsSpace); trimmed != bufStr {
				bufStr = trimmed
				p.buffer.Reset()
				p.buffer.WriteString(bufStr)
			}
			// Clear flag once we have non-whitespace content
			if len(bufStr) > 0 {
				p.needsContentLeadingTrim = false
			}
		}

		// Buffer only a leading JSON call or a possible opening tag.
		if p.allowJSON {
			trimmed := strings.TrimLeftFunc(bufStr, unicode.IsSpace)
			if p.inlineThinking || strings.HasPrefix(trimmed, lfm2ThinkingOpenTag) {
				return p.inlineThought(bufStr)
			}
			if strings.HasPrefix(lfm2ThinkingOpenTag, trimmed) || strings.HasPrefix(lfm2JSONOpen, trimmed) || strings.HasPrefix(trimmed, lfm2JSONOpen) {
				return nil, false
			}
			p.allowJSON = false
		}

		if strings.Contains(bufStr, lfm2ToolCallStartTag) { // content[<|tool_call_start|>] -> tool calls
			split := strings.SplitN(bufStr, lfm2ToolCallStartTag, 2)
			contentBefore := strings.TrimRightFunc(split[0], unicode.IsSpace)
			remaining := split[1]

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = LFM2CollectingToolCalls
			p.toolClose = lfm2DelimiterScanner{}

			if len(contentBefore) > 0 {
				events = append(events, lfm2EventContent{content: contentBefore})
			}
			return events, true
		} else { // otherwise its content
			p.buffer.Reset()
			if len(bufStr) > 0 {
				events = append(events, lfm2EventContent{content: bufStr})
			}
			return events, false
		}

	case LFM2CollectingToolCalls:
		if idx := p.toolClose.find(bufStr); idx >= 0 {
			toolCallContent := bufStr[:idx]

			if toolCalls, err := p.parseToolCallsContent(toolCallContent); err == nil && len(toolCalls) > 0 {
				remaining := bufStr[idx+len(lfm2ToolCallEndTag):]

				// Check if there's another tool call
				if strings.HasPrefix(remaining, lfm2ToolCallStartTag) {
					remaining = remaining[len(lfm2ToolCallStartTag):]
					p.toolClose = lfm2DelimiterScanner{}
				} else {
					// No more tool calls, go back to content
					remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)
					p.state = LFM2CollectingContent
				}

				p.buffer.Reset()
				p.buffer.WriteString(remaining)

				for _, tc := range toolCalls {
					events = append(events, lfm2EventToolCall{toolCall: tc})
				}
				return events, true
			} else if err != nil {
				slog.Warn("lfm2 tool call parsing failed", "error", err)
				logutil.Trace("lfm2 tool call parsing failed", "content", toolCallContent)
			}
		}

		return events, false
	}

	return events, false
}

// lfm2DelimiterScanner finds a tool closing tag outside quoted arguments.
// It resumes at offset when more bytes arrive for the same tool call.
type lfm2DelimiterScanner struct {
	offset  int
	quote   byte
	escaped bool
}

func (s *lfm2DelimiterScanner) find(buf string) int {
	for s.offset < len(buf) {
		rest := buf[s.offset:]
		c := rest[0]
		if s.quote != 0 {
			switch {
			case s.escaped:
				s.escaped = false
			case c == '\\':
				s.escaped = true
			case c == s.quote:
				s.quote = 0
			}
		} else {
			switch c {
			case '\'', '"':
				s.quote = c
			case '<':
				if strings.HasPrefix(rest, lfm2ToolCallEndTag) {
					return s.offset
				}
				if strings.HasPrefix(lfm2ToolCallEndTag, rest) {
					return -1
				}
			}
		}
		s.offset++
	}
	return -1
}

// parseToolCallsContent parses one or more Python-style tool calls.
// Example: [func1(arg='v'), func2(x=1)]
func (p *LFM2Parser) parseToolCallsContent(content string) ([]api.ToolCall, error) {
	content = strings.TrimSpace(content)

	// Be tolerant of malformed outputs that include wrapper tags without proper pairing.
	content = strings.TrimSpace(strings.TrimPrefix(content, lfm2ToolCallStartTag))
	content = strings.TrimSpace(strings.TrimSuffix(content, lfm2ToolCallEndTag))

	// Parse Python-style format: [func(arg1='val1'),func2(arg2='val2')] or func(arg1='val1')
	return p.parsePythonStyleToolCalls(content)
}

// parsePythonStyleToolCalls parses one or more Python-style tool calls
// Examples: [bash(command='ls'),bash(command='pwd')] or bash(command='ls')
func (p *LFM2Parser) parsePythonStyleToolCalls(content string) ([]api.ToolCall, error) {
	content = strings.TrimSpace(content)

	// Strip outer brackets if present: [func(...)] -> func(...)
	if strings.HasPrefix(content, "[") && strings.HasSuffix(content, "]") {
		content = content[1 : len(content)-1]
	}

	var toolCalls []api.ToolCall

	// Parse multiple function calls separated by commas at the top level
	for len(content) > 0 {
		content = strings.TrimSpace(content)
		if content == "" {
			break
		}

		// Skip leading comma from previous iteration
		if strings.HasPrefix(content, ",") {
			content = strings.TrimSpace(content[1:])
			if content == "" {
				break
			}
		}

		// Find function name
		parenIdx := strings.Index(content, "(")
		if parenIdx == -1 {
			return nil, errors.New("invalid tool call: no opening parenthesis")
		}

		funcName := strings.TrimSpace(content[:parenIdx])
		if funcName == "" {
			return nil, errors.New("invalid tool call: empty function name")
		}

		// Find matching closing parenthesis
		closeIdx := findMatchingParen(content, parenIdx)
		if closeIdx == -1 {
			return nil, errors.New("invalid tool call: no matching closing parenthesis")
		}

		argsStr := content[parenIdx+1 : closeIdx]
		args := api.NewToolCallFunctionArguments()

		if argsStr != "" {
			if err := parsePythonArgs(argsStr, &args); err != nil {
				return nil, err
			}
		}

		toolCalls = append(toolCalls, api.ToolCall{
			Function: api.ToolCallFunction{
				Name:      funcName,
				Arguments: args,
			},
		})

		// Move past this function call
		content = content[closeIdx+1:]
	}

	if len(toolCalls) == 0 {
		return nil, errors.New("no tool calls found")
	}

	return toolCalls, nil
}

// findMatchingParen finds the index of the closing parenthesis matching the one at openIdx
// Returns -1 if not found. Handles nested parentheses and quoted strings.
func findMatchingParen(s string, openIdx int) int {
	depth := 1
	i := openIdx + 1
	for i < len(s) && depth > 0 {
		switch s[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return i
			}
		case '\'', '"':
			// Skip quoted string
			quote := s[i]
			i++
			for i < len(s) && s[i] != quote {
				if s[i] == '\\' && i+1 < len(s) {
					i++ // skip escaped char
				}
				i++
			}
		}
		i++
	}
	return -1
}

// parseToolCallContent parses a single tool call (for backward compatibility with tests)
func (p *LFM2Parser) parseToolCallContent(content string) (api.ToolCall, error) {
	calls, err := p.parseToolCallsContent(content)
	if err != nil {
		return api.ToolCall{}, err
	}
	if len(calls) == 0 {
		return api.ToolCall{}, errors.New("no tool call found")
	}
	return calls[0], nil
}

// parsePythonArgs parses Python-style keyword arguments: key='value', key2="value2"
func parsePythonArgs(argsStr string, args *api.ToolCallFunctionArguments) error {
	i := 0
	for i < len(argsStr) {
		// Skip separators and whitespace.
		for i < len(argsStr) && (argsStr[i] == ',' || unicode.IsSpace(rune(argsStr[i]))) {
			i++
		}
		if i >= len(argsStr) {
			break
		}

		keyStart := i
		for i < len(argsStr) && argsStr[i] != '=' && argsStr[i] != ',' {
			i++
		}
		if i >= len(argsStr) || argsStr[i] != '=' {
			return errors.New("invalid argument: expected '='")
		}

		key := strings.TrimSpace(argsStr[keyStart:i])
		if key == "" {
			return errors.New("invalid argument: empty key")
		}
		i++ // skip '='

		for i < len(argsStr) && unicode.IsSpace(rune(argsStr[i])) {
			i++
		}
		if i >= len(argsStr) {
			return errors.New("invalid argument: missing value")
		}

		value, next, err := parsePythonArgValue(argsStr, i)
		if err != nil {
			return err
		}
		args.Set(key, value)
		i = next

		// Optional trailing comma before next key/value.
		if i < len(argsStr) && argsStr[i] == ',' {
			i++
		}
	}

	return nil
}

// unescapePythonString decodes Python string escape sequences in s. The
// escapes \n, \t, \r, \a, \b, \f, \v, \\, \', \", \xHH, \ooo (octal), a
// backslash before a newline (line continuation), \uXXXX and \UXXXXXXXX are
// replaced by the characters they stand for. Any other escape sequence is
// kept as written, so text such as a regex \d or a path with escaped
// backslashes is left alone. Decoding only happens in the quoted values of
// Python-style tool calls, where the model writes Python string literals.
func unescapePythonString(s string) string {
	if !strings.ContainsRune(s, '\\') {
		return s
	}

	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		if s[i] != '\\' || i+1 >= len(s) {
			b.WriteByte(s[i])
			continue
		}

		switch s[i+1] {
		case 'n':
			b.WriteByte('\n')
			i++
		case 't':
			b.WriteByte('\t')
			i++
		case 'r':
			b.WriteByte('\r')
			i++
		case 'a':
			b.WriteByte('\a')
			i++
		case 'b':
			b.WriteByte('\b')
			i++
		case 'f':
			b.WriteByte('\f')
			i++
		case 'v':
			b.WriteByte('\v')
			i++
		case '\\':
			b.WriteByte('\\')
			i++
		case '\'':
			b.WriteByte('\'')
			i++
		case '"':
			b.WriteByte('"')
			i++
		case '\n':
			// A backslash before a newline is a line continuation in Python.
			i++
		case '\r':
			if i+2 < len(s) && s[i+2] == '\n' {
				i += 2
			} else {
				b.WriteByte('\\')
			}
		case 'x':
			if i+4 <= len(s) {
				if v, err := strconv.ParseUint(s[i+2:i+4], 16, 32); err == nil {
					b.WriteRune(rune(v))
					i += 3
					continue
				}
			}
			b.WriteByte('\\')
		case '0', '1', '2', '3', '4', '5', '6', '7':
			end := i + 1
			for end < len(s) && end < i+4 && s[end] >= '0' && s[end] <= '7' {
				end++
			}
			if v, err := strconv.ParseUint(s[i+1:end], 8, 32); err == nil && v <= 0xFF {
				b.WriteRune(rune(v))
				i = end - 1
				continue
			}
			b.WriteByte('\\')
		case 'u':
			if i+6 <= len(s) {
				if v, err := strconv.ParseUint(s[i+2:i+6], 16, 32); err == nil {
					r := rune(v)
					end := i + 6
					// Python writes code points above the BMP as a surrogate
					// pair, two \uXXXX escapes, so combine them here.
					if r >= 0xD800 && r <= 0xDBFF && end+6 <= len(s) && s[end] == '\\' && s[end+1] == 'u' {
						if lo, err := strconv.ParseUint(s[end+2:end+6], 16, 32); err == nil && lo >= 0xDC00 && lo <= 0xDFFF {
							r = 0x10000 + (r-0xD800)<<10 + (rune(lo) - 0xDC00)
							end += 6
						}
					}
					if utf8.ValidRune(r) {
						b.WriteRune(r)
						i = end - 1
						continue
					}
				}
			}
			b.WriteByte('\\')
		case 'U':
			if i+10 <= len(s) {
				if v, err := strconv.ParseUint(s[i+2:i+10], 16, 32); err == nil && utf8.ValidRune(rune(v)) {
					b.WriteRune(rune(v))
					i += 9
					continue
				}
			}
			b.WriteByte('\\')
		default:
			// Unknown escape: keep the backslash and let the next iteration
			// write the character after it.
			b.WriteByte('\\')
		}
	}
	return b.String()
}

func parsePythonArgValue(s string, i int) (any, int, error) {
	if i >= len(s) {
		return nil, i, errors.New("invalid argument: missing value")
	}

	// Quoted string literal.
	if s[i] == '\'' || s[i] == '"' {
		quote := s[i]
		i++
		start := i
		for i < len(s) {
			if s[i] == '\\' && i+1 < len(s) {
				i += 2
				continue
			}
			if s[i] == quote {
				value := unescapePythonString(s[start:i])
				i++
				return value, i, nil
			}
			i++
		}
		return nil, i, errors.New("invalid argument: unterminated string")
	}

	// Unquoted literal. Consume until top-level comma.
	start := i
	depthParen, depthSquare, depthCurly := 0, 0, 0
	inString := false
	var quote byte
	escaped := false

	for i < len(s) {
		ch := s[i]
		if inString {
			if escaped {
				escaped = false
			} else if ch == '\\' {
				escaped = true
			} else if ch == quote {
				inString = false
			}
			i++
			continue
		}

		switch ch {
		case '\'', '"':
			inString = true
			quote = ch
		case '(':
			depthParen++
		case ')':
			if depthParen > 0 {
				depthParen--
			}
		case '[':
			depthSquare++
		case ']':
			if depthSquare > 0 {
				depthSquare--
			}
		case '{':
			depthCurly++
		case '}':
			if depthCurly > 0 {
				depthCurly--
			}
		case ',':
			if depthParen == 0 && depthSquare == 0 && depthCurly == 0 {
				token := strings.TrimSpace(s[start:i])
				value, err := parsePythonLiteral(token)
				return value, i, err
			}
		}
		i++
	}

	token := strings.TrimSpace(s[start:i])
	value, err := parsePythonLiteral(token)
	return value, i, err
}

func parsePythonLiteral(token string) (any, error) {
	switch token {
	case "":
		return "", nil
	case "true", "True":
		return true, nil
	case "false", "False":
		return false, nil
	case "null", "None":
		return nil, nil
	}

	if v, err := strconv.ParseInt(token, 10, 64); err == nil {
		return v, nil
	}
	if v, ok := parseFiniteFloat(token); ok {
		return v, nil
	}

	if strings.HasPrefix(token, "[") || strings.HasPrefix(token, "{") {
		var parsed any
		if err := json.Unmarshal([]byte(token), &parsed); err == nil {
			return parsed, nil
		}

		if converted, err := pythonLiteralToJSON(token); err == nil {
			if err := json.Unmarshal([]byte(converted), &parsed); err == nil {
				return parsed, nil
			}
		}
	}

	return token, nil
}

// pythonLiteralToJSON converts a Python literal (lists, dicts and the strings
// inside them) into JSON so parsePythonLiteral can decode it. Each quoted
// string is read with parsePythonArgValue, which decodes Python escapes such
// as \' and \n, and re-encoded as a JSON string, because escapes like \' are
// not valid inside a JSON string. Identifiers outside strings are mapped to
// their JSON equivalents.
func pythonLiteralToJSON(s string) (string, error) {
	var out strings.Builder
	out.Grow(len(s) + len(s)/8)

	for i := 0; i < len(s); i++ {
		ch := s[i]

		if ch == '\'' || ch == '"' {
			value, next, err := parsePythonArgValue(s, i)
			if err != nil {
				return "", err
			}
			str, ok := value.(string)
			if !ok {
				return "", errors.New("expected string literal")
			}
			encoded, err := json.Marshal(str)
			if err != nil {
				return "", err
			}
			out.Write(encoded)
			i = next - 1
			continue
		}

		// Replace Python identifiers with JSON equivalents when outside strings.
		if isIdentStart(ch) {
			j := i + 1
			for j < len(s) && isIdentPart(s[j]) {
				j++
			}

			ident := s[i:j]
			switch ident {
			case "True":
				out.WriteString("true")
			case "False":
				out.WriteString("false")
			case "None":
				out.WriteString("null")
			default:
				out.WriteString(ident)
			}

			i = j - 1
			continue
		}

		out.WriteByte(ch)
	}

	return out.String(), nil
}

func isIdentStart(b byte) bool {
	return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b == '_'
}

func isIdentPart(b byte) bool {
	return isIdentStart(b) || (b >= '0' && b <= '9')
}
