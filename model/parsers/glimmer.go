package parsers

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

const (
	glimmerStartTag      = "<|start|>"
	glimmerMessageTag    = "<|message|>"
	glimmerEndMessageTag = "<|eom|>"
	glimmerEndTurnTag    = "<|eot|>"

	glimmerAssistantHeaderPrefix = glimmerStartTag + "assistant"

	glimmerATEMCallsOpen   = "<atem:function_calls>"
	glimmerATEMCallsClose  = "</atem:function_calls>"
	glimmerATEMInvokeOpen  = `<atem:invoke name="`
	glimmerATEMInvokeClose = "</atem:invoke>"
	glimmerATEMParamOpen   = `<atem:parameter name="`
	glimmerATEMParamClose  = "</atem:parameter>"
)

type glimmerParserState int

const (
	glimmerParserHeader glimmerParserState = iota
	glimmerParserContent
	glimmerParserThinking
	glimmerParserTool
)

type GlimmerParser struct {
	renderer     string
	state        glimmerParserState
	buffer       strings.Builder
	recipient    string
	tools        map[string]api.Tool
	callIndex    int
	emitThinking bool

	// contentStreamed records whether any of the current message's body has
	// already been emitted as content. The fumbled-recipient tool-call
	// fallback only applies while nothing has streamed, so a message either
	// becomes a tool call or streams as content — never half of each.
	contentStreamed bool

	// A held body and a possible next message can both be in the buffer.
	block    glimmerBlockScan
	implicit glimmerHeaderScan
}

func (p *GlimmerParser) HasToolSupport() bool     { return true }
func (p *GlimmerParser) HasThinkingSupport() bool { return true }

// The model opens the message to the user, with or without naming the
// recipient, before any content; its self message may end implicitly, so
// the header alone marks the boundary.
func (p *GlimmerParser) ThinkingClose() []string {
	if p.emitThinking {
		return []string{
			glimmerStartTag + "assistant to=user" + glimmerMessageTag,
			glimmerStartTag + "assistant" + glimmerMessageTag,
		}
	}
	return nil
}

func (p *GlimmerParser) PreservedTokens() []string {
	return []string{glimmerStartTag, glimmerMessageTag, glimmerEndMessageTag, glimmerEndTurnTag}
}

// Scan offsets are relative to the current buffer, not the whole response.
func (p *GlimmerParser) resetBuffer(rest string) {
	p.buffer.Reset()
	if rest != "" {
		p.buffer.WriteString(rest)
	}
	p.block = glimmerBlockScan{}
	p.implicit = glimmerHeaderScan{}
}

func (p *GlimmerParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.state = glimmerParserHeader
	p.resetBuffer("")
	p.recipient = ""
	p.tools = glimmerToolsByName(tools)
	p.callIndex = 0
	p.emitThinking = thinkValue == nil || thinkValue.Bool()
	p.contentStreamed = false
	return tools
}

func (p *GlimmerParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buffer.WriteString(s)
	var contentSB, thinkingSB strings.Builder

	for {
		if p.state == glimmerParserHeader {
			progress, fallback := p.consumeHeader(done)
			contentSB.WriteString(fallback)
			if !progress {
				break
			}
			continue
		}

		progress, body, complete := p.consumeBody(done)
		switch p.state {
		case glimmerParserContent:
			if call, ok := p.contentToolCallFallback(body, complete); ok {
				calls = append(calls, call)
			} else if body != "" {
				contentSB.WriteString(body)
				p.contentStreamed = true
			}
		case glimmerParserThinking:
			if p.emitThinking {
				thinkingSB.WriteString(body)
			}
		case glimmerParserTool:
			if complete {
				call, parseErr := p.parseToolCall(body)
				if parseErr != nil {
					return contentSB.String(), thinkingSB.String(), calls, parseErr
				}
				calls = append(calls, call)
			}
		}
		if complete {
			p.state = glimmerParserHeader
			p.recipient = ""
			p.contentStreamed = false
		}
		if !progress {
			break
		}
	}

	return contentSB.String(), thinkingSB.String(), calls, nil
}

func (p *GlimmerParser) consumeHeader(done bool) (progress bool, fallback string) {
	acc := p.buffer.String()
	if strings.HasPrefix(acc, glimmerAssistantHeaderPrefix) {
		acc = acc[len(glimmerAssistantHeaderPrefix):]
		p.resetBuffer(acc)
	} else if strings.HasPrefix(glimmerAssistantHeaderPrefix, acc) && strings.HasPrefix(acc, "<") && !done {
		return false, ""
	}

	idx := strings.Index(acc, glimmerMessageTag)
	if idx < 0 {
		if !done {
			return false, ""
		}
		p.resetBuffer("")
		return acc != "", acc
	}

	header := strings.TrimSpace(acc[:idx])
	p.resetBuffer(acc[idx+len(glimmerMessageTag):])
	recipient, addressed := strings.CutPrefix(header, "to=")
	p.recipient = strings.TrimSpace(recipient)
	_, isTool := glimmerResolveToolName(p.tools, p.recipient)
	switch {
	case p.recipient == "self":
		p.state = glimmerParserThinking
	case isTool:
		p.state = glimmerParserTool
	default:
		p.state = glimmerParserContent
		keepRecipient := p.isCommentaryRecipient(p.recipient) || (addressed && glimmerToolRecipient(recipient))
		if !keepRecipient {
			p.recipient = ""
		}
	}
	return true, ""
}

// Glimmer 1.5 uses commentary for progress updates. With no renderer hint,
// allow those updates too, but keep explicit 1.0 tool recipients strict.
func (p *GlimmerParser) isCommentaryRecipient(recipient string) bool {
	return recipient == "commentary" && (p.renderer == "glimmer-1.5" || p.renderer == "")
}

func (p *GlimmerParser) consumeBody(done bool) (progress bool, body string, complete bool) {
	acc := p.buffer.String()
	controlStart := 0
	hold := p.state == glimmerParserTool
	if p.isCommentaryRecipient(p.recipient) && !p.contentStreamed && len(p.tools) > 0 {
		// Shield example parameters just like tool arguments, but only a
		// declared commentary tool can turn the message into a call.
		controlStart, hold = p.commentaryATEM(acc, done)
		if !hold {
			p.state = glimmerParserContent
		}
	} else if p.canRecoverToolCall() {
		hold = glimmerMayBeATEM(acc, done)
	}
	if hold && p.canRecoverToolCall() && p.recipient != "" {
		controlStart, _ = p.block.scan(acc, done)
	} else if hold {
		if close := strings.Index(acc[controlStart:], glimmerATEMCallsClose); close >= 0 {
			controlStart += close + len(glimmerATEMCallsClose)
		} else {
			controlStart = len(acc)
		}
	}

	// A pending call may contain a literal terminator. Only search the text
	// before it, not the growing argument on every chunk.
	implicitIdx, waitForImplicit := p.implicitHeaderStart(acc, controlStart, done, &p.implicit)
	limit := len(acc)
	if implicitIdx >= 0 {
		limit = implicitIdx
	}
	if idx, markerLen := glimmerBodyTerminator(acc[controlStart:limit]); idx >= 0 {
		idx += controlStart
		p.resetBuffer(acc[idx+markerLen:])
		return true, acc[:idx], true
	}
	if implicitIdx >= 0 {
		if waitForImplicit && (hold || implicitIdx == 0) {
			return false, "", false
		}
		p.resetBuffer(acc[implicitIdx:])
		return true, acc[:implicitIdx], !waitForImplicit
	}
	if done {
		p.resetBuffer("")
		return acc != "" || p.state == glimmerParserTool, acc, true
	}
	if hold {
		return false, "", false
	}

	keep := 0
	for _, marker := range []string{glimmerEndMessageTag, glimmerEndTurnTag} {
		keep = max(keep, overlap(acc, marker))
	}
	if len(acc) == keep {
		return false, "", false
	}
	body = acc[:len(acc)-keep]
	p.resetBuffer(acc[len(acc)-keep:])
	return body != "", body, false
}

// A chain of unlisted calls is speculative until it ends with a message
// terminator or a known header. Remember the prefix already validated.
type glimmerHeaderScan struct {
	start   int // offset of the candidate header in the buffer
	checked int // bytes validated relative to start
	block   glimmerBlockScan
}

func (p *GlimmerParser) implicitHeaderStart(s string, search int, done bool, scan *glimmerHeaderScan) (idx int, wait bool) {
	for {
		i := strings.Index(s[search:], glimmerStartTag)
		if i < 0 {
			break
		}
		i += search

		if i != scan.start {
			*scan = glimmerHeaderScan{start: i}
		}
		switch p.assistantHeaderStatus(s[i:], done, scan) {
		case glimmerHeaderValid:
			return i, false
		case glimmerHeaderPending:
			return i, true
		}

		search = i + len(glimmerStartTag)
	}

	if done {
		return -1, false
	}
	if keep := overlap(s[search:], glimmerAssistantHeaderPrefix); keep > 0 {
		return len(s) - keep, true
	}
	return -1, false
}

type glimmerHeaderStatus int

const (
	glimmerHeaderInvalid glimmerHeaderStatus = iota
	glimmerHeaderPending
	glimmerHeaderValid
)

func (p *GlimmerParser) assistantHeaderStatus(input string, done bool, scan *glimmerHeaderScan) glimmerHeaderStatus {
	const bare = glimmerAssistantHeaderPrefix + glimmerMessageTag
	const addressed = glimmerAssistantHeaderPrefix + " to="
	for {
		s := input[scan.checked:]
		if scan.checked > 0 {
			s = strings.TrimLeftFunc(s, unicode.IsSpace)
			scan.checked = len(input) - len(s)
			if strings.HasPrefix(s, glimmerEndMessageTag) || strings.HasPrefix(s, glimmerEndTurnTag) || done && s == "" {
				return glimmerHeaderValid
			}
			if !done && (!utf8.FullRuneInString(s) || strings.HasPrefix(glimmerEndMessageTag, s) || strings.HasPrefix(glimmerEndTurnTag, s)) {
				return glimmerHeaderPending
			}
		}
		if strings.HasPrefix(s, bare) {
			return glimmerHeaderValid
		}
		rest, ok := strings.CutPrefix(s, addressed)
		if !ok {
			if !done && (strings.HasPrefix(bare, s) || strings.HasPrefix(addressed, s)) {
				return glimmerHeaderPending
			}
			return glimmerHeaderInvalid
		}
		recipient, body, ok := strings.Cut(rest, glimmerMessageTag)
		if !ok {
			if done || strings.ContainsAny(rest, " \t\r\n") {
				return glimmerHeaderInvalid
			}
			if i := strings.IndexByte(rest, '<'); i >= 0 && !strings.HasPrefix(glimmerMessageTag, rest[i:]) {
				return glimmerHeaderInvalid
			}
			return glimmerHeaderPending
		}
		if p.validAssistantRecipient(recipient) {
			return glimmerHeaderValid
		}

		// Don't split a quoted example out of thinking. Require a complete
		// matching call followed by a terminator or another valid header.
		if len(p.tools) == 0 || !glimmerToolRecipient(recipient) || !glimmerMayBeATEM(body, done) {
			return glimmerHeaderInvalid
		}
		end, status := scan.block.scan(body, done)
		if status != glimmerHeaderValid {
			return status
		}
		name, _, err := p.parseATEM(body[:end])
		if err != nil || name != recipient {
			return glimmerHeaderInvalid
		}
		scan.checked = len(input) - len(body) + end
		scan.block = glimmerBlockScan{}
	}
}

func glimmerUnlistedBlock(s string, done bool) (int, glimmerHeaderStatus) {
	var block glimmerBlockScan
	return block.scan(s, done)
}

type glimmerBlockScan struct {
	pos              int // first unclassified byte, possibly the start of a split tag
	inParam          bool
	sawBoundary      bool
	afterCallsOpen   bool
	afterInvokeClose bool
}

// glimmerBlockTag returns the tag at the leading '<', "" for a split tag,
// or just "<" for a literal that cannot become a control tag.
func glimmerBlockTag(s string) string {
	for _, tag := range []string{
		glimmerATEMParamOpen, glimmerATEMParamClose, glimmerAssistantHeaderPrefix,
		glimmerEndMessageTag, glimmerEndTurnTag, glimmerATEMCallsOpen, glimmerATEMInvokeClose,
	} {
		if strings.HasPrefix(s, tag) {
			return tag
		}
		if strings.HasPrefix(tag, s) {
			return ""
		}
	}
	return "<"
}

// Shield literal control tokens in arguments, but don't let a truncated call
// borrow the closing tags of a later message. Each chunk extends the same s.
func (b *glimmerBlockScan) scan(s string, done bool) (int, glimmerHeaderStatus) {
	for b.pos < len(s) {
		rest := s[b.pos:]
		if b.afterInvokeClose || b.afterCallsOpen {
			rest = strings.TrimLeftFunc(rest, unicode.IsSpace)
			b.pos = len(s) - len(rest)
			if b.afterInvokeClose {
				if strings.HasPrefix(rest, glimmerATEMCallsClose) {
					return b.pos + len(glimmerATEMCallsClose), glimmerHeaderValid
				}
				break
			}
			// A wrapper after a boundary can be literal; require an invoke.
			if strings.HasPrefix(rest, glimmerATEMInvokeOpen) {
				return 0, glimmerHeaderInvalid
			}
			if !utf8.FullRuneInString(rest) || strings.HasPrefix(glimmerATEMInvokeOpen, rest) {
				break
			}
			b.afterCallsOpen = false
		}

		i := strings.IndexByte(rest, '<')
		if i < 0 {
			b.pos = len(s)
			break
		}
		b.pos += i
		tag := glimmerBlockTag(rest[i:])
		if tag == "" {
			break
		}
		switch tag {
		case glimmerATEMParamOpen:
			b.inParam = true
		case glimmerATEMParamClose:
			b.inParam, b.sawBoundary = false, false
		case glimmerAssistantHeaderPrefix, glimmerEndMessageTag, glimmerEndTurnTag:
			if !b.inParam {
				return 0, glimmerHeaderInvalid
			}
			b.sawBoundary = true
		case glimmerATEMCallsOpen:
			b.afterCallsOpen = b.sawBoundary
		case glimmerATEMInvokeClose:
			b.afterInvokeClose = !b.inParam
		}
		b.pos += len(tag)
	}
	if done {
		return 0, glimmerHeaderInvalid
	}
	return len(s), glimmerHeaderPending
}

func (p *GlimmerParser) validAssistantRecipient(recipient string) bool {
	return recipient == "self" || recipient == "user" || p.isCommentaryRecipient(recipient) ||
		p.tools[recipient].Function.Name != ""
}

func glimmerToolRecipient(name string) bool {
	return name != "" && name != "user" && name != "self" && name != "commentary" &&
		!strings.ContainsAny(name, "<>") && strings.IndexFunc(name, unicode.IsSpace) < 0
}

func glimmerBodyTerminator(s string) (int, int) {
	idx, markerLen := -1, 0
	for _, marker := range []string{glimmerEndMessageTag, glimmerEndTurnTag} {
		if i := strings.Index(s, marker); i >= 0 && (idx < 0 || i < idx) {
			idx = i
			markerLen = len(marker)
		}
	}
	return idx, markerLen
}

// Commentary is an explicit progress update, not a missing tool recipient.
// Never buffer it for recovery or turn a quoted ATEM example into a call.
func (p *GlimmerParser) canRecoverToolCall() bool {
	return p.state == glimmerParserContent && !p.contentStreamed && len(p.tools) > 0 && !p.isCommentaryRecipient(p.recipient)
}

// commentaryATEM returns where to resume looking for a wrapper close (hold)
// or a message boundary (prose). A quoted opener must not borrow the next
// message's closing tag, nor can a header inside a parameter end the example.
func (p *GlimmerParser) commentaryATEM(s string, done bool) (start int, hold bool) {
	if !glimmerMayBeATEM(s, done) {
		return 0, false
	}
	for {
		text, param, hasParam := strings.Cut(s[start:], glimmerATEMParamOpen)
		text, _, closed := strings.Cut(text, glimmerATEMCallsClose)
		if i, _ := glimmerBodyTerminator(text); i >= 0 {
			return start, false
		}
		if i, pending := p.implicitHeaderStart(text, 0, done, &glimmerHeaderScan{}); i >= 0 && !pending {
			return start, false
		}
		if closed || !hasParam {
			return start + len(text), true
		}
		_, rest, ok := strings.Cut(param, glimmerATEMParamClose)
		if !ok {
			// At EOF let the strict tool parser diagnose a truncated argument.
			if done && p.state == glimmerParserTool {
				return start, true
			}
			return len(s), true
		}
		start = len(s) - len(rest)
	}
}

func glimmerMayBeATEM(acc string, done bool) bool {
	// Prose may quote the wrapper. Check for an invoke before looking for
	// a closing tag that might belong to a later message.
	for _, prefix := range []string{glimmerATEMCallsOpen, glimmerATEMInvokeOpen} {
		// Match parseATEM's whitespace rules, even across a split UTF-8 rune.
		acc = strings.TrimLeftFunc(acc, unicode.IsSpace)
		rest, ok := strings.CutPrefix(acc, prefix)
		if !ok {
			return !done && (!utf8.FullRuneInString(acc) || strings.HasPrefix(prefix, acc))
		}
		acc = rest
	}
	return true
}

// With a missing or fumbled recipient only a declared tool can be recovered.
func (p *GlimmerParser) contentToolCallFallback(body string, complete bool) (api.ToolCall, bool) {
	if !complete || !p.canRecoverToolCall() {
		return api.ToolCall{}, false
	}
	body = strings.TrimSpace(body)
	if !strings.HasPrefix(body, glimmerATEMCallsOpen) {
		return api.ToolCall{}, false
	}
	name, args, err := p.parseATEM(body)
	if err != nil || name == "" {
		return api.ToolCall{}, false
	}
	if _, declared := p.tools[name]; !declared {
		end, _ := glimmerUnlistedBlock(body, true)
		if name != p.recipient || end != len(body) {
			return api.ToolCall{}, false
		}
	}
	return p.newToolCall(name, args), true
}

// glimmerCutInvokeName splits an ATEM invoke element's name attribute from
// the text after its `">` terminator, recovering the <|message|> boundary
// tokens the model occasionally fumbles into the name region — echoing the
// header form `to=read<|message|>`. Observed shapes: the tag inside a
// terminated name (`name="read<|message|>">`) and the tag in place of the
// terminator itself (`name="read<|message|><atem:parameter ...`). Function
// names are identifiers, so a boundary token before the terminator is never
// legitimate; parameter values are unaffected because they only appear
// after the terminator.
func glimmerCutInvokeName(s string) (name, rest string, ok bool) {
	var b strings.Builder
	rest = s
	fumbled := false
	for {
		termIdx := strings.Index(rest, `">`)
		tagIdx := strings.Index(rest, glimmerMessageTag)
		if tagIdx >= 0 && (termIdx < 0 || tagIdx < termIdx) {
			// Boundary token before the terminator: drop it and keep
			// scanning. If the parameter list begins immediately after,
			// the token replaced the terminator and the name is complete.
			fumbled = true
			b.WriteString(rest[:tagIdx])
			rest = rest[tagIdx+len(glimmerMessageTag):]
			if strings.HasPrefix(rest, glimmerATEMParamOpen) {
				break
			}
			continue
		}
		if termIdx < 0 {
			return "", "", false
		}
		b.WriteString(rest[:termIdx])
		rest = rest[termIdx+2:]
		break
	}
	if fumbled {
		slog.Warn("glimmer parser recovered stray message boundary token in ATEM invoke name", "name", b.String())
	}
	return b.String(), rest, true
}

func (p *GlimmerParser) parseToolCall(body string) (api.ToolCall, error) {
	name, args, err := p.parseATEM(body)
	if err != nil {
		return api.ToolCall{}, fmt.Errorf("parse Glimmer call to %s: %w", p.recipient, err)
	}
	if recipient, _ := glimmerResolveToolName(p.tools, p.recipient); name != recipient {
		return api.ToolCall{}, fmt.Errorf("Glimmer recipient %q does not match ATEM invoke %q", p.recipient, name)
	}
	return p.newToolCall(name, args), nil
}

// Glimmer 1.5 escapes only ATEM attributes, not recipients or values. Reverse
// just the renderer's five escapes in one pass.
var glimmerUnescapeAttribute = strings.NewReplacer("&amp;", "&", "&quot;", `"`, "&#39;", "'", "&lt;", "<", "&gt;", ">")

// With no renderer hint, prefer an exact declaration over an escaped spelling.
func (p *GlimmerParser) shouldUnescapeAttribute(name string, declared bool) bool {
	return strings.Contains(name, "&") && (p.renderer == "glimmer-1.5" || p.renderer == "" && !declared)
}

func (p *GlimmerParser) resolveInvokeName(name string) (string, bool) {
	resolved, ok := glimmerResolveToolName(p.tools, name)
	if p.shouldUnescapeAttribute(name, ok) {
		return glimmerResolveToolName(p.tools, glimmerUnescapeAttribute.Replace(name))
	}
	return resolved, ok
}

// glimmerResolveToolName resolves a recipient or ATEM invoke name to a declared
// tool name. Exact matches win. The chat template derives a namespace from
// the first dot-component of each declared tool name and advertises
// recipients "<ns>.*" to the model, so an undotted tool `read` is
// legitimately addressable as `read.read`; resolve `ns.fn` to the declared
// `fn` when ns is fn's own derived namespace.
func glimmerResolveToolName(tools map[string]api.Tool, name string) (string, bool) {
	if tools[name].Function.Name != "" {
		return name, true
	}
	if ns, fn, ok := strings.Cut(name, "."); ok {
		if tools[fn].Function.Name != "" {
			fnNS, _, _ := strings.Cut(fn, ".")
			if ns == fnNS {
				return fn, true
			}
		}
	}
	return name, false
}

func glimmerToolsByName(tools []api.Tool) map[string]api.Tool {
	if len(tools) == 0 {
		return nil
	}

	byName := make(map[string]api.Tool, len(tools))
	for _, tool := range tools {
		name := strings.TrimSpace(tool.Function.Name)
		if name == "" {
			continue
		}
		byName[name] = tool
	}
	return byName
}

func (p *GlimmerParser) parseATEM(body string) (string, api.ToolCallFunctionArguments, error) {
	body = strings.TrimSpace(body)
	if !strings.HasPrefix(body, glimmerATEMCallsOpen) || !strings.HasSuffix(body, glimmerATEMCallsClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("missing ATEM function_calls wrapper")
	}

	invoke := strings.TrimSpace(body[len(glimmerATEMCallsOpen) : len(body)-len(glimmerATEMCallsClose)])
	if !strings.HasPrefix(invoke, glimmerATEMInvokeOpen) || !strings.HasSuffix(invoke, glimmerATEMInvokeClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("missing ATEM invoke wrapper")
	}
	invoke = invoke[len(glimmerATEMInvokeOpen):]
	name, rest, ok := glimmerCutInvokeName(invoke)
	if !ok || len(rest) < len(glimmerATEMInvokeClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM invoke name")
	}
	name, declaredTool := p.resolveInvokeName(name)
	properties := p.tools[name].Function.Parameters.Properties
	params := rest[:len(rest)-len(glimmerATEMInvokeClose)]
	params = strings.TrimPrefix(params, "\n")
	params = strings.TrimSuffix(params, "\n")

	args := api.NewToolCallFunctionArguments()
	for params != "" {
		if !strings.HasPrefix(params, glimmerATEMParamOpen) {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter")
		}
		params = params[len(glimmerATEMParamOpen):]
		paramNameEnd := strings.Index(params, `">`)
		if paramNameEnd < 0 {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter name")
		}
		paramName := params[:paramNameEnd]
		params = params[paramNameEnd+2:]
		valueEnd := strings.Index(params, glimmerATEMParamClose)
		if valueEnd < 0 {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("unterminated ATEM parameter %q", paramName)
		}
		value := params[:valueEnd]
		params = params[valueEnd+len(glimmerATEMParamClose):]
		params = strings.TrimPrefix(params, "\n")

		property, declared := properties.Get(paramName)
		if p.shouldUnescapeAttribute(paramName, declared) {
			paramName = glimmerUnescapeAttribute.Replace(paramName)
			property, _ = properties.Get(paramName)
		}
		// With no tool schema, Glimmer keeps non-JSON values as literal text.
		if !declaredTool {
			dec := json.NewDecoder(bytes.NewReader([]byte(value)))
			dec.UseNumber()
			var arg any
			if err := dec.Decode(&arg); err != nil || !errors.Is(dec.Decode(new(any)), io.EOF) {
				arg = value
			}
			args.Set(paramName, arg)
			continue
		}
		var paramType api.PropertyType
		if len(property.AnyOf) > 0 {
			for _, option := range property.AnyOf {
				paramType = append(paramType, option.Type...)
			}
		} else {
			paramType = property.Type
		}
		args.Set(paramName, parseTypedToolValue(value, paramType))
	}

	return name, args, nil
}

func (p *GlimmerParser) newToolCall(name string, args api.ToolCallFunctionArguments) api.ToolCall {
	call := api.ToolCall{Function: api.ToolCallFunction{
		Name:      name,
		Arguments: args,
		Index:     p.callIndex,
	}}
	p.callIndex++
	return call
}
