package parsers

import (
	"encoding/json"
	"fmt"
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
	glimmerParserUnlistedTool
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

func (p *GlimmerParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.state = glimmerParserHeader
	p.buffer.Reset()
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
		case glimmerParserContent, glimmerParserUnlistedTool:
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
		p.buffer.Reset()
		p.buffer.WriteString(acc)
	} else if strings.HasPrefix(glimmerAssistantHeaderPrefix, acc) && strings.HasPrefix(acc, "<") && !done {
		return false, ""
	}

	idx := strings.Index(acc, glimmerMessageTag)
	if idx < 0 {
		if !done {
			return false, ""
		}
		p.buffer.Reset()
		return acc != "", acc
	}

	header := strings.TrimSpace(acc[:idx])
	p.buffer.Reset()
	p.buffer.WriteString(acc[idx+len(glimmerMessageTag):])
	recipient, addressed := strings.CutPrefix(header, "to=")
	p.recipient = strings.TrimSpace(recipient)
	_, isTool := glimmerResolveToolName(p.tools, p.recipient)
	switch {
	case p.recipient == "self":
		p.state = glimmerParserThinking
	case isTool:
		p.state = glimmerParserTool
	case addressed && len(p.tools) > 0 && glimmerPossibleToolName(recipient):
		p.state = glimmerParserUnlistedTool
	default:
		p.state = glimmerParserContent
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
	if hold && p.state == glimmerParserUnlistedTool {
		controlStart, _ = glimmerUnlistedBlock(acc, done)
	} else if hold {
		if close := strings.Index(acc[controlStart:], glimmerATEMCallsClose); close >= 0 {
			controlStart += close + len(glimmerATEMCallsClose)
		} else {
			controlStart = len(acc)
		}
	}

	idx, markerLen := glimmerBodyTerminator(acc[controlStart:])
	if idx >= 0 {
		idx += controlStart
	}
	implicitIdx, waitForImplicit := p.implicitHeaderStart(acc, controlStart, done)
	if implicitIdx >= 0 && !waitForImplicit && (idx < 0 || implicitIdx < idx) {
		body = acc[:implicitIdx]
		p.buffer.Reset()
		p.buffer.WriteString(acc[implicitIdx:])
		return true, body, true
	}
	// A pending call may contain a literal terminator in an argument.
	if idx >= 0 && (!waitForImplicit || idx < implicitIdx) {
		body = acc[:idx]
		p.buffer.Reset()
		p.buffer.WriteString(acc[idx+markerLen:])
		return true, body, true
	}
	if done {
		p.buffer.Reset()
		return acc != "" || p.state == glimmerParserTool, acc, true
	}
	if hold {
		return false, "", false
	}
	if waitForImplicit {
		body = acc[:implicitIdx]
		p.buffer.Reset()
		p.buffer.WriteString(acc[implicitIdx:])
		return body != "", body, false
	}

	keep := 0
	for _, marker := range []string{glimmerEndMessageTag, glimmerEndTurnTag} {
		keep = max(keep, overlap(acc, marker))
	}
	if len(acc) == keep {
		return false, "", false
	}
	body = acc[:len(acc)-keep]
	p.buffer.Reset()
	p.buffer.WriteString(acc[len(acc)-keep:])
	return body != "", body, false
}

func (p *GlimmerParser) implicitHeaderStart(s string, search int, done bool) (idx int, wait bool) {
	for {
		i := strings.Index(s[search:], glimmerStartTag)
		if i < 0 {
			break
		}
		i += search

		switch p.assistantHeaderStatus(s[i:], done) {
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

func (p *GlimmerParser) assistantHeaderStatus(s string, done bool) glimmerHeaderStatus {
	if len(s) < len(glimmerAssistantHeaderPrefix) {
		if !done && strings.HasPrefix(glimmerAssistantHeaderPrefix, s) {
			return glimmerHeaderPending
		}
		return glimmerHeaderInvalid
	}
	if !strings.HasPrefix(s, glimmerAssistantHeaderPrefix) {
		return glimmerHeaderInvalid
	}

	rest := s[len(glimmerAssistantHeaderPrefix):]
	if strings.HasPrefix(rest, glimmerMessageTag) {
		return glimmerHeaderValid
	}
	if !done && strings.HasPrefix(glimmerMessageTag, rest) {
		return glimmerHeaderPending
	}
	if rest == "" {
		if done {
			return glimmerHeaderInvalid
		}
		return glimmerHeaderPending
	}

	const recipientPrefix = " to="
	if len(rest) < len(recipientPrefix) {
		if !done && strings.HasPrefix(recipientPrefix, rest) {
			return glimmerHeaderPending
		}
		return glimmerHeaderInvalid
	}
	if !strings.HasPrefix(rest, recipientPrefix) {
		return glimmerHeaderInvalid
	}

	recipientAndAfter := rest[len(recipientPrefix):]
	messageIdx := strings.Index(recipientAndAfter, glimmerMessageTag)
	if messageIdx >= 0 {
		recipient := recipientAndAfter[:messageIdx]
		if p.validAssistantRecipient(recipient) {
			return glimmerHeaderValid
		}
		body := recipientAndAfter[messageIdx+len(glimmerMessageTag):]
		if len(p.tools) == 0 || !glimmerPossibleToolName(recipient) || !glimmerMayBeATEM(body, done) {
			return glimmerHeaderInvalid
		}
		end, status := glimmerUnlistedBlock(body, done)
		if status != glimmerHeaderValid {
			return status
		}
		name, _, err := p.parseATEM(body[:end], api.Tool{})
		if resolved, _ := p.resolveInvokeName(name); err != nil || resolved != recipient {
			return glimmerHeaderInvalid
		}
		// A quoted call stays in the current message unless followed by a
		// terminator, the end of the stream, or another valid header.
		tail := strings.TrimLeftFunc(body[end:], unicode.IsSpace)
		if i, _ := glimmerBodyTerminator(tail); i == 0 || done && tail == "" {
			return glimmerHeaderValid
		}
		if !done && (!utf8.FullRuneInString(tail) || strings.HasPrefix(glimmerEndMessageTag, tail) || strings.HasPrefix(glimmerEndTurnTag, tail)) {
			return glimmerHeaderPending
		}
		return p.assistantHeaderStatus(tail, done)
	}
	if done {
		return glimmerHeaderInvalid
	}
	if recipientAndAfter == "" {
		return glimmerHeaderPending
	}
	if strings.ContainsAny(recipientAndAfter, " \t\r\n") {
		return glimmerHeaderInvalid
	}
	if lt := strings.IndexByte(recipientAndAfter, '<'); lt >= 0 {
		if strings.HasPrefix(glimmerMessageTag, recipientAndAfter[lt:]) {
			return glimmerHeaderPending
		}
		return glimmerHeaderInvalid
	}
	return glimmerHeaderPending
}

// Shield literal control tokens in arguments, but don't let a truncated call
// borrow the closing tags of a later message.
func glimmerUnlistedBlock(s string, done bool) (int, glimmerHeaderStatus) {
	block, tail, _ := strings.Cut(s, glimmerATEMInvokeClose)
	if open := strings.LastIndex(block, glimmerATEMCallsOpen); open > 0 {
		before := block[:open]
		if i, _ := glimmerBodyTerminator(before); i >= 0 || strings.Contains(before, glimmerAssistantHeaderPrefix) {
			return 0, glimmerHeaderInvalid
		}
	}
	if rest, ok := strings.CutPrefix(strings.TrimLeftFunc(tail, unicode.IsSpace), glimmerATEMCallsClose); ok {
		return len(s) - len(rest), glimmerHeaderValid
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

func glimmerPossibleToolName(name string) bool {
	switch name {
	case "", "self", "user", "commentary":
		return false
	}
	return !strings.ContainsAny(name, "<>") && strings.IndexFunc(name, unicode.IsSpace) < 0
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
	return !p.contentStreamed && len(p.tools) > 0 && (p.state == glimmerParserUnlistedTool ||
		p.state == glimmerParserContent && !p.isCommentaryRecipient(p.recipient))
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
		if i, pending := p.implicitHeaderStart(text, 0, done); i >= 0 && !pending {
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

// contentToolCallFallback recovers a standalone ATEM block. A missing or
// fumbled recipient requires a declared tool. An explicit, matching recipient
// lets the client handle an unavailable tool and report it back to the model.
func (p *GlimmerParser) contentToolCallFallback(body string, complete bool) (api.ToolCall, bool) {
	if !complete || !p.canRecoverToolCall() {
		return api.ToolCall{}, false
	}
	trimmed := strings.TrimSpace(body)
	if !strings.HasPrefix(trimmed, glimmerATEMCallsOpen) || !strings.HasSuffix(trimmed, glimmerATEMCallsClose) {
		return api.ToolCall{}, false
	}
	resolved, declared := p.resolveInvokeName(glimmerATEMInvokeName(trimmed))
	if !declared {
		if p.state != glimmerParserUnlistedTool || resolved != p.recipient {
			return api.ToolCall{}, false
		}
		// A second, malformed header may not have split the message.
		if end, _ := glimmerUnlistedBlock(trimmed, true); end != len(trimmed) {
			return api.ToolCall{}, false
		}
	}
	tool := p.tools[resolved]
	if _, args, err := p.parseATEM(trimmed, tool); err == nil {
		return p.newToolCall(resolved, args), true
	}
	return api.ToolCall{}, false
}

// glimmerATEMInvokeName extracts the invoke element's function name from a body
// already known to carry the ATEM wrapper, or "" when the invoke is malformed.
func glimmerATEMInvokeName(body string) string {
	inner := strings.TrimSpace(body[len(glimmerATEMCallsOpen) : len(body)-len(glimmerATEMCallsClose)])
	if !strings.HasPrefix(inner, glimmerATEMInvokeOpen) {
		return ""
	}
	name, _, ok := glimmerCutInvokeName(inner[len(glimmerATEMInvokeOpen):])
	if !ok {
		return ""
	}
	return name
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
	if p.recipient == "" {
		return api.ToolCall{}, fmt.Errorf("empty Glimmer function name")
	}

	recipient, ok := glimmerResolveToolName(p.tools, p.recipient)
	if !ok {
		return api.ToolCall{}, fmt.Errorf("undeclared Glimmer function %q", p.recipient)
	}
	tool := p.tools[recipient]

	name, args, err := p.parseATEM(body, tool)
	if err != nil {
		return api.ToolCall{}, fmt.Errorf("parse Glimmer call to %s: %w", p.recipient, err)
	}
	if resolved, ok := p.resolveInvokeName(name); !ok || resolved != recipient {
		return api.ToolCall{}, fmt.Errorf("Glimmer recipient %q does not match ATEM invoke %q", p.recipient, name)
	}
	return p.newToolCall(recipient, args), nil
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

func (p *GlimmerParser) parseATEM(body string, tool api.Tool) (string, api.ToolCallFunctionArguments, error) {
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

		properties := tool.Function.Parameters.Properties
		property, declared := properties.Get(paramName)
		if p.shouldUnescapeAttribute(paramName, declared) {
			paramName = glimmerUnescapeAttribute.Replace(paramName)
			property, _ = properties.Get(paramName)
		}
		// With no tool schema, Glimmer keeps non-JSON values as literal text.
		if tool.Function.Name == "" {
			var arg any
			if json.Unmarshal([]byte(value), &arg) != nil {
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
