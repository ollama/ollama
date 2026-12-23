package parsers

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"slices"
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
	glimmerContentPadding        = " \t\r\n"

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

	// Separate visible message bodies, not chunks or tool calls. Commentary
	// can have framing whitespace on either side of the progress update.
	seenContent  bool
	trimContent  bool
	contentSpace strings.Builder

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
	p.seenContent = false
	p.trimContent = false
	p.contentSpace.Reset()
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
				p.writeContent(&contentSB, body)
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
			p.contentSpace.Reset()
		}
		if !progress {
			break
		}
	}

	return contentSB.String(), thinkingSB.String(), calls, nil
}

func (p *GlimmerParser) writeContent(out *strings.Builder, body string) {
	// Don't reformat fallback text from an unrecognized tool recipient.
	if !p.contentStreamed && (p.recipient == "" || p.recipient == "commentary") {
		if p.trimContent || p.seenContent {
			body = strings.TrimLeft(body, glimmerContentPadding)
			if body == "" {
				return
			}
			// A quoted markup example can include a literal final newline.
			p.trimContent = !strings.HasPrefix(body, glimmerATEMCallsOpen)
		}
		if p.seenContent {
			out.WriteString("\n\n")
		}
		p.seenContent = true
	}
	if p.trimContent {
		// A space at the end of a chunk may still separate two words.
		text := strings.TrimRight(body, glimmerContentPadding)
		if text != "" {
			out.WriteString(p.contentSpace.String())
			p.contentSpace.Reset()
		}
		p.contentSpace.WriteString(body[len(text):])
		body = text
	}
	out.WriteString(body)
	p.contentStreamed = true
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
	p.trimContent = p.recipient == "commentary"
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
	} else if !done && p.state == glimmerParserContent && !p.contentStreamed && (p.trimContent || p.seenContent) {
		// Without tool recovery, still wait for a split quoted opener before
		// deciding whether trailing whitespace belongs to the example.
		prefix := strings.TrimLeft(acc, glimmerContentPadding)
		if prefix != "" && len(prefix) < len(glimmerATEMCallsOpen) && strings.HasPrefix(glimmerATEMCallsOpen, prefix) {
			return false, "", false
		}
	}
	if hold && p.canRecoverToolCall() && p.recipient != "" {
		controlStart, _ = p.block.scan(acc, done)
	} else if hold && !p.isCommentaryRecipient(p.recipient) {
		controlStart = p.wrapperEnd(acc, done)
	} else if hold {
		if close := strings.Index(acc[controlStart:], glimmerATEMCallsClose); close >= 0 {
			controlStart += close + len(glimmerATEMCallsClose)
		} else {
			controlStart = len(acc)
		}
	}

	// A pending call may contain a literal terminator. Only search the text
	// before it, not the growing argument on every chunk.
	implicitIdx, waitForImplicit := p.implicitHeaderStart(acc, controlStart, done)
	limit := len(acc)
	if implicitIdx >= 0 {
		limit = implicitIdx
	}
	if idx, markerLen := glimmerBodyTerminator(acc[controlStart:limit]); idx >= 0 {
		idx += controlStart
		next := idx + markerLen
		if idx != 0 && idx == p.block.boundary && implicitIdx >= next {
			// The recovered header may be separated from its marker by padding.
			next = implicitIdx
		}
		p.resetBuffer(acc[next:])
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

func (p *GlimmerParser) implicitHeaderStart(s string, search int, done bool) (idx int, wait bool) {
	for {
		i := strings.Index(s[search:], glimmerStartTag)
		if i < 0 {
			break
		}
		i += search

		switch p.assistantHeaderStatus(s, i, done) {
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

func (p *GlimmerParser) assistantHeaderStatus(buffer string, start int, done bool) glimmerHeaderStatus {
	const bare = glimmerAssistantHeaderPrefix + glimmerMessageTag
	const addressed = glimmerAssistantHeaderPrefix + " to="
	scan := &p.implicit
	if start != scan.start {
		*scan = glimmerHeaderScan{start: start}
	}
	input := buffer[start:]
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
		// parseATEM resolves namespace aliases. Compare canonical names, but
		// still require the full call and its boundary before leaving thinking.
		name, _, err := p.parseATEM(body[:end])
		resolved, _ := glimmerResolveToolName(p.tools, recipient)
		if err != nil || name != resolved {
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
	boundary         int // tentative message boundary inside an unfinished wrapper
	paramClose       int // end of a possible parameter close, including whitespace
	afterCallsOpen   bool
	afterInvokeOpen  bool
	afterInvokeClose bool
}

// glimmerBlockTag returns the tag at the leading '<', "" for a split tag,
// or just "<" for a literal that cannot become a control tag.
func glimmerBlockTag(s string) string {
	for _, tag := range []string{
		glimmerATEMParamOpen, glimmerATEMParamClose, glimmerAssistantHeaderPrefix,
		glimmerEndMessageTag, glimmerEndTurnTag, glimmerATEMCallsOpen, glimmerATEMCallsClose, glimmerATEMInvokeClose,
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

// A closing tag can be part of the value itself. It ends a parameter only
// before another parameter or the end of the invocation (after whitespace).
func glimmerParamTail(s string) glimmerHeaderStatus {
	const nextParam = "<atem:parameter"
	if strings.HasPrefix(s, nextParam) || strings.HasPrefix(s, glimmerATEMInvokeClose) {
		return glimmerHeaderValid
	}
	if !utf8.FullRuneInString(s) || strings.HasPrefix(nextParam, s) || strings.HasPrefix(glimmerATEMInvokeClose, s) {
		return glimmerHeaderPending
	}
	return glimmerHeaderInvalid
}

func glimmerCutParam(s string, commentary bool) (value, rest string, ok bool) {
	for start := 0; ; {
		i := strings.Index(s[start:], glimmerATEMParamClose)
		if i < 0 {
			return "", "", false
		}
		end := start + i
		start = end + len(glimmerATEMParamClose)
		tail := strings.TrimLeftFunc(s[start:], unicode.IsSpace)
		// A truncated example may be followed by a real call. Leave that
		// message boundary visible rather than borrowing its parameter end.
		next := strings.TrimPrefix(strings.TrimPrefix(tail, glimmerEndMessageTag), glimmerEndTurnTag)
		if !commentary && strings.HasPrefix(next, glimmerAssistantHeaderPrefix) {
			return s[:end], tail, true
		}
		// parseATEM has already removed the closing invoke tag.
		if tail == "" || glimmerParamTail(tail) == glimmerHeaderValid {
			return s[:end], tail, true
		}
	}
}

// Both kinds of calls must ignore wrapper tags inside parameter values.
// Resume after the whitespace following a possible close, even if the
// next tag or a UTF-8 space spans chunks.
func (b *glimmerBlockScan) nextTag(s string) string {
	if b.afterCallsOpen {
		// An opener alone can be literal. Wait for an actual invocation,
		// retaining the decision if the next message is still pending.
		tail := strings.TrimLeftFunc(s[b.pos:], unicode.IsSpace)
		b.pos = len(s) - len(tail)
		if strings.HasPrefix(tail, glimmerATEMInvokeOpen) {
			return glimmerATEMInvokeOpen
		}
		if !utf8.FullRuneInString(tail) || strings.HasPrefix(glimmerATEMInvokeOpen, tail) {
			return ""
		}
		b.afterCallsOpen = false
	}
	if b.paramClose != 0 && b.pos == b.paramClose {
		tail := strings.TrimLeftFunc(s[b.pos:], unicode.IsSpace)
		b.pos = len(s) - len(tail)
		switch glimmerParamTail(tail) {
		case glimmerHeaderPending:
			b.paramClose = b.pos
			return ""
		case glimmerHeaderValid:
			b.inParam, b.sawBoundary = false, false
			b.boundary = 0
			b.paramClose = 0
		}
	}
	i := strings.IndexByte(s[b.pos:], '<')
	if i < 0 {
		b.pos = len(s)
		return ""
	}
	b.pos += i
	tag := glimmerBlockTag(s[b.pos:])
	b.pos += len(tag)
	switch tag {
	case glimmerATEMParamOpen:
		b.inParam = true
		b.paramClose = 0
	case glimmerATEMParamClose:
		if b.inParam {
			b.paramClose = b.pos
		}
	}
	return tag
}

// Include an explicit terminator before a header (or EOF), but not a
// literal marker separated from it by argument text.
func glimmerBoundaryStart(s string, end int) int {
	before := strings.TrimRightFunc(s[:end], unicode.IsSpace)
	for _, marker := range []string{glimmerEndMessageTag, glimmerEndTurnTag} {
		if strings.HasSuffix(before, marker) {
			return len(before) - len(marker)
		}
	}
	return end
}

// A declared or missing recipient only needs the outer wrapper boundary.
// Unlike speculative recovery, the argument can quote an entire opener.
func (p *GlimmerParser) wrapperEnd(s string, done bool) int {
	b := &p.block
	for {
		tag := b.nextTag(s)
		switch tag {
		case "":
			return len(s)
		case glimmerAssistantHeaderPrefix:
			b.sawBoundary = true
			start := b.pos - len(glimmerAssistantHeaderPrefix)
			if at := glimmerBoundaryStart(s, start); at < start && b.boundary == 0 {
				switch p.assistantHeaderStatus(s, start, done) {
				case glimmerHeaderPending:
					b.pos = start
					return len(s)
				case glimmerHeaderValid:
					b.boundary = at
				}
			}
		case glimmerATEMCallsOpen:
			// A new message can quote a call after prose. Without an explicit
			// boundary, only a call at the start of the body is evidence.
			before := s[:b.pos-len(glimmerATEMCallsOpen)]
			b.afterCallsOpen = b.boundary != 0 || b.sawBoundary && strings.HasSuffix(strings.TrimRightFunc(before, unicode.IsSpace), glimmerMessageTag)
		case glimmerATEMInvokeOpen:
			if !b.inParam || b.boundary != 0 {
				return b.boundary
			}
			// Inside a value, even a header and invoke opener can be quoted.
			// A new invocation must start a parameter or close itself before
			// the enclosing parameter ends.
			b.afterCallsOpen = false
			b.pos += len(glimmerATEMInvokeOpen)
			b.afterInvokeOpen = true
		case glimmerATEMParamOpen, glimmerATEMInvokeClose:
			if b.afterInvokeOpen {
				// Keep the evidence while the implicit header is pending.
				b.pos -= len(tag)
				return 0
			}
		case glimmerATEMParamClose:
			b.afterInvokeOpen = false
		case glimmerATEMCallsClose:
			if !b.inParam {
				// Keep the boundary while waiting for a message terminator.
				b.pos -= len(glimmerATEMCallsClose)
				return b.pos + len(glimmerATEMCallsClose)
			}
		}
	}
}

// Shield literal control tokens in arguments, but don't let a truncated call
// borrow the closing tags of a later message. Each chunk extends the same s.
func (b *glimmerBlockScan) scan(s string, done bool) (int, glimmerHeaderStatus) {
	for b.pos < len(s) {
		if b.afterInvokeClose {
			rest := strings.TrimLeftFunc(s[b.pos:], unicode.IsSpace)
			b.pos = len(s) - len(rest)
			if strings.HasPrefix(rest, glimmerATEMCallsClose) {
				return b.pos + len(glimmerATEMCallsClose), glimmerHeaderValid
			}
			break
		}

		tag := b.nextTag(s)
		if tag == "" {
			break
		}
		switch tag {
		case glimmerAssistantHeaderPrefix, glimmerEndMessageTag, glimmerEndTurnTag:
			if !b.inParam {
				// The next header may still be split across chunks. Leave the
				// boundary for consumeBody until it can commit the split.
				b.pos -= len(tag)
				return 0, glimmerHeaderInvalid
			}
			b.sawBoundary = true
		case glimmerATEMCallsOpen:
			b.afterCallsOpen = b.sawBoundary
		case glimmerATEMInvokeOpen:
			return 0, glimmerHeaderInvalid
		case glimmerATEMInvokeClose:
			b.afterInvokeClose = !b.inParam
		}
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
	b := &p.block
	for {
		tag := b.nextTag(s)
		start = b.pos - len(tag)
		switch tag {
		case "":
			if done && b.boundary != 0 {
				return b.boundary, false
			}
			if done && b.paramClose != 0 {
				if end := glimmerBoundaryStart(s, len(s)); end < len(s) {
					return end, false
				}
			}
			// At EOF let the strict tool parser diagnose a truncated argument.
			if done && b.inParam && p.state == glimmerParserTool {
				return 0, true
			}
			return len(s), true
		case glimmerATEMCallsClose:
			if !b.inParam {
				b.pos = start
				return start, true
			}
		case glimmerEndMessageTag, glimmerEndTurnTag:
			if !b.inParam {
				return start, false
			}
		case glimmerAssistantHeaderPrefix:
			if b.inParam && b.paramClose == 0 || b.boundary != 0 {
				continue
			}
			switch p.assistantHeaderStatus(s, start, done) {
			case glimmerHeaderValid:
				if !b.inParam {
					return start, false
				}
				// A literal close and header are still argument text if a
				// structural parameter end follows. Defer until then, a new
				// invocation, or EOF, without rescanning the growing value.
				b.boundary = glimmerBoundaryStart(s, start)
			case glimmerHeaderPending:
				b.pos = start
				return len(s), true
			}
		case glimmerATEMCallsOpen:
			b.afterCallsOpen = b.boundary != 0
		case glimmerATEMInvokeOpen:
			return b.boundary, false
		}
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
		value, tail, ok := glimmerCutParam(params, p.isCommentaryRecipient(p.recipient))
		if !ok {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("unterminated ATEM parameter %q", paramName)
		}
		params = tail

		property, declared := properties.Get(paramName)
		if p.shouldUnescapeAttribute(paramName, declared) {
			paramName = glimmerUnescapeAttribute.Replace(paramName)
			property, _ = properties.Get(paramName)
		}
		var paramType api.PropertyType
		if len(property.AnyOf) > 0 {
			for _, option := range property.AnyOf {
				paramType = append(paramType, option.Type...)
			}
		} else {
			paramType = property.Type
		}
		args.Set(paramName, glimmerToolValue(value, paramType, declaredTool))
	}

	return name, args, nil
}

// Keep JSON numbers exact in schema-free arguments and inside declared
// containers. Scalar coercion (including JSON-looking strings) is unchanged.
func glimmerToolValue(value string, types api.PropertyType, declared bool) any {
	if declared {
		s := strings.TrimLeft(value, " \t\r\n")
		array := strings.HasPrefix(s, "[") && slices.Contains(types, "array")
		object := strings.HasPrefix(s, "{") && slices.Contains(types, "object")
		if !array && !object {
			return parseTypedToolValue(value, types)
		}
	}
	dec := json.NewDecoder(strings.NewReader(value))
	dec.UseNumber()
	var arg any
	if err := dec.Decode(&arg); err != nil || !errors.Is(dec.Decode(new(any)), io.EOF) {
		return value
	}
	return arg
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
