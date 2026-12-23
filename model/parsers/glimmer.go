package parsers

import (
	"cmp"
	"encoding/json"
	"fmt"
	"log/slog"
	"slices"
	"strconv"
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
	read         int // how much of buffer has been used
	recipient    string
	tools        map[string]api.Tool
	callIndex    int
	emitThinking bool

	// held keeps back a message that may be a tool call until it ends, so it
	// either becomes a call or streams as content, never half of each.
	held bool

	// Separate visible message bodies, not chunks or tool calls. Commentary
	// can have framing whitespace on either side of the progress update.
	contentStreamed bool
	seenContent     bool
	trimContent     bool
	contentSpace    strings.Builder

	scan  glimmerScan // reads the current message
	ahead glimmerScan // reads past a header that may only be quoted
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
	p.read = 0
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

	// Drop used text once per chunk. A chunk can release many held messages.
	if p.read > 0 {
		rest := p.buffer.String()[p.read:]
		p.buffer.Reset()
		p.buffer.WriteString(rest)
		p.read = 0
	}
	return contentSB.String(), thinkingSB.String(), calls, nil
}

func (p *GlimmerParser) writeContent(out *strings.Builder, body string) {
	// Don't reformat fallback text from an unrecognized tool recipient.
	if !p.contentStreamed && (p.recipient == "" || p.recipient == "commentary") {
		if p.trimContent || p.seenContent {
			text := strings.TrimLeft(body, glimmerContentPadding)
			if !p.trimContent {
				// Drop blank lines before an answer, but not its indentation.
				space := body[:len(body)-len(text)]
				if i := strings.LastIndexByte(space, '\n'); i >= 0 {
					p.contentSpace.Reset()
					space = space[i+1:]
				}
				p.contentSpace.WriteString(space)
			}
			if text == "" {
				return
			}
			body = text
			// A quoted markup example can include a literal final newline.
			p.trimContent = !strings.HasPrefix(body, glimmerATEMCallsOpen)
		}
		if p.seenContent {
			out.WriteString("\n\n")
		}
		p.seenContent = true
	}
	text := body
	if p.trimContent {
		// A space at the end of a chunk may still separate two words.
		text = strings.TrimRight(body, glimmerContentPadding)
	}
	if text != "" {
		out.WriteString(p.contentSpace.String())
		p.contentSpace.Reset()
	}
	out.WriteString(text)
	p.contentSpace.WriteString(body[len(text):])
	p.contentStreamed = true
}

func (p *GlimmerParser) consumeHeader(done bool) (progress bool, fallback string) {
	acc := p.buffer.String()[p.read:]
	if strings.HasPrefix(acc, glimmerAssistantHeaderPrefix) {
		acc = acc[len(glimmerAssistantHeaderPrefix):]
		p.read += len(glimmerAssistantHeaderPrefix)
	} else if strings.HasPrefix(glimmerAssistantHeaderPrefix, acc) && strings.HasPrefix(acc, "<") && !done {
		return false, ""
	}

	idx := strings.Index(acc, glimmerMessageTag)
	if idx < 0 {
		if !done {
			return false, ""
		}
		p.read += len(acc)
		return acc != "", acc
	}

	header := strings.TrimSpace(acc[:idx])
	// A message that quotes a terminator leaves its last part before the header.
	if i := strings.LastIndex(header, glimmerAssistantHeaderPrefix); i >= 0 {
		header = strings.TrimSpace(header[i+len(glimmerAssistantHeaderPrefix):])
	}
	p.read += idx + len(glimmerMessageTag)
	recipient, addressed := strings.CutPrefix(header, "to=")
	p.recipient = strings.TrimSpace(recipient)
	p.trimContent = p.recipient == "commentary"
	_, isTool := glimmerResolveToolName(p.tools, p.recipient)
	commentary := p.isCommentaryRecipient(p.recipient)
	p.held = p.recipient != "self" && len(p.tools) > 0
	p.scan = glimmerScan{call: p.held, strict: commentary}
	p.ahead = glimmerScan{call: true}
	switch {
	case p.recipient == "self":
		p.state = glimmerParserThinking
	case isTool:
		p.state = glimmerParserTool
	default:
		p.state = glimmerParserContent
		keepRecipient := commentary || (addressed && glimmerToolRecipient(recipient))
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
	acc := p.buffer.String()[p.read:]
	if p.scan.call && !glimmerMayBeATEM(acc, done) {
		// This is prose, unless a declared tool is waiting for its arguments.
		p.scan.call = false
		if p.state == glimmerParserContent || p.scan.strict {
			p.state = glimmerParserContent
			p.held = false
		}
	}

	end, next, complete := p.messageEnd(acc, done)
	if p.scan.strict && p.scan.call && (complete || done && p.scan.closed) {
		// Commentary that stops short of a whole call is just an example.
		p.state = glimmerParserContent
	}
	switch {
	case complete:
	case done:
		end, next, complete = glimmerBoundaryStart(acc, len(acc)), len(acc), true
	case p.held || end == 0 || p.awaitsOpener(acc):
		return false, "", false
	}
	p.read += next
	p.scan.pos = 0
	return complete || end > 0, acc[:end], complete
}

// Without tool recovery, still wait for a split quoted opener before deciding
// whether trailing whitespace belongs to the example.
func (p *GlimmerParser) awaitsOpener(acc string) bool {
	if p.state != glimmerParserContent || p.contentStreamed || !p.trimContent && !p.seenContent {
		return false
	}
	prefix := strings.TrimLeft(acc, glimmerContentPadding)
	return prefix != "" && len(prefix) < len(glimmerATEMCallsOpen) && strings.HasPrefix(glimmerATEMCallsOpen, prefix)
}

// messageEnd finds where the current message ends and the next one starts. The
// model may leave out the terminator between them. If there's no end yet, the
// text before end is safe to stream.
func (p *GlimmerParser) messageEnd(s string, done bool) (end, next int, found bool) {
	for {
		tag := p.scan.nextTag(s, done)
		at := p.scan.pos
		if p.scan.arg && p.scan.cut > 0 && (tag == glimmerATEMCallsClose || tag == "" && done) {
			// The argument never closed, so the header in it was real.
			end = p.scan.cut
			return end, end + strings.Index(s[end:], glimmerStartTag), true
		}
		switch tag {
		case "":
			return at, at, false
		case glimmerEndMessageTag, glimmerEndTurnTag:
			return at, at + len(tag), true
		case glimmerATEMCallsClose:
			p.scan.call = false
			p.scan.pos += len(tag)
			continue
		case glimmerATEMCallsOpen:
			size, wait := len(tag), false
			if p.scan.arg {
				size, wait = p.quotedCall(s[at:], done)
			}
			if wait {
				return at, at, false
			}
			p.scan.pos += size
			continue
		}

		// Don't cut a real tool's call short over a header its argument may
		// quote, unless that starts a whole new call.
		start := glimmerBoundaryStart(s, at)
		if p.scan.arg && start < at && !p.callsDeclaredTool(s) {
			return start, at, true
		}
		switch p.assistantHeaderStatus(s[at:], done) {
		case glimmerHeaderValid:
			return start, at, true
		case glimmerHeaderPending:
			return at, at, false
		}
		// If a row of calls ends in one that isn't real, none of them are.
		p.scan.pos += cmp.Or(p.ahead.row, len(tag))
		p.ahead = glimmerScan{call: true}
	}
}

// quotedCall returns how much of s to skip for a call in an argument. The
// closing tags of a whole call are its own, so they can't end the argument.
func (p *GlimmerParser) quotedCall(s string, done bool) (size int, wait bool) {
	end, status := p.callEnd(s, done)
	if status == glimmerHeaderPending {
		return 0, true
	}
	size = len(glimmerATEMCallsOpen)
	if status == glimmerHeaderValid {
		if _, _, err := p.parseATEM(s[:end], &p.ahead); err == nil {
			size = end
		}
	}
	p.ahead = glimmerScan{call: true}
	return size, false
}

func (p *GlimmerParser) callsDeclaredTool(s string) bool {
	_, invoke, _ := strings.Cut(s, glimmerATEMInvokeOpen)
	name, _, _ := glimmerCutInvokeName(invoke)
	_, declared := p.resolveInvokeName(name)
	return declared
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

// glimmerScan steps through a message's tags. It resumes where it stopped, so a
// long call isn't read again each time text arrives.
type glimmerScan struct {
	pos int
	row int // when reading ahead, where the row of calls so far ends

	call   bool     // inside a call
	args   [][2]int // where each argument starts and ends
	arg    bool     // inside the last argument
	closed bool     // it has a closing tag that didn't end it
	cut    int      // where a header in it may start a new message
	strict bool     // ignore such headers until it has a closing tag
}

var (
	glimmerBoundaryTags = []string{glimmerEndMessageTag, glimmerEndTurnTag, glimmerStartTag}
	glimmerCallTags     = append([]string{glimmerATEMParamOpen, glimmerATEMCallsOpen, glimmerATEMCallsClose}, glimmerBoundaryTags...)
	glimmerArgumentTags = []string{glimmerATEMParamClose, glimmerATEMCallsOpen, glimmerStartTag}
	glimmerAfterArgTags = []string{glimmerATEMParamOpen, glimmerATEMInvokeClose, glimmerATEMCallsClose}
	glimmerAfterEndTags = []string{glimmerEndTurnTag, glimmerEndMessageTag, glimmerAssistantHeaderPrefix}
)

// glimmerTagAt returns the tag that s starts with, if any, or says to wait for
// one that's still arriving.
func glimmerTagAt(s string, tags []string, done bool) (tag string, wait bool) {
	for _, tag := range tags {
		if strings.HasPrefix(s, tag) {
			return tag, false
		}
		if !done && (strings.HasPrefix(tag, s) || !utf8.FullRuneInString(s)) {
			return "", true
		}
	}
	return "", false
}

// nextTag moves to the next tag that matters and returns it, or "" if that takes
// more text. In an argument, that's only a header that may start a new message,
// a call after one, or the end of a call with no invoke close.
func (c *glimmerScan) nextTag(s string, done bool) string {
	for {
		i := strings.IndexByte(s[c.pos:], '<')
		if i < 0 {
			c.pos = len(s)
			return ""
		}
		c.pos += i

		tags := glimmerBoundaryTags
		if c.arg {
			tags = glimmerArgumentTags
		} else if c.call {
			tags = glimmerCallTags
		}
		tag, wait := glimmerTagAt(s[c.pos:], tags, done)
		switch {
		case wait:
			return ""
		case tag == "":
			c.pos++
			continue
		case tag == glimmerATEMParamOpen:
			start := c.pos + len(tag)
			c.args = append(c.args, [2]int{start, len(s)})
			c.arg, c.closed, c.cut = true, false, 0
		case !c.arg:
			return tag
		case tag == glimmerATEMParamClose:
			// The value can contain this tag. It ends the argument only before
			// another one or the end of the call.
			after := strings.TrimLeftFunc(s[c.pos+len(tag):], unicode.IsSpace)
			ends, wait := glimmerTagAt(after, glimmerAfterArgTags, done)
			if ends == glimmerATEMCallsClose {
				// With no invoke close, that takes a new message right after it.
				next, status := glimmerNextMessage(after[len(ends):], done)
				if status == glimmerHeaderValid && next != "" {
					c.cut = cmp.Or(c.cut, glimmerBoundaryStart(s, len(s)-len(next)))
					return ends
				}
				ends, wait = "", status == glimmerHeaderPending
			}
			if wait {
				return ""
			}
			c.closed = ends == ""
			if ends != "" {
				c.args[len(c.args)-1][1] = c.pos
				c.arg = false
			}
		case c.strict && !c.closed:
			// quoted
		case tag == glimmerATEMCallsOpen:
			if c.cut > 0 {
				return tag
			}
		default:
			_, body, status := glimmerCutHeader(s[c.pos:], done)
			if status == glimmerHeaderPending {
				return ""
			}
			if status == glimmerHeaderValid {
				start := glimmerBoundaryStart(s, c.pos)
				if c.cut == 0 {
					c.cut = start
				}
				if start < c.pos || glimmerMayBeATEM(body, true) {
					return tag
				}
				if glimmerMayBeATEM(body, done) {
					return ""
				}
			}
		}
		c.pos += len(tag)
	}
}

type glimmerHeaderStatus int

const (
	glimmerHeaderInvalid glimmerHeaderStatus = iota
	glimmerHeaderPending
	glimmerHeaderValid
)

// glimmerCutHeader splits a message into its recipient, if it names one, and body.
func glimmerCutHeader(s string, done bool) (recipient, body string, status glimmerHeaderStatus) {
	const bare = glimmerAssistantHeaderPrefix + glimmerMessageTag
	const addressed = glimmerAssistantHeaderPrefix + " to="
	if body, ok := strings.CutPrefix(s, bare); ok {
		return "", body, glimmerHeaderValid
	}
	if rest, ok := strings.CutPrefix(s, addressed); ok {
		i := strings.IndexAny(rest, "< \t\r\n")
		if i < 0 {
			i = len(rest)
		}
		if body, ok := strings.CutPrefix(rest[i:], glimmerMessageTag); ok && i > 0 {
			return rest[:i], body, glimmerHeaderValid
		}
		if !done && strings.HasPrefix(glimmerMessageTag, rest[i:]) {
			return "", "", glimmerHeaderPending
		}
	} else if !done && (strings.HasPrefix(bare, s) || strings.HasPrefix(addressed, s)) {
		return "", "", glimmerHeaderPending
	}
	return "", "", glimmerHeaderInvalid
}

// glimmerNextMessage skips any terminators that s starts with and returns the
// rest. It's valid if that's a new message, or nothing at all.
func glimmerNextMessage(s string, done bool) (string, glimmerHeaderStatus) {
	for {
		s = strings.TrimLeftFunc(s, unicode.IsSpace)
		tag, wait := glimmerTagAt(s, glimmerAfterEndTags, done)
		switch {
		case wait:
			return s, glimmerHeaderPending
		case tag == glimmerEndMessageTag || tag == glimmerEndTurnTag:
			s = s[len(tag):]
			continue
		case s == "":
			return s, glimmerHeaderValid
		}
		_, _, status := glimmerCutHeader(s, done)
		return s, status
	}
}

func (p *GlimmerParser) assistantHeaderStatus(s string, done bool) glimmerHeaderStatus {
	for {
		recipient, body, status := glimmerCutHeader(s[p.ahead.row:], done)
		if status != glimmerHeaderValid {
			return status
		}
		// A known recipient is enough, except in an argument, which may quote it.
		known := recipient == "" || p.validAssistantRecipient(recipient)
		if known && !p.scan.arg {
			return glimmerHeaderValid
		}

		// Otherwise it takes a complete call that ends its message.
		if len(p.tools) == 0 || !glimmerToolRecipient(recipient) {
			return glimmerHeaderInvalid
		}
		end, status := p.callEnd(body, done)
		if status != glimmerHeaderValid {
			return status
		}
		after := strings.TrimLeftFunc(body[end:], unicode.IsSpace)
		tag, wait := glimmerTagAt(after, glimmerAfterEndTags, done)
		switch {
		case wait:
			return glimmerHeaderPending
		case tag == "" && after != "":
			status = glimmerHeaderInvalid
		case p.scan.arg:
			// The argument may quote the terminator too, unless a header or
			// nothing at all follows.
			_, status = glimmerNextMessage(after, done)
		case tag == glimmerEndMessageTag && p.state == glimmerParserThinking:
			// Thinking closes with <|eom|>, so a call right before it is a
			// quoted example, unless another call or nothing at all follows.
			var next string
			next, status = glimmerNextMessage(after, done)
			to, _, _ := glimmerCutHeader(next, done)
			if status == glimmerHeaderValid && next != "" && !glimmerToolRecipient(to) {
				status = glimmerHeaderInvalid
			}
		}
		if status == glimmerHeaderPending {
			return status
		}

		name, _, err := p.parseATEM(body[:end], &p.ahead)
		if tool, declared := glimmerResolveToolName(p.tools, recipient); err != nil || declared && name != tool {
			return glimmerHeaderInvalid
		}
		p.ahead = glimmerScan{call: true, row: len(s) - len(after)}
		if p.scan.arg || p.state != glimmerParserThinking || tag != glimmerAssistantHeaderPrefix {
			return status
		}
	}
}

// callEnd reads ahead to the end of the call that opens s.
func (p *GlimmerParser) callEnd(s string, done bool) (int, glimmerHeaderStatus) {
	if !glimmerMayBeATEM(s, done) {
		return 0, glimmerHeaderInvalid
	}
	tag := p.ahead.nextTag(s, done)
	for tag == glimmerATEMCallsOpen {
		if !p.ahead.arg && strings.TrimSpace(s[:p.ahead.pos]) != "" {
			return 0, glimmerHeaderInvalid // only an argument can quote another call
		}
		p.ahead.pos += len(tag)
		tag = p.ahead.nextTag(s, done)
	}
	switch {
	case tag == glimmerATEMCallsClose && !p.ahead.arg:
		return p.ahead.pos + len(tag), glimmerHeaderValid
	case tag == "" && !done:
		return 0, glimmerHeaderPending
	}
	return 0, glimmerHeaderInvalid
}

func (p *GlimmerParser) validAssistantRecipient(recipient string) bool {
	return recipient == "self" || recipient == "user" || p.isCommentaryRecipient(recipient) ||
		p.tools[recipient].Function.Name != ""
}

func glimmerToolRecipient(name string) bool {
	return name != "" && name != "user" && name != "self" && name != "commentary" &&
		!strings.ContainsAny(name, "<>") && strings.IndexFunc(name, unicode.IsSpace) < 0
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

// The invoke names the tool, even if the recipient differs. Without a tool
// recipient, an undeclared call may be a quoted example.
func (p *GlimmerParser) contentToolCallFallback(body string, complete bool) (api.ToolCall, bool) {
	if !complete || !p.held || p.scan.strict {
		return api.ToolCall{}, false
	}
	name, args, err := p.parseATEM(body, &p.scan)
	if err != nil {
		return api.ToolCall{}, false
	}
	if _, declared := p.tools[name]; !declared && p.recipient == "" {
		return api.ToolCall{}, false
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
	name, args, err := p.parseATEM(body, &p.scan)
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

// parseATEM reads the call in body, given a scan that found its arguments.
func (p *GlimmerParser) parseATEM(body string, scan *glimmerScan) (string, api.ToolCallFunctionArguments, error) {
	text := strings.TrimSpace(body)
	if !strings.HasPrefix(text, glimmerATEMCallsOpen) || !strings.HasSuffix(text, glimmerATEMCallsClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("missing ATEM function_calls wrapper")
	}
	text = strings.TrimSpace(text[len(glimmerATEMCallsOpen) : len(text)-len(glimmerATEMCallsClose)])
	if !strings.HasPrefix(text, glimmerATEMInvokeOpen) || !strings.HasSuffix(text, glimmerATEMInvokeClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("missing ATEM invoke wrapper")
	}
	_, invoke, _ := strings.Cut(body, glimmerATEMInvokeOpen)
	name, rest, ok := glimmerCutInvokeName(invoke)
	if !ok || name == "" {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM invoke name")
	}
	name, declaredTool := p.resolveInvokeName(name)
	properties := p.tools[name].Function.Parameters.Properties

	args := api.NewToolCallFunctionArguments()
	pos := len(body) - len(rest)
	for i, arg := range scan.args {
		start, end := arg[0], arg[1]
		if start < pos || strings.TrimSpace(body[pos:start]) != glimmerATEMParamOpen {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter")
		}
		open := scan.arg && i == len(scan.args)-1
		if open {
			end = len(body)
		}
		paramName, value, ok := strings.Cut(body[start:end], `">`)
		if !ok {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter name")
		}
		if open {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("unterminated ATEM parameter %q", paramName)
		}
		pos = end + len(glimmerATEMParamClose)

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
	tail, ok := strings.CutPrefix(strings.TrimSpace(body[pos:]), glimmerATEMInvokeClose)
	if !ok || strings.TrimSpace(tail) != glimmerATEMCallsClose {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter")
	}

	return name, args, nil
}

// Keep JSON numbers exact, where parseTypedToolValue would round large ones.
// Other scalar coercion (including JSON-looking strings) is unchanged.
func glimmerToolValue(value string, types api.PropertyType, declared bool) any {
	if declared {
		s := strings.TrimLeft(value, " \t\r\n")
		array := strings.HasPrefix(s, "[") && slices.Contains(types, "array")
		object := strings.HasPrefix(s, "{") && slices.Contains(types, "object")
		_, err := strconv.ParseFloat(value, 64)
		number := err == nil && json.Valid([]byte(value)) && slices.Contains(types, "number")
		if !array && !object && !number {
			return parseTypedToolValue(value, types)
		}
	}
	// Clients decode numbers as float64, so one that doesn't fit stays text.
	if json.Unmarshal([]byte(value), new(any)) != nil {
		return value
	}
	dec := json.NewDecoder(strings.NewReader(value))
	dec.UseNumber()
	var arg any
	if dec.Decode(&arg) != nil {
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
