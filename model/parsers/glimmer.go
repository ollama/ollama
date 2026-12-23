package parsers

import (
	"cmp"
	"encoding/json"
	"errors"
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
	total        int // how much text has arrived
	recipient    string
	tools        map[string]api.Tool
	callIndex    int
	emitThinking bool

	// held keeps back a message that may be a tool call until it ends, so it
	// either becomes a call or streams as content, never half of each.
	held    bool
	opening bool // it isn't known yet if the message starts with a call

	// Separate visible message bodies, not chunks or tool calls. Commentary
	// can have framing whitespace on either side of the progress update.
	contentStreamed bool
	seenContent     bool
	trimContent     bool
	contentSpace    strings.Builder

	pos   int          // how much of the current message has been read
	row   int          // where the calls after a possible header end so far
	scan  glimmerScan  // reads the call that starts the message
	ahead glimmerScan  // reads the call after a possible header
	open  map[int]bool // where calls start that leave an argument open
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
	p.total = 0
	p.ahead = glimmerScan{}
	p.open = make(map[int]bool)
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
	p.total += len(s)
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
	acc := strings.TrimPrefix(p.buffer.String()[p.read:], glimmerAssistantHeaderPrefix)
	header, body, ok := strings.Cut(acc, glimmerMessageTag)
	if !ok {
		if !done {
			return false, ""
		}
		p.read = p.buffer.Len()
		if _, next, _ := glimmerNextMessage(acc, done); next == "" {
			return false, ""
		}
		return true, acc
	}

	// A message that quotes a terminator leaves its last part before the header.
	for _, tag := range glimmerSeparatorTags {
		if i := strings.LastIndex(header, tag); i >= 0 {
			header = header[i+len(tag):]
		}
	}
	header = strings.TrimSpace(header)
	p.read = p.buffer.Len() - len(body)
	recipient, addressed := strings.CutPrefix(header, "to=")
	p.recipient = strings.TrimSpace(recipient)
	p.trimContent = p.recipient == "commentary"
	_, isTool := glimmerResolveToolName(p.tools, p.recipient)
	commentary := p.isCommentaryRecipient(p.recipient)
	p.held = p.recipient != "self" && len(p.tools) > 0
	p.opening = p.held
	p.pos, p.row = 0, 0
	p.scan = p.newScan(len(body))
	p.scan.update = commentary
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
	if p.opening {
		// A whole call is never split, whatever its arguments quote. Anything
		// else is text up to the next message.
		end, status := p.scan.read(acc, done)
		if status == glimmerHeaderPending {
			return false, "", false
		}
		p.opening = false
		p.pos = end
		if status == glimmerHeaderInvalid && (p.state == glimmerParserContent || p.scan.update && !p.scan.cutOff()) {
			p.state = glimmerParserContent
			p.held = false
		}
	}

	end, next, complete := p.messageEnd(acc, done)
	switch {
	case complete:
	case done:
		end, next, complete = len(acc), len(acc), true
	case p.held || end == 0 || p.awaitsOpener(acc):
		return false, "", false
	}
	p.read += next
	p.pos = 0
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
		i := strings.IndexByte(s[p.pos:], '<')
		if i < 0 {
			p.pos = len(s)
			return p.pos, p.pos, false
		}
		p.pos += i
		tag, wait := glimmerTagAt(s[p.pos:], glimmerBoundaryTags, done)
		switch {
		case wait:
			return p.pos, p.pos, false
		case tag == glimmerStartTag:
			switch p.assistantHeaderStatus(s[p.pos:], done) {
			case glimmerHeaderValid:
				return p.pos, p.pos, true
			case glimmerHeaderPending:
				return p.pos, p.pos, false
			}
		case tag != "":
			return p.pos, p.pos + len(tag), true
		}
		// If a row of calls ends in one that isn't real, none of them are.
		p.pos += cmp.Or(p.row, len(tag), 1)
		p.row = 0
	}
}

// glimmerScan reads a call tag by tag. It resumes where it stopped, so a long
// call isn't read again each time text arrives. If the model leaves an argument
// open, it takes the rest of the output to know that the call isn't whole.
type glimmerScan struct {
	start  int // in all the text so far
	pos    int // from start
	part   glimmerPart
	status glimmerHeaderStatus
	args   [][2]int // where each argument starts, and its last closing tag

	// An argument can quote other calls. Their closing tags don't end it.
	inner int          // start of the call being read
	outer []int        // starts of the calls that quote it
	loose bool         // it has text after </atem:parameter>
	open  map[int]bool // starts of the calls that leave an argument open

	plain  bool // read quoted calls as text, up to a new message
	update bool // the call is in a progress update, so likely an example
}

// newScan reads a call that starts size bytes before the end of the text so far.
func (p *GlimmerParser) newScan(size int) glimmerScan {
	start := p.total - size
	return glimmerScan{start: start, inner: start, status: glimmerHeaderPending, plain: p.open[start], open: p.open}
}

// glimmerPart is the part of a call that comes next.
type glimmerPart int

const (
	glimmerPartCalls  glimmerPart = iota // <atem:function_calls>
	glimmerPartInvoke                    // <atem:invoke name="
	glimmerPartName                      // the rest of the name
	glimmerPartParam                     // a parameter, or the end of the invoke
	glimmerPartValue                     // the rest of the parameter
	glimmerPartClosed                    // either one, after a closing tag that may be in the value
	glimmerPartEnd                       // </atem:function_calls>
)

var (
	glimmerPartTags = [...][]string{
		glimmerPartCalls:  {glimmerATEMCallsOpen},
		glimmerPartInvoke: {glimmerATEMInvokeOpen},
		glimmerPartName:   {`">`, glimmerMessageTag, glimmerATEMParamOpen},
		glimmerPartParam:  {glimmerATEMParamOpen, glimmerATEMInvokeClose},
		glimmerPartValue:  {glimmerATEMParamClose, glimmerATEMCallsOpen, glimmerATEMCallsClose},
		glimmerPartClosed: {glimmerATEMParamOpen, glimmerATEMInvokeClose, glimmerATEMCallsClose, glimmerATEMParamClose},
		glimmerPartEnd:    {glimmerATEMCallsClose},
	}
	glimmerBoundaryTags  = []string{glimmerEndMessageTag, glimmerEndTurnTag, glimmerStartTag}
	glimmerPlainTags     = append([]string{glimmerATEMParamClose}, glimmerBoundaryTags...)
	glimmerSeparatorTags = []string{glimmerEndTurnTag, glimmerEndMessageTag, glimmerAssistantHeaderPrefix}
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

// read returns where the call ends, with any space after it. If the call isn't
// whole, that's where it breaks off.
func (c *glimmerScan) read(s string, done bool) (int, glimmerHeaderStatus) {
	for c.status == glimmerHeaderPending {
		if !c.next(s, done) {
			return 0, c.status
		}
	}
	if c.status == glimmerHeaderValid {
		c.skipSpace(s)
	}
	return c.pos, c.status
}

func (c *glimmerScan) skipSpace(s string) {
	c.pos = len(s) - len(strings.TrimLeftFunc(s[c.pos:], unicode.IsSpace))
}

// next reads the next tag, or returns false if that takes more text.
func (c *glimmerScan) next(s string, done bool) bool {
	tags, skip := glimmerPartTags[c.part], 0
	switch c.part {
	case glimmerPartName:
		skip = strings.IndexAny(s[c.pos:], `"<`)
	case glimmerPartValue:
		skip = strings.IndexByte(s[c.pos:], '<')
		if c.plain {
			tags = glimmerPlainTags
		}
	default:
		c.skipSpace(s)
	}
	if skip < 0 {
		skip = len(s) - c.pos
	}
	c.pos += skip
	tag, wait := glimmerTagAt(s[c.pos:], tags, done)
	if wait {
		return false
	}

	quoted := len(c.outer) > 0
	switch tag {
	case glimmerATEMCallsOpen:
		if c.part == glimmerPartValue {
			c.outer = append(c.outer, c.inner)
			c.inner = c.start + c.pos
		}
		c.part = glimmerPartInvoke
	case glimmerATEMInvokeOpen:
		c.part = glimmerPartName
	case `">`:
		c.part = glimmerPartParam
	case glimmerMessageTag:
		// The model can write this in a name, or instead of the end of one.
	case glimmerATEMParamOpen:
		if c.part == glimmerPartName && !strings.HasSuffix(s[:c.pos], glimmerMessageTag) {
			return c.fail()
		}
		c.part, c.loose = glimmerPartValue, false
		if !quoted {
			c.args = append(c.args, [2]int{c.pos + len(tag)})
		}
	case glimmerATEMParamClose:
		if quoted && c.part == glimmerPartClosed {
			// The second closing tag belongs to the call around this one.
			return c.fail()
		}
		c.part = glimmerPartClosed
		if !quoted {
			c.args[len(c.args)-1][1] = c.pos
		}
	case glimmerATEMInvokeClose:
		c.part = glimmerPartEnd
	case glimmerATEMCallsClose:
		switch {
		case quoted && (c.part != glimmerPartValue || c.loose):
			// The sample call in the system prompt has text between its tags.
			c.leave()
		case c.part == glimmerPartEnd:
			c.status = glimmerHeaderValid
		case c.part == glimmerPartClosed:
			// With no invoke close, that takes a new message right after it.
			_, _, status := glimmerNextMessage(s[c.pos+len(tag):], done)
			if status == glimmerHeaderPending {
				return false
			}
			if status == glimmerHeaderValid {
				return c.fail()
			}
			c.part = glimmerPartValue
		}
	case glimmerEndMessageTag, glimmerEndTurnTag, glimmerStartTag:
		// Only a plain scan looks for these.
		to, next, status := glimmerNextMessage(s[c.pos:], done)
		if status == glimmerHeaderPending {
			return false
		}
		literal := tag == glimmerStartTag && c.update && !c.closed() && glimmerToolRecipient(to)
		if status == glimmerHeaderValid && !literal {
			return c.fail()
		}
		c.pos = max(c.pos, len(s)-len(next)-len(tag))
	default:
		switch {
		case c.part == glimmerPartClosed:
			c.part, c.loose = glimmerPartValue, quoted
		case c.pos < len(s) && (c.part == glimmerPartValue || c.part == glimmerPartName && s[c.pos] == '"'):
			c.pos++
		default:
			return c.fail()
		}
	}
	c.pos += len(tag)
	return true
}

// fail ends a call that isn't whole.
func (c *glimmerScan) fail() bool {
	open := c.part == glimmerPartValue
	if open {
		c.open[c.inner] = true
	}
	switch {
	case len(c.outer) > 0:
		// It was only quoted, so the argument around it goes on.
		c.leave()
	case open && !c.plain:
		// A quoted call that's cut off may have taken this one's closing tags.
		// If not, find the message that follows.
		*c = glimmerScan{start: c.start, inner: c.start, status: glimmerHeaderPending, open: c.open, plain: true, update: c.update}
	default:
		c.status = glimmerHeaderInvalid
	}
	return true
}

// leave goes back to the argument that quotes the call.
func (c *glimmerScan) leave() {
	last := len(c.outer) - 1
	c.inner, c.outer = c.outer[last], c.outer[:last]
	c.part, c.loose = glimmerPartValue, false
}

// closed reports whether the last argument has a closing tag.
func (c *glimmerScan) closed() bool {
	return c.args[len(c.args)-1][1] > 0
}

// cutOff reports whether the call stops in an argument with no closing tag.
func (c *glimmerScan) cutOff() bool {
	return c.part == glimmerPartValue && !c.closed()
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

// glimmerNextMessage skips any terminators that s starts with. It's valid if a
// new message follows, or nothing at all.
func glimmerNextMessage(s string, done bool) (recipient, next string, status glimmerHeaderStatus) {
	ended := false
	for {
		s = strings.TrimLeftFunc(s, unicode.IsSpace)
		tag, wait := glimmerTagAt(s, glimmerSeparatorTags, done)
		if wait {
			return "", s, glimmerHeaderPending
		}
		if tag != glimmerEndMessageTag && tag != glimmerEndTurnTag {
			break
		}
		s, ended = s[len(tag):], true
	}
	if s == "" {
		return "", "", glimmerHeaderValid
	}
	recipient, _, status = glimmerCutHeader(s, done)
	if ended && status == glimmerHeaderInvalid {
		// The model can leave out <|start|>assistant after a terminator.
		header, _, _ := strings.Cut(s, "<")
		tag, wait := glimmerTagAt(s[len(header):], []string{glimmerMessageTag}, done)
		if wait {
			return "", s, glimmerHeaderPending
		}
		if tag != "" {
			return strings.TrimPrefix(strings.TrimSpace(header), "to="), s, glimmerHeaderValid
		}
	}
	return recipient, s, status
}

func (p *GlimmerParser) assistantHeaderStatus(s string, done bool) glimmerHeaderStatus {
	for {
		recipient, body, status := glimmerCutHeader(s[p.row:], done)
		if status != glimmerHeaderValid || recipient == "" || p.validAssistantRecipient(recipient) {
			return status
		}

		// Any other recipient takes a whole call that ends its message.
		if len(p.tools) == 0 || !glimmerToolRecipient(recipient) {
			return glimmerHeaderInvalid
		}
		if p.ahead.start != p.total-len(body) {
			p.ahead = p.newScan(len(body))
		}
		end, status := p.ahead.read(body, done)
		if status == glimmerHeaderPending {
			return status
		}
		after := body[end:]
		row := len(s) - len(after)
		if status == glimmerHeaderInvalid {
			p.row = row
			return status
		}
		tag, wait := glimmerTagAt(after, glimmerSeparatorTags, done)
		switch {
		case wait:
			return glimmerHeaderPending
		case tag == "" && after != "":
			status = glimmerHeaderInvalid
		case tag == glimmerEndMessageTag && p.state == glimmerParserThinking:
			// Thinking closes with <|eom|>, so a call right before it is a
			// quoted example, unless another call or nothing at all follows.
			var to, next string
			to, next, status = glimmerNextMessage(after, done)
			if status == glimmerHeaderPending {
				return status
			}
			if next != "" && !glimmerToolRecipient(to) {
				status = glimmerHeaderInvalid
			}
		}

		p.row = row
		name, _, err := p.parseATEM(body[:end], &p.ahead)
		if tool, declared := glimmerResolveToolName(p.tools, recipient); err != nil || declared && name != tool {
			return glimmerHeaderInvalid
		}
		if status != glimmerHeaderValid || p.state != glimmerParserThinking || tag != glimmerAssistantHeaderPrefix {
			return status
		}
	}
}

func (p *GlimmerParser) validAssistantRecipient(recipient string) bool {
	return recipient == "self" || recipient == "user" || p.isCommentaryRecipient(recipient) ||
		p.tools[recipient].Function.Name != ""
}

func glimmerToolRecipient(name string) bool {
	return name != "" && name != "user" && name != "self" && name != "commentary" &&
		!strings.ContainsAny(name, "<>") && strings.IndexFunc(name, unicode.IsSpace) < 0
}

// The invoke names the tool, even if the recipient differs. Without a tool
// recipient, an undeclared call may be a quoted example.
func (p *GlimmerParser) contentToolCallFallback(body string, complete bool) (api.ToolCall, bool) {
	if !complete || !p.held || p.isCommentaryRecipient(p.recipient) {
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

// parseATEM reads the call in body, given the scan that found it.
func (p *GlimmerParser) parseATEM(body string, call *glimmerScan) (string, api.ToolCallFunctionArguments, error) {
	args := api.NewToolCallFunctionArguments()
	if call.status != glimmerHeaderValid || strings.TrimSpace(body[call.pos:]) != "" {
		return "", args, glimmerATEMError(body, call)
	}
	_, invoke, _ := strings.Cut(body, glimmerATEMInvokeOpen)
	name, _, _ := glimmerCutInvokeName(invoke)
	if name == "" {
		return "", args, fmt.Errorf("malformed ATEM invoke name")
	}
	name, declaredTool := p.resolveInvokeName(name)
	properties := p.tools[name].Function.Parameters.Properties

	for _, arg := range call.args {
		paramName, value, ok := strings.Cut(body[arg[0]:arg[1]], `">`)
		if !ok {
			return "", args, fmt.Errorf("malformed ATEM parameter name")
		}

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

func glimmerATEMError(body string, call *glimmerScan) error {
	err := errors.New("malformed ATEM invoke")
	text := strings.TrimSpace(body)
	if !strings.HasPrefix(text, glimmerATEMCallsOpen) || !strings.HasSuffix(text, glimmerATEMCallsClose) {
		err = errors.New("missing ATEM function_calls wrapper")
	}
	if call.part == glimmerPartValue {
		if name, _, ok := strings.Cut(body[call.args[len(call.args)-1][0]:], `">`); ok {
			err = fmt.Errorf("%w: unterminated ATEM parameter %q", err, name)
		}
	}
	return err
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
