package parsers

import (
	"regexp"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	glimmerStartTag      = "<|start|>"
	glimmerMessageTag    = "<|message|>"
	glimmerEndMessageTag = "<|eom|>"
	glimmerEndTurnTag    = "<|eot|>"
	glimmerAssistant     = glimmerStartTag + "assistant"

	glimmerSpace = " \t\r\n"
)

// GlimmerParser reads the messages in a Muse Glimmer response:
//
//	<|start|>assistant to=RECIPIENT<|message|>TEXT<|eom|>
//
// The recipient is "self" for thinking, "user" or "commentary" for content, or
// the name of a tool. The prompt already has the first <|start|>assistant.
//
// The model also writes these tags as plain text, in files, code and answers
// about its own format. So a message only ends where another one starts, or
// the response does. It normally has an end tag, but the model can leave it out.
type GlimmerParser struct {
	tools        map[string]api.Tool
	emitThinking bool
	callIndex    int
	cutOff       bool // the token limit ended the response

	buf     strings.Builder
	used    int  // how much of buf has been returned
	pos     int  // how much of the text after used has been read
	started bool // the current message's header has been read

	to     string       // the current message's recipient
	lines  glimmerLines // the current line of the message
	nest   glimmerNest  // the tags that are open, in a call or in text that shows one
	inCall bool         // the text after used starts with a tool call
	tries  int          // how often the call looked over, but wasn't

	content, thinking strings.Builder
	calls             []api.ToolCall
	space             string // returned only if more text follows it
	hasText           bool   // the current message has text
	hasContent        bool   // some message had content
	hasThinking       bool   // some message had thinking
}

func (p *GlimmerParser) HasToolSupport() bool     { return true }
func (p *GlimmerParser) HasThinkingSupport() bool { return true }
func (p *GlimmerParser) CutOff()                  { p.cutOff = true }

func (p *GlimmerParser) ToolCallOpen() []string {
	return []string{glimmerATEMCallsOpen}
}

func (p *GlimmerParser) PreservedTokens() []string {
	return []string{glimmerStartTag, glimmerMessageTag, glimmerEndMessageTag, glimmerEndTurnTag}
}

// ThinkingClose returns the ways an answer can start. The model writes a header
// first even if it doesn't think, and can think even if it's told not to.
func (p *GlimmerParser) ThinkingClose() []string {
	return []string{" to=user" + glimmerMessageTag, glimmerAssistant + glimmerMessageTag}
}

func (p *GlimmerParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	*p = GlimmerParser{
		tools:        make(map[string]api.Tool, len(tools)),
		emitThinking: thinkValue == nil || thinkValue.Bool(),
	}
	for _, tool := range tools {
		p.tools[tool.Function.Name] = tool
	}
	return tools
}

func (p *GlimmerParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buf.WriteString(s)
	for more := true; more && err == nil; {
		text := p.buf.String()[p.used:]
		switch {
		case !p.started:
			more = p.readHeader(text, done)
		case p.inCall:
			more, err = p.readCall(text, done)
		default:
			more = p.readText(text, done)
		}
	}
	if done {
		p.endMessage()
	}

	if p.used > 0 {
		rest := p.buf.String()[p.used:]
		p.buf.Reset()
		p.buf.WriteString(rest)
		p.used = 0
	}
	content, thinking, calls = p.content.String(), p.thinking.String(), p.calls
	p.content.Reset()
	p.thinking.Reset()
	p.calls = nil
	return content, thinking, calls, err
}

// Each of these reads as much of text as it can, and returns false if the rest
// needs more.

func (p *GlimmerParser) readHeader(text string, done bool) bool {
	to, n, partial := glimmerHeader(text, true)
	if partial && !done {
		return false
	}
	if partial {
		n = len(text) // the response ends inside the header
	}
	if n > 0 {
		p.endMessage()
	} else {
		to = p.to // this is the rest of a message that had a call
	}
	p.started = true
	p.startMessage(to, n)
	return true
}

func (p *GlimmerParser) readText(text string, done bool) bool {
loop:
	for {
		i := strings.IndexByte(text[p.pos:], '<')
		if i < 0 {
			p.advance(text, len(text))
			break
		}
		p.advance(text, p.pos+i)

		rest := text[p.pos:]
		tag, wait := glimmerTag(rest, done, glimmerEndMessageTag, glimmerEndTurnTag, glimmerAssistant, glimmerCallsOpen, glimmerCallsClose,
			glimmerInvokeOpen, glimmerInvokeClose, glimmerParamOpen, glimmerParamClose)
		if wait || !done && glimmerPartEscaped.MatchString(rest) {
			break
		}
		if _, partial := glimmerTag(rest, false, glimmerCallsOpen, glimmerInvokeOpen); partial && p.to != "" && p.canCall() {
			tag = glimmerInvokeOpen // the response ends inside a call's first tag
		}
		after := strings.TrimLeft(strings.TrimPrefix(rest, tag), glimmerSpace)
		switch tag {
		case glimmerEndMessageTag, glimmerEndTurnTag, glimmerAssistant:
			to, n, wait := p.nextMessage(rest, tag, done)
			if wait {
				break loop
			}
			if n > 0 {
				p.write(text)
				p.endMessage()
				p.startMessage(to, n)
				return true
			}
		case glimmerCallsOpen, glimmerInvokeOpen:
			if p.canCall() {
				call := tag == glimmerInvokeOpen
				if !call {
					// By itself, the tag is only a mention of it.
					next, partial := glimmerTag(after, false, glimmerCallsOpen, glimmerInvokeOpen)
					if partial && !done {
						break loop
					}
					call = next != "" || partial && p.to != ""
				}
				if call {
					p.write(text)
					p.inCall, p.tries, p.nest = true, 0, nil
					return true
				}
				break
			}
			if tag == glimmerInvokeOpen {
				// By itself, this is only a mention too.
				name, rest, wait := glimmerAttribute(after, done)
				next := ""
				if name != "" {
					next, wait = glimmerTag(strings.TrimLeft(rest, glimmerSpace), done, glimmerParamOpen, glimmerInvokeClose)
				}
				if wait {
					break loop
				}
				if next == "" {
					break
				}
			}
			if p.follow(tag, rest, done) {
				break loop
			}
		case glimmerCallsClose, glimmerInvokeClose, glimmerParamOpen, glimmerParamClose:
			if p.follow(tag, rest, done) {
				break loop
			}
		}
		p.advance(text, p.pos+max(1, len(tag)))
	}
	p.write(text)
	return false
}

// follow keeps track of the calls that text shows, from the tag at the start of
// s. In code, it's only a mention.
func (p *GlimmerParser) follow(tag, s string, done bool) (wait bool) {
	if tag != glimmerCallsOpen && tag != glimmerCallsClose {
		if code, wait := p.inCode(s, done); code || wait {
			return wait
		}
		if !p.shows() && tag != glimmerInvokeOpen {
			return false
		}
	}
	return p.nest.follow(tag, s[len(tag):], done)
}

// shows reports whether this is in a call that's only shown.
func (p *GlimmerParser) shows() bool {
	return p.nest.has(glimmerInvokeOpen)
}

// nextMessage reads the start of another message, which s has after an end tag or
// from its header. It returns how long that is, or 0 if it's only text.
func (p *GlimmerParser) nextMessage(s, tag string, done bool) (to string, n int, wait bool) {
	ended, header := tag != glimmerAssistant, s
	if ended {
		header = strings.TrimLeft(s[len(tag):], glimmerSpace)
	}
	to, n, partial := glimmerHeader(header, false)
	switch {
	case partial && !done:
		return "", 0, true
	case partial && ended:
		return "", len(s), false // the response ends here, or inside the header
	case n == 0:
		return "", 0, false
	case ended && p.to == "self":
		// Thinking often leaves code open, or writes half a call.
	case !ended && (p.to == "user" || !p.knows(to) || p.lines.inCode()), p.shows():
		// An answer comes last, so it has to end before another message.
		return "", 0, false
	default:
		if code, wait := p.inCode(s, done); code || wait {
			return "", 0, wait
		}
	}
	return to, len(s) - len(header) + n, false
}

func (p *GlimmerParser) startMessage(to string, headerLen int) {
	p.to = to
	p.lines, p.nest = glimmerLines{}, nil
	p.used += headerLen
}

func (p *GlimmerParser) endMessage() {
	if p.to == "self" && p.hasText && p.emitThinking {
		// Keep thinking as it is, so that it renders back to the same prompt.
		p.thinking.WriteString(p.space)
	}
	p.space, p.hasText = "", false
}

func (p *GlimmerParser) advance(text string, n int) {
	p.lines.write(text[p.pos:n])
	p.pos = n
}

// write returns the text up to pos. Like Meta's server, it trims content and
// separates one message from the next.
func (p *GlimmerParser) write(text string) {
	s := p.space + glimmerUnescape(text[:p.pos])
	p.used += p.pos
	p.pos = 0

	body := strings.TrimRight(s, glimmerSpace)
	p.space = s[len(body):]
	if body == "" || p.to == "self" && !p.emitThinking {
		return
	}
	out, had, sep := &p.content, &p.hasContent, "\n\n"
	if p.to == "self" {
		out, had, sep = &p.thinking, &p.hasThinking, "\n"
	}
	if !p.hasText {
		if p.to != "self" {
			body = strings.TrimLeft(body, glimmerSpace)
		}
		if *had {
			out.WriteString(sep)
		}
		p.hasText, *had = true, true
	}
	out.WriteString(body)
}

// canCall reports whether a call can start here: on its own line of a message
// that isn't thinking or for the user, outside a code block.
func (p *GlimmerParser) canCall() bool {
	return len(p.tools) > 0 && p.to != "self" && p.to != "user" && p.to != "commentary" &&
		!p.nest.has(glimmerCallsOpen) && p.lines.blank() && p.lines.fence == ""
}

// knows reports whether the model can write to to, or leave it out.
func (p *GlimmerParser) knows(to string) bool {
	_, tool := p.tools[p.toolName(to)]
	return tool || to == "" || to == "self" || to == "user" || to == "commentary" || to == "tool"
}

// inCode reports whether the tag at the start of s is in code. Inline code has to
// end on the same line, or the ` was only a character.
func (p *GlimmerParser) inCode(s string, done bool) (code, wait bool) {
	if !p.lines.inCode() {
		return false, false
	}
	if p.lines.nextFence() != "" {
		return true, false
	}
	const longest = 4096
	i := strings.IndexAny(s[:min(len(s), longest)], "`\n")
	return i >= 0 && s[i] == '`', i < 0 && len(s) < longest && !done
}

// The renderer puts a space in text such as <|eom|> or <\|eom\|>, so that it isn't
// read as a tag. The model copies that into files and answers.
var (
	glimmerEscaped     = regexp.MustCompile(`< ( *\\*\|[^\s<>]{1,64}\|>)`)
	glimmerPartEscaped = regexp.MustCompile(`^<(?: +\\*(?:\|[^\s<>]{0,64})?)?$`)
)

func glimmerUnescape(s string) string {
	return glimmerEscaped.ReplaceAllString(s, "<$1")
}

// glimmerHeader reads the header at the start of s and returns its length, or if
// more text could make it one. The first in a response can be just <|message|>.
func glimmerHeader(s string, first bool) (to string, n int, partial bool) {
	const longest = 256
	head, _, ok := strings.Cut(s[:min(len(s), longest)], glimmerMessageTag)
	field := strings.TrimLeft(strings.TrimPrefix(head, glimmerAssistant), glimmerSpace)
	to, addressed := strings.CutPrefix(field, "to=")
	addressed = addressed && !strings.ContainsAny(to, "<\n")
	switch {
	case ok && (addressed || field == "" && (first || head != "")):
		to, _, _ = strings.Cut(to, " constrain=")
		return strings.TrimSpace(to), len(head) + len(glimmerMessageTag), false
	case ok || len(s) > longest:
		return "", 0, false
	}
	if i := strings.LastIndexByte(field, '<'); i >= 0 && strings.HasPrefix(glimmerMessageTag, field[i:]) {
		field = field[:i]
		addressed = strings.HasPrefix(field, "to=") && !strings.ContainsAny(field, "<\n")
	}
	return "", 0, addressed || strings.HasPrefix("to=", field) || strings.HasPrefix(glimmerAssistant, s)
}

// glimmerTag returns the tag that s starts with, or whether to wait for one.
func glimmerTag(s string, done bool, tags ...string) (tag string, wait bool) {
	for _, tag := range tags {
		if strings.HasPrefix(s, tag) {
			return tag, false
		}
		if !done && strings.HasPrefix(tag, s) {
			return "", true
		}
	}
	return "", false
}

// glimmerLines follows the lines of a message and its Markdown code.
type glimmerLines struct {
	fence string // the open code block's first characters
	line  string // the start of the current line
	code  bool   // it has inline code that's open
	tick  bool   // its last character is a `
}

var glimmerFence = regexp.MustCompile("^ {0,3}(```+|~~~+)(.*)$")

func (l *glimmerLines) write(s string) {
	for {
		line, rest, ended := strings.Cut(s, "\n")
		l.line += line[:min(len(line), 256-len(l.line))]
		for i := range len(line) {
			tick := line[i] == '`'
			l.code = l.code != (tick && !l.tick)
			l.tick = tick
		}
		if !ended {
			return
		}
		*l = glimmerLines{fence: l.nextFence()}
		s = rest
	}
}

func (l *glimmerLines) inCode() bool {
	if fence := l.nextFence(); fence != "" || l.fence != "" {
		return fence != ""
	}
	return l.code
}

func (l *glimmerLines) blank() bool {
	return strings.Trim(l.line, glimmerSpace) == ""
}

// nextFence returns the fence that's open after the current line.
func (l *glimmerLines) nextFence() string {
	m := glimmerFence.FindStringSubmatch(l.line)
	switch {
	case m == nil:
	case l.fence == "":
		if m[1][0] == '~' || !strings.Contains(m[2], "`") {
			return m[1]
		}
	case strings.HasPrefix(m[1], l.fence) && strings.Trim(m[2], glimmerSpace) == "":
		return ""
	}
	return l.fence
}
