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
// the response does.
type GlimmerParser struct {
	tools        map[string]api.Tool
	emitThinking bool
	callIndex    int

	buf     strings.Builder
	used    int  // how much of buf has been returned
	pos     int  // how much of the text after used has been read
	started bool // the first header has been read

	to       string       // the current message's recipient
	lines    glimmerLines // the current line of a visible message
	wrappers int          // how many <atem:function_calls> are open
	inCall   bool         // the text after used starts with a tool call
	params   int          // how many of the call's parameters are open
	unsure   bool         // it's not clear where the call ends

	content, thinking strings.Builder
	calls             []api.ToolCall
	space             string // returned only if more text follows it
	hasText           bool   // the current message has text
	hasContent        bool   // some message had content
	hasThinking       bool   // some message had thinking
}

func (p *GlimmerParser) HasToolSupport() bool     { return true }
func (p *GlimmerParser) HasThinkingSupport() bool { return true }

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
	p.started = true
	p.startMessage(to, n)
	return true
}

func (p *GlimmerParser) readText(text string, done bool) bool {
	for {
		i := strings.IndexByte(text[p.pos:], '<')
		if i < 0 {
			p.advance(text, len(text))
			break
		}
		p.advance(text, p.pos+i)

		rest := text[p.pos:]
		tag, wait := glimmerTag(rest, done, glimmerEndMessageTag, glimmerEndTurnTag, glimmerCallsOpen, glimmerCallsClose, glimmerInvokeOpen)
		if wait || !done && glimmerPartEscaped.MatchString(rest) {
			break
		}
		after := strings.TrimLeft(rest[len(tag):], glimmerSpace)
		switch tag {
		case glimmerEndMessageTag, glimmerEndTurnTag:
			to, n, partial := glimmerHeader(after, false)
			if partial && !done {
				p.write(text)
				return false
			}
			if partial {
				n = len(after) // the response ends here, or inside the header
			}
			if partial || n > 0 && !p.quoting() {
				p.write(text)
				p.endMessage()
				p.startMessage(to, len(rest)-len(after)+n)
				return true
			}
		case glimmerCallsOpen, glimmerInvokeOpen:
			if p.canCall() {
				call := tag == glimmerInvokeOpen
				if !call {
					// By itself, the tag is only a mention of it.
					next, wait := glimmerTag(after, done, glimmerCallsOpen, glimmerInvokeOpen)
					if wait {
						p.write(text)
						return false
					}
					call = next != ""
				}
				if call {
					p.write(text)
					p.inCall, p.unsure, p.params = true, false, 0
					if tag == glimmerInvokeOpen {
						p.wrappers = 1
					}
					return true
				}
			} else if tag == glimmerCallsOpen {
				p.wrappers++
			}
		case glimmerCallsClose:
			p.wrappers = max(0, p.wrappers-1)
		}
		p.advance(text, p.pos+max(1, len(tag)))
	}
	p.write(text)
	return false
}

func (p *GlimmerParser) startMessage(to string, headerLen int) {
	p.to = to
	p.lines, p.wrappers = glimmerLines{}, 0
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
	if p.to != "self" {
		p.lines.write(text[p.pos:n])
	}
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
		p.wrappers == 0 && p.lines.blank() && p.lines.fence == ""
}

// quoting reports whether this is in a code block of an answer, which can show
// whole messages. Thinking and updates can leave a code block open.
func (p *GlimmerParser) quoting() bool {
	return p.to != "self" && p.to != "commentary" && p.lines.nextFence() != ""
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

// glimmerLines follows the lines of a message and its Markdown code blocks.
type glimmerLines struct {
	fence string // the open code block's first characters
	line  string // the start of the current line
}

var glimmerFence = regexp.MustCompile("^ {0,3}(```+|~~~+)(.*)$")

func (l *glimmerLines) write(s string) {
	for {
		line, rest, ended := strings.Cut(s, "\n")
		l.line += line[:min(len(line), 256-len(l.line))]
		if !ended {
			return
		}
		l.fence, l.line = l.nextFence(), ""
		s = rest
	}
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
