package parsers

import (
	"log/slog"
	"strings"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

// Add folds the same ordered deltas as AddEvents for the legacy Parser API.
func (p *GlimmerParser) Add(s string, done bool) (content, thinking string, calls []api.ToolCall, err error) {
	events, err := p.AddEvents(s, done)
	var c, t strings.Builder
	for _, event := range events {
		c.WriteString(event.Content)
		t.WriteString(event.Thinking)
		calls = append(calls, event.ToolCalls...)
	}
	return c.String(), t.String(), calls, err
}

// AddEvents emits one data channel or one validated call per message, in
// source order. An inline done is a feed followed by a separate logical EOF.
// Callers must deliver any preceding deltas even when EOF reports an error.
func (p *GlimmerParser) AddEvents(s string, done bool) ([]api.Message, error) {
	if p.finished {
		return nil, nil
	}
	p.finished = done
	tools := len(p.tools) > 0
	var events []api.Message
	emit := func(thinking bool, text string) {
		if p.requestCut && !tools {
			return
		}
		if thinking {
			if p.show {
				if tools {
					p.emitted.WriteString(text)
				}
				events = append(events, api.Message{Thinking: text})
			}
		} else if !tools {
			if len(p.stops) > 0 {
				text = p.cutContent(text)
			}
			if text != "" {
				events = append(events, api.Message{Content: text})
			}
		}
	}
	feed := func(part string) {
		if p.buffered || part == "" {
			return
		}
		if !tools {
			p.frame.feed(part, false, emit)
		} else if p.show && !p.marker {
			p.feedToolPrefix(part, emit)
		}
	}
	if !p.started {
		p.started = true
		if err := p.PrepareTools(); err != nil {
			p.finished = true
			return nil, err
		}
		if tools || p.buffered {
			p.raw.WriteString(p.preamble)
		}
		feed(p.preamble)
	}
	if !p.cut {
		s = p.decode(s, done)
		combined := p.tail + s
		part, rest, stop := glimmerCutStop(combined, tools, false)
		p.cut, p.tail = stop, rest
		if tools || p.buffered {
			p.captureRaw(s, len(combined)-len(part))
		}
		feed(part)
	}
	if !done {
		return events, nil
	}
	if !p.cut || tools && p.requestCut {
		feed(p.tail)
	}
	p.tail = ""
	if !p.buffered && !p.marker && (!tools || p.show) {
		if p.hold != "" {
			p.frame.feed(p.hold, false, emit)
		}
		p.frame.feed("", true, emit)
	}
	if !tools && !p.buffered {
		if p.pendingContent != "" {
			events = append(events, api.Message{Content: p.pendingContent})
			p.pendingContent = ""
		}
		return events, nil
	}
	return p.finishTurn(events)
}

// A worker callback may end inside a Unicode code point. Do not let a
// partial character participate in whitespace or marker-prefix decisions.
func (p *GlimmerParser) decode(s string, done bool) string {
	s = p.runeTail + s
	p.runeTail = ""
	if !done {
		for i := len(s) - 1; i >= 0 && i >= len(s)-utf8.UTFMax; i-- {
			if utf8.RuneStart(s[i]) {
				if !utf8.FullRuneInString(s[i:]) {
					p.runeTail = s[i:]
					s = s[:i]
				}
				break
			}
		}
	}
	return s
}

// Only reasoning ahead of the first literal ATEM marker is safe to send
// before validation. Its possible prefix is five characters, not five bytes.
func (p *GlimmerParser) feedToolPrefix(part string, emit func(bool, string)) {
	const marker = "<atem:"
	lead := p.hold + part
	if i := strings.Index(lead, marker); i >= 0 {
		lead = lead[:i]
		p.marker = true
		p.hold = ""
	} else {
		cut := len(lead)
		for i := 1; i < len(marker) && cut > 0; i++ {
			_, w := utf8.DecodeLastRuneInString(lead[:cut])
			cut -= w
		}
		p.hold = lead[cut:]
		lead = lead[:cut]
	}
	if lead != "" {
		p.frame.feed(lead, false, emit)
	}
}

func (p *GlimmerParser) finishTurn(events []api.Message) ([]api.Message, error) {
	t := glimmerScanTurn(p.raw.String()[:p.rawEnd])
	var calls []api.ToolCall
	normal := t.raw
	if len(p.tools) > 0 {
		var err error
		normal, calls, p.incomplete, err = t.parse(p.tools, p.schemas, p.truncated())
		if err != nil {
			return events, err
		}
	}
	content, thinking := t.split()
	if normal != t.raw {
		content, _ = glimmerScanTurn(normal).split()
	}
	content, _, _ = glimmerCutStop(content, false, true)
	content = glimmerTrim(content)
	if p.show {
		if suffix, ok := strings.CutPrefix(thinking, p.emitted.String()); !ok {
			slog.Warn("Glimmer streamed reasoning differs from buffered extraction")
		} else if suffix != "" {
			events = append(events, api.Message{Thinking: suffix})
		}
	}
	if content != "" {
		events = append(events, api.Message{Content: content})
	}
	for i := range calls {
		events = append(events, api.Message{ToolCalls: calls[i : i+1 : i+1]})
	}
	return events, nil
}
