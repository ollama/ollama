package parsers

import (
	"context"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type qwen35ParserState int

const (
	qwen35ParserStateCollectingThinking qwen35ParserState = iota
	qwen35ParserStateThinkingDoneEatingWhitespace
	qwen35ParserStateCollectingContent
)

const (
	qwen35ThinkingOpenTag  = "<think>"
	qwen35ThinkingCloseTag = "</think>"
	qwen35ToolCallOpenTag  = "<tool_call>"
)

// Qwen35Parser handles qwen3.5 reasoning extraction and delegates post-thinking
// content (including XML tool calls) to Qwen3CoderParser.
type Qwen35Parser struct {
	toolParser Qwen3CoderParser

	state  qwen35ParserState
	buffer strings.Builder
	// Some checkpoints may emit an explicit leading <think> even when the
	// prompt already opened thinking. Strip at most one such tag.
	allowLeadingThinkOpenTag bool
	trimLeadingThinkingSpace bool
	// closedThinkPrefill continues every final assistant turn as content: its
	// renderer closes the think block even when the turn has no content.
	closedThinkPrefill bool
	// thinkingInCodeSpan tracks whether the thinking text consumed so far sits
	// inside an unclosed backtick span (odd backtick parity). A think close
	// tag the model writes inside such a span is a quoted example of its own
	// marker, not the end of thinking (#20440).
	thinkingInCodeSpan bool
}

func (p *Qwen35Parser) HasToolSupport() bool {
	return true
}

func (p *Qwen35Parser) HasThinkingSupport() bool {
	return true
}

func (p *Qwen35Parser) ThinkingClose() []string {
	if p.state == qwen35ParserStateCollectingThinking {
		return []string{qwen35ThinkingCloseTag}
	}
	return nil
}

func (p *Qwen35Parser) PreservedTokens() []string {
	return []string{
		qwen35ThinkingOpenTag,
		qwen35ThinkingCloseTag,
		toolOpenTag,
		toolCloseTag,
	}
}

func (p *Qwen35Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.buffer.Reset()
	p.toolParser = Qwen3CoderParser{}
	p.toolParser.Init(tools, nil, nil)
	p.thinkingInCodeSpan = false

	thinkingEnabled := thinkValue != nil && thinkValue.Bool()
	if thinkValue == nil {
		thinkingEnabled = true
	}

	assistantPrefill := lastMessage != nil && lastMessage.Role == "assistant" && (lastMessage.Content != "" || p.closedThinkPrefill)
	if thinkingEnabled && !assistantPrefill {
		p.state = qwen35ParserStateCollectingThinking
		p.allowLeadingThinkOpenTag = true
		p.trimLeadingThinkingSpace = false
	} else {
		p.state = qwen35ParserStateCollectingContent
		p.allowLeadingThinkOpenTag = false
		p.trimLeadingThinkingSpace = false
	}

	return tools
}

type qwen35Event interface {
	isQwen35Event()
}

type qwen35EventContent struct {
	content string
}

func (qwen35EventContent) isQwen35Event() {}

type qwen35EventThinkingContent struct {
	content string
}

func (qwen35EventThinkingContent) isQwen35Event() {}

func (p *Qwen35Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	p.buffer.WriteString(s)
	events := p.parseEvents()

	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwen35EventContent:
			parsedContent, _, parsedCalls, err := p.toolParser.Add(event.content, done)
			if err != nil {
				slog.Warn("qwen3.5 tool call parsing failed", "error", err)
				return "", "", nil, err
			}
			contentSb.WriteString(parsedContent)
			calls = append(calls, parsedCalls...)
		case qwen35EventThinkingContent:
			thinkingSb.WriteString(event.content)
		}
	}

	return contentSb.String(), thinkingSb.String(), calls, nil
}

func (p *Qwen35Parser) parseEvents() []qwen35Event {
	var all []qwen35Event

	keepLooping := true
	for keepLooping {
		var events []qwen35Event
		events, keepLooping = p.eat()
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "qwen3.5 events parsed", "events", all, "state", p.state, "buffer", p.buffer.String())
	}

	return all
}

func (p *Qwen35Parser) splitAtTag(tag string, trimAfter bool) (string, string) {
	return splitAtTag(&p.buffer, tag, trimAfter)
}

// trackThinkingBackticks folds the backticks of consumed thinking text into
// the code-span parity so later close-tag occurrences can be classified.
func (p *Qwen35Parser) trackThinkingBackticks(s string) {
	if strings.Count(s, "`")%2 == 1 {
		p.thinkingInCodeSpan = !p.thinkingInCodeSpan
	}
}

func (p *Qwen35Parser) eatLeadingWhitespaceAndTransitionTo(nextState qwen35ParserState) ([]qwen35Event, bool) {
	trimmed := strings.TrimLeftFunc(p.buffer.String(), unicode.IsSpace)
	p.buffer.Reset()
	if trimmed == "" {
		return nil, false
	}
	p.state = nextState
	p.buffer.WriteString(trimmed)
	return nil, true
}

// maybeConsumeLeadingThinkOpenTag handles a single optional leading <think> tag.
// Returns (handled, shouldContinueParsingNow).
func (p *Qwen35Parser) maybeConsumeLeadingThinkOpenTag(acc string) (bool, bool) {
	if !p.allowLeadingThinkOpenTag {
		return false, false
	}

	trimmed := strings.TrimLeftFunc(acc, unicode.IsSpace)
	if strings.HasPrefix(trimmed, qwen35ThinkingOpenTag) {
		after := strings.TrimPrefix(trimmed, qwen35ThinkingOpenTag)
		after = strings.TrimLeftFunc(after, unicode.IsSpace)
		p.buffer.Reset()
		p.buffer.WriteString(after)
		p.allowLeadingThinkOpenTag = false
		p.trimLeadingThinkingSpace = after == ""
		if after == "" {
			return true, false
		}
		return true, true
	}

	if strings.HasPrefix(qwen35ThinkingOpenTag, trimmed) {
		return true, false
	}

	p.allowLeadingThinkOpenTag = false
	return false, false
}

func (p *Qwen35Parser) eat() ([]qwen35Event, bool) {
	var events []qwen35Event

	switch p.state {
	case qwen35ParserStateCollectingThinking:
		acc := p.buffer.String()

		if handled, continueNow := p.maybeConsumeLeadingThinkOpenTag(acc); handled {
			return events, continueNow
		}
		if p.trimLeadingThinkingSpace {
			acc = strings.TrimLeftFunc(acc, unicode.IsSpace)
			p.buffer.Reset()
			p.buffer.WriteString(acc)
			if acc == "" {
				return events, false
			}
			p.trimLeadingThinkingSpace = false
		}

		if idx := strings.Index(acc, qwen35ThinkingCloseTag); idx >= 0 {
			// Combined backtick parity: spans opened before this chunk plus
			// backticks in the unconsumed prefix up to the candidate tag.
			parity := 0
			if p.thinkingInCodeSpan {
				parity = 1
			}
			if (parity+strings.Count(acc[:idx], "`"))%2 == 1 {
				// The close tag sits inside a backtick-quoted span, so the model is
				// writing out its own marker as an example (e.g. ` IPL... please`)
				// rather than ending thinking (#20440). Pass it through as literal
				// thinking text and keep scanning for the real close tag.
				p.trackThinkingBackticks(acc[:idx])
				quoted := acc[:idx+len(qwen35ThinkingCloseTag)]
				p.buffer.Reset()
				p.buffer.WriteString(acc[idx+len(qwen35ThinkingCloseTag):])
				if len(quoted) > 0 {
					events = append(events, qwen35EventThinkingContent{content: quoted})
				}
				return events, true
			}

			thinking, remaining := p.splitAtTag(qwen35ThinkingCloseTag, true)
			if len(thinking) > 0 {
				events = append(events, qwen35EventThinkingContent{content: thinking})
			}
			if remaining == "" {
				p.state = qwen35ParserStateThinkingDoneEatingWhitespace
			} else {
				p.state = qwen35ParserStateCollectingContent
			}
			return events, true
		} else if overlapLen := max(overlap(acc, qwen35ThinkingCloseTag), overlap(acc, qwen35ToolCallOpenTag)); overlapLen > 0 {
			beforePartialTag := acc[:len(acc)-overlapLen]
			trailingWsLen := trailingWhitespaceLen(beforePartialTag)
			ambiguousStart := len(beforePartialTag) - trailingWsLen

			unambiguous := acc[:ambiguousStart]
			ambiguous := acc[ambiguousStart:]
			p.trackThinkingBackticks(unambiguous)
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, qwen35EventThinkingContent{content: unambiguous})
			}
			return events, false
		} else if idx := strings.Index(acc, qwen35ToolCallOpenTag); idx >= 0 {
			// qwen3.5:9b model forgets sometimes to use  czu tag before the  Na block starts
			// this condition ends the Think block and continues with the  Na when the tag
			// is found
			//
			// #20440: the thinking ends HERE — do not go back through the close
			// tag search. Re-entering the search with the inserted  czu would
			// classify the inserted tag itself against the backtick parity: with
			// an odd count the inserted tag reads as quoted thinking, the parity
			// never changes and every pass inserts another  czu (parseEvents
			// never returns). Thinking text carried over the parity keeps its
			// classification: whatever span it closed or opened is content of
			// the thinking, and a real close tag after the inserted one ends
			// nothing — the block already ended.
			//
			// Everything before the tag leaves the parity with the text itself
			// (fold it like any other thinking text); the tool markup starts a
			// fresh answer, where the tool parser owns backtick handling.
			p.trackThinkingBackticks(acc[:idx])
			thinking := strings.TrimRightFunc(acc[:idx], unicode.IsSpace)
			p.buffer.Reset()
			p.buffer.WriteString(qwen35ToolCallOpenTag + acc[idx+len(qwen35ToolCallOpenTag):])
			if len(thinking) > 0 {
				events = append(events, qwen35EventThinkingContent{content: thinking})
			}
			p.thinkingInCodeSpan = false
			p.state = qwen35ParserStateCollectingContent
			return events, true
		}

		whitespaceLen := trailingWhitespaceLen(acc)
		ambiguousStart := len(acc) - whitespaceLen
		unambiguous := acc[:ambiguousStart]
		ambiguous := acc[ambiguousStart:]
		p.trackThinkingBackticks(unambiguous)
		p.buffer.Reset()
		p.buffer.WriteString(ambiguous)
		if len(unambiguous) > 0 {
			events = append(events, qwen35EventThinkingContent{content: unambiguous})
		}
		return events, false

	case qwen35ParserStateThinkingDoneEatingWhitespace:
		return p.eatLeadingWhitespaceAndTransitionTo(qwen35ParserStateCollectingContent)

	case qwen35ParserStateCollectingContent:
		if p.buffer.Len() == 0 {
			return events, false
		}

		content := p.buffer.String()
		p.buffer.Reset()
		if len(content) > 0 {
			events = append(events, qwen35EventContent{content: content})
		}
		return events, false

	default:
		slog.Warn("qwen3.5 parser entered unknown state; resetting to content mode", "state", p.state)
		p.state = qwen35ParserStateCollectingContent
		return events, false
	}
}
