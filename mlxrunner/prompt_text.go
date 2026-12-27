package mlxrunner

import (
	"log/slog"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// promptText is a completion prompt and its segments, if any.
type promptText struct {
	text     string
	segments []tokenizer.Segment // nil: the prompt is tokenized whole
}

func newPromptText(prompt string, segments []llm.PromptSegment) promptText {
	p := promptText{text: prompt}
	if len(segments) == 0 {
		return p
	}
	p.segments = make([]tokenizer.Segment, len(segments))
	n := 0
	for i, s := range segments {
		if n+len(s.Text) > len(prompt) || prompt[n:n+len(s.Text)] != s.Text {
			slog.Warn("prompt segments do not match the prompt; tokenizing it whole")
			return promptText{text: prompt}
		}
		n += len(s.Text)
		p.segments[i] = tokenizer.Segment{Text: s.Text, Literal: s.Content}
		for _, id := range s.Tokens {
			p.segments[i].Tokens = append(p.segments[i].Tokens, int32(id))
		}
	}
	if n != len(prompt) {
		slog.Warn("prompt segments do not match the prompt; tokenizing it whole")
		return promptText{text: prompt}
	}
	return p
}

// encode tokenizes the prompt's bytes [start, end).
func (p promptText) encode(tok *tokenizer.Tokenizer, start, end int, addBOS bool) []int32 {
	if p.segments == nil {
		return tok.Encode(p.text[start:end], addBOS)
	}
	var clipped []tokenizer.Segment
	offset := 0
	for _, s := range p.segments {
		lo, hi := max(start, offset), min(end, offset+len(s.Text))
		if lo < hi {
			c := tokenizer.Segment{Text: s.Text[lo-offset : hi-offset], Literal: s.Literal}
			if lo == offset && hi == offset+len(s.Text) {
				c.Tokens = s.Tokens
			}
			clipped = append(clipped, c)
		}
		offset += len(s.Text)
	}
	return tok.EncodeSegments(clipped, addBOS)
}
