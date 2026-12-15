package mlxrunner

import (
	"strings"

	"github.com/ollama/ollama/internal/gbnf"
)

// gemmaGrammarCursor identifies the ordinary-text positions whose token
// masks can be reused. It is only used with the exact Gemma tool grammar.
type gemmaGrammarCursor struct {
	closing string
	pending string
}

func newGemmaGrammarCursor(thinking bool) *gemmaGrammarCursor {
	cursor := &gemmaGrammarCursor{}
	if thinking {
		cursor.closing = gbnf.GemmaThoughtClose
	}
	return cursor
}

func (c gemmaGrammarCursor) outside() bool {
	return c.closing == "" && c.pending == ""
}

func (c *gemmaGrammarCursor) accept(piece string) {
	text := c.pending + piece
	c.pending = ""
	for text != "" {
		first, second, excluded := gbnf.GemmaToolTrigger, gbnf.GemmaThoughtOpen, gbnf.GemmaThoughtClose
		if c.closing != "" {
			first, second, excluded = c.closing, "", ""
		}
		at, marker := strings.Index(text, first), first
		if second != "" {
			if other := strings.Index(text, second); other >= 0 && (at < 0 || other < at) {
				at, marker = other, second
			}
		}
		if at < 0 {
			n := partialStopLen(text, []string{first, second, excluded})
			c.pending = strings.Clone(text[len(text)-n:])
			return
		}
		switch marker {
		case gbnf.GemmaThoughtOpen:
			c.closing = gbnf.GemmaThoughtClose
		case gbnf.GemmaToolTrigger:
			c.closing = gbnf.GemmaToolClose
		default:
			c.closing = ""
		}
		text = text[at+len(marker):]
	}
}
