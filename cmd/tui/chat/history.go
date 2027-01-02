package chat

import (
	"math"
	"slices"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
)

// reader is the whole conversation on the full screen, with all output and thinking. It
// follows along while an answer is written.
type reader struct {
	done   []string // rows of the blocks that can't change anymore
	blocks int      // how many those are
	width  int
	lines  []string // all rows
	rows   int      // how many fit
	scroll int      // rows from the end
}

// again is for when what it has already laid out has changed.
func (r *reader) again() {
	if r != nil {
		r.width = 0
	}
}

func (r *reader) limit() int { return max(0, len(r.lines)-r.rows) }

func (m *transcript) openReader() {
	m.reader = &reader{}
	m.steps = append(m.steps, step{page: 1, wheel: true})
}

func (m *transcript) closeReader() {
	if m.reader != nil {
		m.reader = nil
		m.steps = append(m.steps, step{page: -1})
	}
}

// layOutReader catches up with the conversation. Only what's new is laid out.
func (m *transcript) layOutReader(l layout) {
	r, before := m.reader, 0
	if r.width != l.width || r.blocks > len(m.blocks) {
		r.done, r.blocks, r.width = nil, 0, l.width
	} else {
		before = len(r.lines)
	}
	for ; r.blocks < len(m.blocks) && !m.unfinished(m.blocks[r.blocks]); r.blocks++ {
		r.done = appendWhole(r.done, m.blocks[r.blocks], l)
	}
	r.lines = slices.Clone(r.done)
	for _, b := range m.blocks[r.blocks:] {
		r.lines = appendWhole(r.lines, b, l)
	}
	now := block{full: func(width int) []string { return m.now(width) }}
	if m.live.thinking.Len() > 0 {
		now.gap = m.aboveThought()
	} else if m.live.answer.part != nil {
		now.gap = noRow
	}
	r.lines = appendWhole(r.lines, now, l)
	r.rows = max(1, l.height-2)
	if r.scroll > 0 && before > 0 { // The same rows stay in sight.
		r.scroll += len(r.lines) - before
	}
	r.scroll = clamp(r.scroll, 0, r.limit())
}

// unfinished reports whether more of a printed block is still being written.
func (m *transcript) unfinished(b block) bool {
	return b.part != nil && (b.part == m.live.answer.part || b.part == m.live.thought)
}

// now is what isn't finished yet.
func (m *transcript) now(width int) (rows []string) {
	live := &m.live
	rows = rowTexts(m.liveThought(width))
	if live.answer.all.Len() > 0 {
		if len(rows) > 0 {
			rows = append(rows, "")
		}
		rows = append(rows, rowTexts(live.answer.rows(width, math.MaxInt))...)
	}
	if live.running != nil {
		step := *live.running
		step.content = live.output
		rows = append(rows, fullStep(newChatEntry(step), width)...)
	}
	return rows
}

func appendWhole(rows []string, b block, l layout) []string {
	b.from = 0
	lines := rowTexts(b.render(l.text()))
	if b.full != nil {
		lines = b.full(l.text())
	}
	if len(lines) > 0 && len(rows) > 0 {
		rows = append(rows, b.gap.rows()...)
	}
	for _, line := range b.paint(lines) {
		rows = append(rows, wrapHighlightedMarkdownCode(line, l.width)...)
	}
	return rows
}

func (r *reader) render(l layout) string {
	end := len(r.lines) - r.scroll
	rows := slices.Clone(r.lines[max(0, end-r.rows):end])
	for len(rows) < r.rows {
		rows = append(rows, "")
	}
	return strings.Join(append(rows, "", keys("Full", "conversation", "Ctrl+O", "to go back")), "\n")
}

func (m *transcript) readerKey(k tea.KeyMsg) {
	r := m.reader
	page := max(1, r.rows-1)
	switch keyName(k) {
	case "up", "ctrl+p":
		r.scroll++
	case "down", "ctrl+n":
		r.scroll--
	case "pgup":
		r.scroll += page
	case "pgdown":
		r.scroll -= page
	case "home", "ctrl+home":
		r.scroll = r.limit()
	case "end", "ctrl+end":
		r.scroll = 0
	case "ctrl+o", "esc", "q", "ctrl+c":
		m.closeReader()
		return
	}
	r.scroll = clamp(r.scroll, 0, r.limit())
}
