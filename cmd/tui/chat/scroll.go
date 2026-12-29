package chat

import (
	"slices"
	"strings"
)

// rowAt is a row of a block, and where in the block's source it ends. If that's
// printed, so is everything up to there.
type rowAt struct {
	text string
	end  int
	open bool // More text could still change it.
}

// firstRows keeps every wrap of the last source line together. Printing
// even one of them moves the cursor in the source past that whole line.
func firstRows(rows []rowAt, limit int) []rowAt {
	n := min(len(rows), limit)
	for n > 0 && n < len(rows) && rows[n].end == rows[n-1].end {
		n++
	}
	return rows[:n]
}

// ahead is the end of rows that go with the one under them: empty ones, and the
// lines in a table.
const ahead = -1

func rowTexts(rows []rowAt) []string {
	texts := make([]string, len(rows))
	for i, row := range rows {
		texts[i] = row.text
	}
	return texts
}

func rowEnds(rows []rowAt) []int {
	ends := make([]int, len(rows))
	for i, row := range rows {
		ends[i] = row.end
	}
	return ends
}

// fixedRows is for rows that are the same at every width.
func fixedRows(rows []string) []rowAt {
	out := make([]rowAt, len(rows))
	for i, row := range rows {
		out[i] = rowAt{text: row, end: i + 1}
	}
	return out
}

// A block is one printed piece of the conversation. It keeps what it was made
// from, so it can be drawn again at another width.
type block struct {
	lay  func(width, from int) []rowAt // its rows after a place in its source, or nil if only the reader has it
	full func(width int) []string      // all of it, if the reader shows more

	step    bool        // sits together with others
	thought bool        // shows only if thinking does
	gap     gap         // above it
	past    bool        // above what the shell has written since
	stays   bool        // above live rows that were pushed off, so it can't be drawn again either
	gone    bool        // leaves the conversation when an earlier message is sent again
	cut     bool        // its top scrolled away before the window changed size
	from    int         // where in its source that ends
	away    []string    // what that was
	part    *answerPart // of an answer
	printed []string
	ends    []int // where in its source those rows end
}

func (b *block) render(width int) []rowAt {
	if b.lay == nil {
		return nil
	}
	return b.lay(width, b.from)
}

// gap is the space between a block and what's above it: one row, or more or fewer.
type gap int

const (
	oneRow gap = 0
	noRow  gap = -1 // it goes on right under it
)

func (g gap) rows() []string { return make([]string, g+1) }

// fits is how many rows of the screen the last lines of the block take. A line
// that is partly in the scrollback can't be replaced: the terminal would still
// join what's written there to the rest.
func (b *block) fits(room, width int) (lines, rows int) {
	for _, line := range slices.Backward(b.printed) {
		height := rowHeight(line, width)
		if rows+height > room {
			break
		}
		lines, rows = lines+1, rows+height
	}
	return lines, rows
}

func rowHeight(line string, width int) int {
	rows, _ := rowSize(line, width)
	return rows
}

// layOut renders one block with the empty rows above it.
func (m *transcript) layOut(i int) []string {
	b := &m.blocks[i]
	laid := b.render(m.size.text())
	if b.thought && !m.thinking {
		laid = nil
	}
	b.printed, b.ends = nil, nil
	if b.part != nil {
		b.part.printed = b.part.end
	}
	for b.cut && len(laid) > 0 && laid[0].end == ahead {
		laid = laid[1:] // It's still there, or it went away with what's above it.
	}
	if b.part != nil && b.part.start > 0 {
		laid = trimEmpty(laid)
	}
	if len(laid) == 0 {
		return nil
	}
	if !b.cut {
		laid = slices.Concat(slices.Repeat([]rowAt{emptyRow}, len(m.gapOver(i).rows())), laid)
	}
	b.printed, b.ends = b.paint(trimRight(rowTexts(laid))), rowEnds(laid)
	return b.printed
}

// gapOver is the space above a block. Steps sit together. What went on from something that
// isn't there anymore stands apart.
func (m *transcript) gapOver(i int) gap {
	b := &m.blocks[i]
	for _, before := range slices.Backward(m.blocks[:i]) {
		if !before.past && len(before.printed) > 0 {
			if b.step && before.step {
				return noRow
			}
			return b.gap
		}
	}
	if m.first {
		return noRow
	}
	if b.gap == noRow {
		return oneRow
	}
	return b.gap
}

// trimRight drops the spaces rows end with. Terminals disagree on whether to wrap
// those too.
func trimRight(rows []string) []string {
	for i, row := range rows {
		rows[i] = strings.TrimRight(row, " ")
	}
	return rows
}

func (m *transcript) add(b block) {
	if m.live.thought != nil {
		m.think() // Keep the rest of the line with its start, even during a redraw.
	}
	m.live.answer.part = nil // The rest of it gets a block of its own.
	m.blocks = append(m.blocks, b)
	m.live.apart = true
}

// take returns what the screen has to do before it draws the live view.
func (m *transcript) take() []step {
	steps := m.steps
	m.steps = nil
	return steps
}

// print puts finished blocks above the live view, for the next frame. On the
// full screen they wait.
func (m *transcript) print() {
	m.finishView(nil)
	if m.elsewhere() {
		return
	}
	if m.broken != nil {
		if m.unsure {
			return
		}
		if m.mend(); m.redrawing != nil {
			return
		}
	}
	rows := m.grow()
	if (m.faded || m.stale) && !m.half {
		if len(rows) > 0 {
			m.replace(0, rows)
		}
		m.redraw()
		return
	}
	for ; m.done < len(m.blocks); m.done++ {
		if !m.blocks[m.done].past {
			rows = append(rows, m.layOut(m.done)...)
		}
	}
	if len(rows) == 0 && !m.wipe {
		return
	}
	m.replace(0, rows)
	m.wipe = false
}

// replace prints rows over the last ones above the live view.
func (m *transcript) replace(over int, rows []string) {
	m.steps = append(m.steps, step{rows: rows, over: over, clear: m.wipe})
	if m.wipe {
		m.lost(m.size.rows)
	}
	m.moved(-over)
	for _, row := range rows {
		m.moved(rowHeight(row, m.size.columns))
	}
}

// clearScreen makes the next print start on an empty screen.
func (m *transcript) clearScreen() {
	m.lost(m.size.rows)
	m.wipe = true
}

// placed is for when the terminal said where its cursor is. What had to wait for
// that can be drawn again now.
func (m *transcript) placed(row int, onText bool) {
	if m.onText = onText; onText {
		row++
	}
	if !m.exact && m.size.rows-row <= m.rows {
		// The shell may already have filled the screen.
		m.scroll = m.size.rows
	}
	m.below, m.exact, m.unsure = m.size.rows-row, true, false
	m.stale = m.stale || (m.resized || m.leftovers()) && m.broken == nil
}

// leave is for rows that aren't part of the conversation. They go away once they're on the
// screen again.
func (m *transcript) leave(rows []string) {
	b := block{printed: rows, ends: make([]int, len(rows))}
	m.blocks = slices.Insert(m.blocks, m.done, b)
	m.done++
	m.live.answer.part = nil
}

func (m *transcript) leftovers() bool {
	return slices.ContainsFunc(m.blocks[:m.done], func(b block) bool { return b.lay == nil && len(b.printed) > 0 })
}

// room is how many rows above the live view can be drawn again. While the window
// changes size it's none: a terminal can be ahead of what it told.
func (m *transcript) room() int {
	if m.unsure {
		return 0
	}
	return max(0, m.size.rows-m.below)
}

// redraw replaces the blocks still on screen. Rows that already scrolled away
// belong to the terminal and stay as they were.
func (m *transcript) redraw() {
	room, resized := m.room(), m.resized
	m.stale, m.faded = false, false
	if room == 0 {
		for m.done > 0 && m.blocks[m.done-1].thought && !m.blocks[m.done-1].stays && len(m.blocks[m.done-1].printed) == 0 {
			m.done-- // Nothing is under it, so it can show again.
		}
		m.print() // The rest can wait for the terminal to say what's on screen.
		return
	}
	was, undo := m.above(), m.asPrinted()
	if m.resized = false; resized {
		m.live.held = false // The prompt can move up now.
	}
	up, from := 0, m.done
	for from > 0 && !m.blocks[from-1].past && !m.blocks[from-1].stays {
		b := &m.blocks[from-1]
		lines, rows := b.fits(room-up, m.size.columns)
		whole := lines == len(b.printed)
		if !whole && b.lay == nil { // The rest of it has to wait.
			b.printed, up = b.printed[:len(b.printed)-lines], up+rows
			break
		}
		if !whole {
			if rows = b.cutTop(len(b.printed)-lines, m.size.columns); rows == 0 {
				break
			}
		}
		up += rows
		from--
		if !whole || b.cut {
			break // What's over it is the rest of it.
		}
	}
	if resized && from < len(m.blocks) {
		m.unprint()
	}
	var rows []string
	for m.done = from; m.done < len(m.blocks); m.done++ {
		if !m.blocks[m.done].past {
			rows = append(rows, m.layOut(m.done)...)
		}
	}
	if up == 0 && len(rows) == 0 {
		return
	}
	if m.replace(up, rows); up > 0 {
		m.steps[len(m.steps)-1].again = true
		left, _ := without(was, up, m.size.columns)
		m.redrawing = &redraw{was: was, left: was, over: up, plan: append(left, rows...), undo: undo}
	}
}

// cutTop is for a block whose first lines scrolled away before the window changed
// size. It goes on after them, and tells how many rows on screen that replaces. The
// rest of something that's cut in two can't be laid out again, so it stays.
func (b *block) cutTop(lines, width int) (rows int) {
	from := b.from
	for _, end := range b.ends[:lines] {
		from = max(from, end)
	}
	for lines < len(b.ends) && b.ends[lines] <= from {
		lines++
	}
	if lines == len(b.ends) {
		return 0
	}
	b.away = slices.Concat(b.away, b.printed[:lines])
	b.cut, b.from = true, from
	return height(b.printed[lines:], width)
}

// give is for when another program gets the terminal, such as an editor.
func (m *transcript) give() {
	m.given = &placeMsg{row: -2, width: m.size.columns, height: m.size.rows}
	if m.exact {
		m.given.row = m.size.rows - m.below
	}
}

// takeBack is for when that's done, and the terminal has said where the cursor is. If it isn't
// where it was, the program has written something, and that stays.
func (m *transcript) takeBack(at placeMsg) {
	if at.width == 0 { // Not every terminal tells.
		at.width, at.height = m.size.columns, m.size.rows
	}
	if at != *m.given {
		m.leftScreen()
	}
	m.given = nil
	if at.row < 0 {
		m.lost(m.size.rows)
		return
	}
	if at.column > 0 { // Its last line has no end.
		m.steps = append(m.steps, step{mode: "\r\n"})
		at.row = min(at.row+1, m.size.rows-1)
	}
	m.placed(at.row, false)
}

// leftScreen is for when the shell has written below the conversation, so it
// can't be redrawn in place any more.
func (m *transcript) leftScreen() {
	for i := range m.blocks[:m.done] {
		m.blocks[i].past = true
	}
}
