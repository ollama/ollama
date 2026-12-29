package chat

import (
	"slices"

	"github.com/charmbracelet/x/ansi"
)

// A redraw goes up over lines above the live view, clears them and prints others. If the
// window changes before the terminal gets to that, those lines have wrapped again, so it
// clears too many rows or too few. That's why it only clears at first, and asks how big
// the window was and where the cursor started. From that it's known what's left of what
// was there, and the rest is printed. The terminal shows both at once. One that can't do
// that gets it all in one go.
type redraw struct {
	was  []string // the lines above the live view
	left []string // what's left of them, from the first one on
	cut  bool     // The last of those is only the start of a line.
	over int      // how many more rows have to go
	plan []string // the lines that should be there after
	undo func()   // makes the blocks remember what was there
}

// height is how many rows of the terminal some lines take.
func height(lines []string, width int) (rows int) {
	for _, line := range lines {
		rows += rowHeight(line, width)
	}
	return rows
}

// without takes away the last rows of some lines. It tells if the last line that's left
// lost some.
func without(lines []string, rows, width int) (left []string, cut bool) {
	left = slices.Clone(lines)
	for rows > 0 && len(left) > 0 {
		last := &left[len(left)-1]
		keep := rowHeight(*last, width) - rows
		if keep <= 0 {
			left, rows = left[:len(left)-1], -keep
			continue
		}
		for cells := keep * width; rowHeight(*last, width) > keep; cells-- {
			*last = ansi.Truncate(*last, cells, "")
		}
		return left, true
	}
	return left, false
}

// common is how many lines are the same at the start.
func common(a, b []string) (n int) {
	for n < min(len(a), len(b)) && a[n] == b[n] {
		n++
	}
	return n
}

// rest is what has to follow what's left to get to some lines, if nothing else has to go.
// The start of a line goes on.
func (r *redraw) rest(lines []string) (rest []string, half, ok bool) {
	same := common(r.left, lines)
	rest = slices.Clone(lines[same:])
	switch len(r.left) - same {
	case 0:
		return rest, false, true
	case 1:
		start := r.left[same]
		if cells := ansi.StringWidth(start); r.cut && len(rest) > 0 && ansi.Truncate(rest[0], cells, "") == start {
			rest[0] = ansi.TruncateLeft(rest[0], cells, "")
			return rest, true, true
		}
	}
	return nil, false, false
}

// above is everything above the live view that can still be drawn again.
func (m *transcript) above() (lines []string) {
	for _, b := range m.blocks[:m.done] {
		if lines = append(append(lines, b.away...), b.printed...); b.past {
			lines = nil
		}
	}
	return lines
}

// asPrinted returns what makes the blocks remember what's printed of them now.
func (m *transcript) asPrinted() func() {
	blocks, stale, faded, resized := slices.Clone(m.blocks[:m.done]), m.stale, m.faded, m.resized
	parts := make([]int, len(blocks))
	for i, b := range blocks {
		if b.part != nil {
			parts[i] = b.part.printed
		}
	}
	return func() {
		m.done = len(blocks)
		for i, was := range blocks { // What they are can have changed since.
			b := &m.blocks[i]
			b.printed, b.ends, b.away, b.cut, b.from = was.printed, was.ends, was.away, was.cut, was.from
		}
		for i, printed := range parts {
			if part := blocks[i].part; part != nil {
				// Rewrapping a thought can move some of the printed text back
				// into the live line. Take it back with the rows we're restoring.
				if part.thought && printed > len(part.text) {
					part.goOn(m.takeThought(printed - len(part.text)))
				}
				part.printed, part.end = printed, max(part.end, printed)
				if part == m.live.answer.part {
					m.live.answer.printed = part.end
				}
			}
		}
		// After a new size, it's drawn again once the window is still.
		m.stale, m.faded, m.resized = m.stale || stale && !resized, faded, resized
	}
}

// redrawn is for when the terminal has said how it was when a redraw got there. It returns
// the lines that have to follow, and if the first one goes on where the cursor is.
func (m *transcript) redrawn(at placeMsg) (lines []string, half bool) {
	r := m.redrawing
	m.redrawing = nil
	cleared := min(r.over, at.row)
	if at.column > 0 {
		cleared++ // What's left of a line was on the same row.
	}
	if cleared > 0 {
		r.left, r.cut = without(r.left, cleared, at.width)
	}
	lines, half, ok := r.rest(r.plan)
	if !ok || half && m.splits {
		m.broken, m.unsure = r, true
		return nil, false
	}
	return lines, half
}

// mend is for a redraw that didn't go as planned, once it's known where the live view is.
func (m *transcript) mend() {
	r, same := m.broken, common(m.broken.left, m.broken.plan)
	m.broken = nil
	if over := height(r.left[same:], m.size.columns); over <= m.room() {
		m.replace(over, r.plan[same:])
		m.steps[len(m.steps)-1].again = true
		if r.over = over; m.onText {
			r.over-- // The cursor's own row is cleared anyway.
		}
		m.redrawing = r
		return
	}
	// Some of that has scrolled away, so the rest of what was there has to follow it.
	r.undo()
	lines, half, _ := r.rest(r.was)
	if half && m.splits {
		m.halve(len(lines)-1, r.left[len(r.left)-1], lines[0])
	}
	m.replace(0, lines)
	last := &m.steps[len(m.steps)-1]
	last.on, last.half = true, half
}

// halve is for a line with so many others under it that is two in VS Code now.
func (m *transcript) halve(under int, start, rest string) {
	for i := m.done - 1; i >= 0; i-- {
		b := &m.blocks[i]
		for _, lines := range []*[]string{&b.printed, &b.away} {
			at := len(*lines) - 1 - under
			if under -= len(*lines); at < 0 {
				continue
			}
			if *lines = slices.Insert(slices.Clone(*lines), at, start); lines == &b.printed {
				b.ends = slices.Insert(slices.Clone(b.ends), at, b.ends[at])
			}
			(*lines)[at+1] = rest
			return
		}
	}
}
