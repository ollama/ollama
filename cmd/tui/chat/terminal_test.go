package chat

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/charmbracelet/x/ansi"
)

// terminal is just enough of one to test the screen: a grid that wraps, scrolls
// into a history, and wraps its lines again when the window changes.
type terminal struct {
	width, height int
	rows          []termRow // the history, then the screen
	x, y          int       // y counts from the first row of the screen
	full          bool      // the cursor is past the last column
	noWrap        bool
	style         string
	saved         [2]int
	main          *terminal // under the full screen
	modes         map[string]bool
	stack         int // of kitty's keys, on this screen
	rest          string
	answers       string
	counts        bool // a cleared cell with a color is part of the line
	sticks        bool // a line that wrapped goes on in the next row until all of the row is cleared, as in tmux
	splits        bool // clearing the row it goes on in ends it too
	pulls         bool // rows come back from the history when the window grows
	anchors       bool // With a history, the last row stays the last one, even if it's empty. If that pushes the cursor off, it goes there, as in Terminal.
	pushed        bool // the row with the cursor went into the history

	// The cursor stays put when rows under it push the screen up, as in kitty. If it's on
	// one marked as a prompt, those don't wrap.
	kitty bool
	// Rows that wrap under the cursor move it, as in VS Code. The line it's in never wraps
	// again.
	xterm bool
}

type termCell struct {
	text, style string
	written     bool // It isn't cleared, which matters if it's a space.
}

const clearedCell = "+cleared"

// skipped is the last column of a row when a wide letter didn't fit in it. What was
// there stays, as in tmux.
const skipped = "skipped"

type termRow struct {
	cells  []termCell
	wraps  bool // into the next row
	prompt bool
}

func newTerminal(width, height int) *terminal {
	t := &terminal{width: width, height: height, modes: map[string]bool{"25": true}}
	for range height {
		t.rows = append(t.rows, t.blank())
	}
	return t
}

func (t *terminal) blank() termRow { return t.wide(t.width) }

func (t *terminal) wide(width int) termRow {
	row := termRow{cells: make([]termCell, width)}
	for i := range row.cells {
		row.cells[i].text = " "
	}
	return row
}

func (t *terminal) top() int { return len(t.rows) - t.height }

func (t *terminal) row(y int) *termRow { return &t.rows[t.top()+y] }

func (t *terminal) down() {
	if t.y < t.height-1 {
		t.y++
		return
	}
	t.rows = append(t.rows, t.blank())
	if t.main != nil {
		t.rows = t.rows[1:] // The full screen has no history.
	}
}

func (t *terminal) Write(p []byte) (int, error) {
	text := t.rest + string(p)
	t.rest = ""
	var state byte
	for text != "" {
		seq, width, n, next := ansi.DecodeSequence(text, state, nil)
		if next != ansi.NormalState {
			t.rest = text
			break
		}
		text, state = text[n:], next
		t.do(seq, width)
	}
	return len(p), nil
}

func (t *terminal) do(seq string, width int) {
	switch {
	case seq == "\n":
		t.down()
		t.full = false
		if t.xterm {
			t.rows[t.top()+t.y-1].wraps = false
		}
	case seq == "\r":
		t.x, t.full = 0, false
	case strings.HasPrefix(seq, "\x1b]133;A"):
		t.row(t.y).prompt = t.kitty
	case seq == "\t":
		t.x = min((t.x/8+1)*8, t.width-1)
	case seq == ansi.SaveCursor:
		t.saved = [2]int{t.x, t.y}
	case seq == ansi.RestoreCursor:
		t.x, t.y, t.full = t.saved[0], t.saved[1], false
	case strings.HasPrefix(seq, "\x1b["):
		last := seq[len(seq)-1]
		t.csi(seq[2:len(seq)-1], last)
	case width > 0:
		if t.x+width > t.width || t.full {
			if t.noWrap {
				t.x = t.width - width
			} else {
				if row := t.row(t.y); !t.full {
					row.cells[t.x].style = skipped
				}
				t.row(t.y).wraps = true
				t.x = 0
				t.down()
			}
		}
		row := t.row(t.y)
		row.cells[t.x] = termCell{seq, t.style, true}
		for i := 1; i < width; i++ {
			row.cells[t.x+i] = termCell{"", t.style, true}
		}
		t.x += width
		if t.full = t.x >= t.width; t.full {
			t.x = t.width - 1
		}
	}
}

// erase clears a row from a column on.
func (t *terminal) erase(y, from int) {
	row := t.row(y)
	for x := from; x < t.width; x++ {
		row.cells[x] = termCell{text: " "}
		if strings.Contains(t.style, "48;") || strings.Contains(t.style, "[7") {
			row.cells[x] = termCell{text: " ", style: t.style + clearedCell}
		}
	}
	if !t.xterm && (from == 0 || !t.sticks) {
		row.wraps = false
	}
	if before := t.top() + y - 1; (t.splits || t.xterm) && from == 0 && before >= 0 {
		t.rows[before].wraps = false
	}
}

func (t *terminal) csi(args string, final byte) {
	n, _ := strconv.Atoi(args)
	switch final {
	case 'm':
		if t.style += "[" + args; args == "" || args == "0" || args == "0;0" {
			t.style = ""
		}
		return
	case 'A':
		t.y = max(0, t.y-max(1, n))
	case 'B':
		t.y = min(t.height-1, t.y+max(1, n))
	case 'G':
		t.x = min(max(n, 1), t.width) - 1
	case 'H':
		row, column, _ := strings.Cut(args, ";")
		y, _ := strconv.Atoi(row)
		x, _ := strconv.Atoi(column)
		t.y, t.x = min(max(y, 1), t.height)-1, min(max(x, 1), t.width)-1
	case 'K':
		if n == 2 {
			t.erase(t.y, 0)
		} else {
			t.erase(t.y, t.x)
		}
		return
	case 'J':
		if t.main == nil && (n == 2 || t.x == 0 && t.y == 0) { // Like tmux.
			for range t.height {
				t.rows = append(t.rows, t.blank())
			}
			return
		}
		t.erase(t.y, t.x)
		for y := t.y + 1; y < t.height; y++ {
			t.erase(y, 0)
		}
		return
	case 'M':
		t.rows = append(slices.Delete(t.rows, t.top()+t.y, t.top()+t.y+1), t.blank())
	case 'n':
		t.answers += fmt.Sprintf("\x1b[%d;%dR", t.y+1, t.x+1)
		return
	case 't':
		if args == "18" {
			t.answers += fmt.Sprintf("\x1b[8;%d;%dt", t.height, t.width)
		}
		return
	case 'u':
		if args[0] == '>' {
			t.stack++
		} else if args[0] == '<' {
			t.stack--
		}
		return
	case 'h', 'l':
		for _, mode := range strings.Split(strings.TrimPrefix(args, "?"), ";") {
			t.mode(mode, final == 'h')
		}
		return
	default:
		return
	}
	t.full = false
}

func (t *terminal) mode(mode string, on bool) {
	switch mode {
	case "7":
		t.noWrap = !on
	case "1049":
		if on && t.main == nil {
			main := *t
			*t = *newTerminal(t.width, t.height)
			t.main, t.modes, t.answers = &main, main.modes, main.answers
		} else if !on && t.main != nil {
			answers := t.answers
			*t = *t.main
			t.answers = answers
		}
		return
	}
	t.modes[mode] = on
}

func (r termRow) text() string {
	var b strings.Builder
	for _, cell := range r.cells {
		b.WriteString(cell.text)
	}
	return b.String()
}

// held is what a row that wraps has of its line.
func (r termRow) held() []termCell {
	if last := len(r.cells) - 1; r.cells[last].style == skipped {
		return r.cells[:last]
	}
	return r.cells
}

// empty reports whether nothing is in a row. Color can count too.
func (r termRow) empty(color bool) bool {
	return !slices.ContainsFunc(r.cells, func(c termCell) bool { return c.written || strings.TrimSpace(c.text) != "" || color && c.style != "" })
}

// resize wraps the lines again, and keeps the cursor on the same letter.
func (t *terminal) resize(width, height int) {
	if width == t.width && height == t.height {
		return
	}
	if t.main != nil {
		t.main.resize(width, height)
		main, answers := t.main, t.answers
		*t = *newTerminal(width, height)
		t.main, t.modes, t.answers = main, main.modes, answers
		return
	}
	if t.xterm {
		t.resizeXterm(width, height)
		return
	}
	tmux := t.sticks && t.splits
	if tmux {
		// tmux changes the height before wrapping, keeping even empty rows.
		if height < t.height {
			t.rows = t.rows[:len(t.rows)-min(t.height-height, t.height-1-t.y)]
			t.y = min(t.y, height-1)
		} else {
			back := min(t.top(), height-t.height)
			t.y += back
			for range height - t.height - back {
				t.rows = append(t.rows, t.blank())
			}
		}
		t.height = height
	}
	cursor, x := t.top()+t.y, t.x
	var prompt []termRow
	if t.rows[cursor].prompt {
		prompt = slices.Clone(t.rows[cursor:])
		for i := cursor; i < len(t.rows); i++ {
			t.rows[i] = t.blank()
		}
		t.rows[cursor].cells[0].text = "prompt"
	}
	var rows []termRow
	at, end, start := 0, 0, 0
	for from := 0; from < len(t.rows); {
		var line []termCell
		marked := false
		to := from
		for {
			row := t.rows[to]
			marked = marked || row.prompt
			if to == cursor {
				at, end = len(rows), len(line)+x
			}
			line = append(line, row.held()...)
			if !row.wraps || to == len(t.rows)-1 {
				break
			}
			to++
		}
		for len(line) > 0 && (line[len(line)-1] == termCell{text: " "} || !t.counts && strings.HasSuffix(line[len(line)-1].style, clearedCell)) {
			line = line[:len(line)-1]
		}
		if top := len(t.rows) - t.height; top >= from && top <= to {
			start = len(rows)
		}
		wrapped := wrapCells(line, width)
		wrapped[0].prompt = marked
		mine := cursor >= from && cursor <= to
		if mine {
			at = len(rows)
			for _, row := range wrapped[:len(wrapped)-1] {
				if end < len(row.held()) {
					break
				}
				at, end = at+1, end-len(row.held())
			}
			at, x = at+end/width, end%width
		}
		rows = append(rows, wrapped...)
		for mine && len(rows) <= at {
			rows = append(rows, t.wide(width)) // It was past the end of the line.
		}
		from = to + 1
	}
	anchored := t.anchors && t.top() > 0
	t.width, t.height = width, height
	switch under := len(t.rows) - cursor; {
	case t.pulls && t.kitty: // It leaves as much room under the cursor as there was.
		start = max(0, min(start, at-(height-under)))
	case t.pulls:
		start = 0
	}
	// Empty rows under the cursor go first.
	for !anchored && !tmux && len(rows)-1 > at && len(rows) > start+height && rows[len(rows)-1].empty(t.counts) {
		rows = rows[:len(rows)-1]
	}
	for len(rows) < start+height {
		rows = append(rows, t.blank())
	}
	for len(rows) < height {
		rows = append(rows, t.blank())
	}
	t.rows, t.pushed = rows, at < len(rows)-height
	if t.y, t.x, t.full = max(0, at-t.top()), x, false; t.kitty && !t.pulls && t.top() > start {
		t.y = min(at-start, height-1)
	} else if anchored && t.pushed {
		t.y = height - 1
	}
	for i, row := range prompt[:min(len(prompt), height-t.y)] {
		row.cells = append(slices.Clone(row.cells), t.blank().cells...)[:width]
		t.rows[t.top()+t.y+i] = row
	}
	t.saved = [2]int{t.x, t.y}
}

// resizeXterm does what xterm.js does, step by step.
func (t *terminal) resizeXterm(width, height int) {
	rows, base, y := t.rows, t.top(), t.y
	for h := t.height; h < height; h++ {
		if base > 0 && len(rows) <= base+y+1 {
			base, y = base-1, y+1
		} else {
			rows = append(rows, t.blank())
		}
	}
	for h := t.height; h > height; h-- {
		if len(rows) > base+y+1 {
			rows = rows[:len(rows)-1]
			rows[len(rows)-1].wraps = false
		} else {
			base++
		}
	}
	y = min(y, height-1)
	from := t.width
	t.width = width
	for end := len(rows); end > 0; {
		start := end - 1
		for start > 0 && rows[start-1].wraps {
			start--
		}
		cursor := base + y
		if width == from || cursor >= start && cursor < end {
			for i := start; i < end; i++ {
				cells := append(slices.Clone(rows[i].cells), t.blank().cells...)
				rows[i].cells = cells[:width]
			}
			end = start
			continue
		}
		line := rowsOf(rows[start:end], width)
		added := len(line) - (end - start)
		rows = slices.Concat(rows[:start], line, rows[end:])
		for ; added > 0; added-- {
			if base == 0 && y < height-1 {
				y++
				rows = rows[:len(rows)-1]
				rows[len(rows)-1].wraps = false
			} else {
				base++
			}
		}
		for ; added < 0; added++ {
			if base == 0 {
				y = max(0, y-1)
				rows = append(rows, t.blank())
			} else {
				base--
			}
		}
		end = start
	}
	for len(rows) < base+height {
		rows = append(rows, t.blank())
	}
	t.rows, t.height, t.y, t.x, t.full = rows[:base+height], height, y, min(t.x, width-1), false
	t.saved = [2]int{t.x, t.y}
}

// rowsOf wraps a line again. Cleared cells at its end aren't part of it.
func rowsOf(old []termRow, width int) (rows []termRow) {
	var line []termCell
	for _, row := range old {
		line = append(line, row.held()...)
	}
	for len(line) > 0 && (line[len(line)-1] == termCell{text: " "} || strings.HasSuffix(line[len(line)-1].style, clearedCell)) {
		line = line[:len(line)-1]
	}
	return wrapCells(line, width)
}

func wrapCells(line []termCell, width int) (rows []termRow) {
	for first := true; first || len(line) > 0; first = false {
		row := termRow{cells: make([]termCell, 0, width)}
		for len(line) > 0 && len(row.cells) < width {
			if len(line) > 1 && line[1].text == "" && len(row.cells) == width-1 {
				row.cells = append(row.cells, termCell{text: " ", style: skipped})
				break
			}
			row.cells, line = append(row.cells, line[0]), line[1:]
		}
		row.wraps = len(line) > 0
		for len(row.cells) < width {
			row.cells = append(row.cells, termCell{text: " "})
		}
		rows = append(rows, row)
	}
	return rows
}

// text is the history and the screen, without the empty rows at the end.
func (t *terminal) text() []string {
	var out []string
	for _, row := range t.rows {
		line := row.text()
		if strings.TrimSpace(line) == "" {
			line = ""
		}
		out = append(out, strings.TrimRight(line, " "))
	}
	return trimBlank(out)
}

// looks is the same with colors.
func (t *terminal) looks() []string {
	var out []string
	for _, row := range t.rows {
		var b strings.Builder
		for _, cell := range row.cells {
			if cell.style != "" {
				b.WriteString("<" + strings.TrimSuffix(cell.style, clearedCell) + ">")
			}
			b.WriteString(cell.text)
		}
		out = append(out, strings.TrimRight(b.String(), " "))
	}
	for len(out) > 0 && out[len(out)-1] == "" {
		out = out[:len(out)-1]
	}
	return out
}

func firstDifference(a, b []string) int {
	for i := range max(len(a), len(b)) {
		if i >= len(a) || i >= len(b) || a[i] != b[i] {
			return i
		}
	}
	return -1
}

func around(rows []string, at int) string {
	from := max(0, at-3)
	return strings.Join(slices.Clone(rows[min(from, len(rows)):min(len(rows), at+4)]), "\n")
}
