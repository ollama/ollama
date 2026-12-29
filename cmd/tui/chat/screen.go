package chat

import (
	"bytes"
	"io"
	"slices"
	"strings"

	"github.com/charmbracelet/x/ansi"
)

// screen owns the terminal. Finished text goes into the normal scrollback, and
// under it are the rows that still change.
//
// Between frames the cursor rests on the first live row. A narrower window wraps
// the rows under it, and that place stays right even if the window changed before
// a frame made for the old one arrives. Kitty and VS Code lose it when those rows
// wrap, so there they don't: see mark and join.
type screen struct {
	*frameWriter
	kitty, focus  bool             // what the terminal is asked for
	joins         bool             // the live rows are a single line, for VS Code
	wraps         bool             // the color of a band wraps like text, and every frame asks how wide the window is, for Ghostty
	tmux          bool             // adjusts the height before wrapping its rows
	reportsSize   bool             // reports a size with the cursor position
	track         bool             // confirm the size of a frame that could wrap again
	ask           func(place bool) // is called when a frame asks something: where the cursor is, or only that
	title         string           // of the tab
	raw           func()           // puts the line settings back
	width, height int

	waiting []step // for the next frame

	live    []string // the live rows on screen, until the next frame
	made    int      // the width of the window they were made for
	marked  bool     // the first one is, for kitty
	low     int      // how many rows they take at the end of the screen, if the cursor isn't on the first one
	under   int      // how many older ones are still under the cursor
	unknown bool     // what's under it isn't known
	page    []string // the rows on the full screen
	full    bool
	locate  bool // ask where the cursor is, after the next frame
	jumps   bool // the cursor does when the window gets shorter, as in Terminal
	look    bool // ask before the next frame
	moved   bool // the last frame wasn't as high as the one before, or it printed something
}

// A step comes before the live rows of a frame. It opens or closes the full
// screen, sends a sequence, or prints rows.
type step struct {
	page  int  // 1 opens the full screen, -1 closes it
	wheel bool // takes the mouse wheel there, but then text can't be selected

	mode string // a sequence that leaves the cursor where it is

	rows  []string // finished text
	over  int      // how many rows above the live ones it replaces
	again bool     // It draws them again, so it can be done in two halves.

	asks   bool // It asks where the cursor is, and nothing after it is drawn yet.
	redraw bool // Then it clears the rows it goes over, and the live ones.
	clear  bool // clears the screen first
	on     bool // The cursor is where they go on, and nothing is under it.
	half   bool // The first of them is the rest of a line.
}

const (
	// eraseBelow clears from the cursor's row down. The first row goes on its own:
	// tmux saves the whole screen in its history when it is erased from the top.
	eraseBelow = ansi.EraseEntireLine + eraseUnder
	eraseUnder = ansi.SaveCursor + "\x1b[B\r" + ansi.EraseScreenBelow + ansi.RestoreCursor
	eraseAll   = ansi.EraseEntireScreen + ansi.CursorHomePosition
	askSync    = "\x1b[?2026$p"      // Can it show several frames at once? Terminal prints the p.
	askSize    = "\x1b[18t"          // How big is the window?
	askPlace   = askSize + "\x1b[6n" // And where is the cursor?

	// mark tells kitty that a prompt starts here. When the window changes, it leaves
	// those rows to the program. Only deleting the row takes the mark off it.
	mark   = "\x1b]133;A;k=s\x1b\\"
	unmark = "\x1b[M"

	// join goes to the next row from the end of this one, like a line that wraps. VS Code
	// never wraps the line with the cursor again, however many rows it has. Clearing a row
	// from its start would take it out of the line.
	join     = ansi.SetAutoWrapMode + " " + ansi.EraseLineRight + "\r" + ansi.ResetAutoWrapMode
	joinLast = ansi.SetAutoWrapMode + " " + ansi.EraseScreenBelow + "\r" + ansi.ResetAutoWrapMode
)

// narrowest is the least wide window where nothing goes wrong when it changes.
const narrowest = 20

func newScreen(out io.Writer, width, height int, wake func()) *screen {
	return &screen{frameWriter: newFrameWriter(out, wake), width: width, height: height, ask: func(bool) {}}
}

// retry finishes a short write before making another frame. Rebuilding it
// would lose finished lines, and repeating the prefix would print them twice.
func (s *screen) retry() bool {
	if len(s.pending.bytes) > 0 {
		s.pending.retry = true
		s.write(s.pending)
		return true
	}
	if s.pending.bytes != nil {
		// An error after the last byte. Redraw the live rows before
		// counting a prompt as shown.
		s.lost()
		s.page = nil
		s.pending = frame{}
	}
	return false
}

// draw hands over a frame: what's waiting, then the live rows. Only call it when
// the screen is ready. It calls shown, if there is one, when they're on screen.
func (s *screen) draw(rows []string, shown func()) {
	if slices.ContainsFunc(s.waiting, func(step step) bool { return step.asks }) {
		shown = nil // The rows only come with the next frame.
	}
	if bytes := s.frame(rows); len(bytes) > 0 {
		s.write(frame{bytes: bytes, shown: shown, half: len(s.live) == 0})
	} else if shown != nil {
		shown()
	}
}

func (s *screen) do(steps ...step) { s.waiting = append(s.waiting, steps...) }

// keepPushed leaves the first live rows in place if the terminal wrapped them
// into scrollback. If the frame was clipped when it arrived, we can't count them.
func (s *screen) keepPushed(t *transcript, width, rows int) int {
	live := s.live
	if s.tmux {
		// tmux shortens the window first. Empty rows below the cursor
		// still count. A taller window gets rows from its history first. If
		// those can be from before the chat, there's no telling what was
		// pushed off, and a row that's there twice is better than one that's gone.
		more := rows - s.height
		if more > t.scroll {
			t.scroll = 0
			return 0
		}
		t.scroll -= max(0, more)
		n := clamp(t.below+min(0, more), 1, rows)
		if n > len(s.live) {
			s.live = append(s.live, make([]string, n-len(s.live))...)
		}
		s.live = s.live[:n]
	} else {
		for len(s.live) > 0 && s.live[len(s.live)-1] == "" {
			s.live = s.live[:len(s.live)-1]
		}
	}
	room := rows
	for i, row := range slices.Backward(s.live) {
		if room -= rowHeight(row, width); room >= 0 {
			continue
		}
		leave, rest := t.keep(live, i+1)
		if left := len(s.live); s.tmux && leave >= left {
			// The rows of a line stay together. Restore the ones
			// that tmux dropped below the cursor when the window shrank.
			s.do(step{mode: ansi.CursorDown(rows) + "\r\n"})
			if leave > left {
				s.do(step{rows: live[left:leave]})
			}
		}
		if len(rest) > 0 {
			s.do(step{rows: rest})
		}
		return leave
	}
	return 0
}

// resize is for when the window has changed. The first live rows can be left where they
// are.
func (s *screen) resize(width, rows, leave int) {
	if s.live = s.live[min(leave, len(s.live)):]; leave > 0 || s.low > 0 {
		s.low = height(s.live, width)
	}
	s.width, s.height, s.page = width, rows, nil
	s.lost()
}

// lost is for when something else wrote on the screen or the terminal wrapped it
// again. The next frame starts from empty rows.
func (s *screen) lost() { s.under, s.unknown = 0, true }

// top moves to the first live row.
func (s *screen) top(b *bytes.Buffer) {
	b.WriteByte('\r')
	if s.low > 0 {
		b.WriteString(ansi.CursorDown(s.height))
		up(b, s.low-1)
		s.low = 0
	}
}

func up(b *bytes.Buffer, rows int) {
	if rows > 0 {
		b.WriteString(ansi.CursorUp(rows))
	}
}

func (s *screen) clear(b *bytes.Buffer) {
	b.WriteString(eraseBelow)
	s.live, s.under, s.unknown = nil, 0, false
}

func (s *screen) frame(rows []string) []byte {
	var b bytes.Buffer
	s.moved = len(s.waiting) > 0 || len(rows) != len(s.live)
	if s.look && !s.full {
		s.ask(true)
		b.WriteString(askPlace)
	}
	for i, step := range s.waiting {
		switch {
		case step.page > 0:
			if len(s.live) > 0 {
				// Left there, they would wrap if the window gets narrower meanwhile, and
				// push the conversation up.
				s.top(&b)
				s.clear(&b)
			}
			b.WriteString(ansi.SetAltScreenSaveCursorMode + eraseAll)
			if step.wheel {
				b.WriteString(wheelOn)
			}
			if s.kitty { // It keeps the keys of each screen apart.
				b.WriteString(s.keys(true))
			}
			s.full, s.page = true, nil
		case step.page < 0:
			if s.kitty {
				b.WriteString(s.keys(false))
			}
			b.WriteString(wheelOff + ansi.ResetAltScreenSaveCursorMode)
			s.full = false
			s.lost()
		case step.mode != "":
			b.WriteString(step.mode)
		case step.asks:
			s.ask(true)
			if b.WriteString(askPlace); step.redraw {
				s.clearAbove(&b, step.over)
			}
			s.waiting = s.waiting[i+1:]
			return slices.Concat([]byte(ansi.SetSynchronizedOutputMode), b.Bytes()) // It shows with the next frame.
		default:
			s.print(&b, step)
		}
	}
	s.waiting = nil
	if s.full {
		s.drawPage(&b, rows)
	} else {
		s.drawLive(&b, rows)
	}
	if s.locate && !s.look && !s.full {
		s.ask(true)
		b.WriteString(askPlace)
		s.locate = false
	}
	s.look = false
	if b.Len() == 0 {
		return nil
	}
	return slices.Concat([]byte(ansi.SetSynchronizedOutputMode), b.Bytes(), []byte(ansi.ResetSynchronizedOutputMode))
}

func (s *screen) print(b *bytes.Buffer, step step) {
	if !step.on {
		s.top(b)
	}
	if s.marked {
		b.WriteString(unmark)
		s.marked = false
	}
	if step.clear {
		b.WriteString(eraseAll)
		s.live, s.under, s.unknown = nil, 0, false
	}
	up(b, step.over)
	clean := step.on
	if step.clear || step.over > 0 || s.unknown && !step.on {
		s.clear(b)
		clean = true
	} else if step.on && !step.half {
		b.WriteString(ansi.EraseEntireLine)
	}
	s.live, s.under = nil, max(s.under, len(s.live))
	for _, row := range step.rows {
		if !clean {
			// The window can be narrower by now, and the row would wrap over what's under it.
			// Clearing the rest of it afterwards isn't safe, it can hit the last letter.
			if more := rowHeight(row, min(s.width, narrowest)) - 1; more < s.height {
				b.WriteString(ansi.EraseEntireLine + ansi.SaveCursor + strings.Repeat(ansi.CUD1+ansi.EraseEntireLine, more) + ansi.RestoreCursor)
			} else {
				s.clear(b)
				clean = true
			}
		}
		b.WriteString(row + "\r\n")
		s.under = max(0, s.under-rowHeight(row, s.width))
	}
}

// clearAbove clears rows above the live ones, and those. If a line from above goes on
// where that starts, it stays one line: some terminals end it if the row is cleared from
// its start. VS Code has to, or it would cut the line when the window gets narrower.
func (s *screen) clearAbove(b *bytes.Buffer, over int) {
	s.top(b)
	if s.marked {
		b.WriteString(unmark)
		s.marked = false
	}
	up(b, over)
	if !s.joins {
		b.WriteString(" " + ansi.EraseLineRight + "\r" + eraseUnder)
		s.live, s.under, s.unknown = nil, 0, false
	} else {
		s.clear(b)
	}
}

// goOn prints the rest of a redraw, before anything newer.
func (s *screen) goOn(rows []string, half bool) {
	if len(rows) > 0 {
		s.waiting = slices.Insert(s.waiting, 0, step{rows: rows, on: true, half: half})
	}
}

func (s *screen) drawLive(b *bytes.Buffer, rows []string) {
	rows = slices.Clone(rows[max(0, len(rows)-s.height):]) // The cursor can't go back into the scrollback.
	if rows = trimRight(rows); len(rows) == 0 {
		s.print(b, step{})
		return
	}
	below := max(s.under, len(s.live))
	if s.unknown {
		s.top(b)
		s.clear(b)
		below = 0
	}
	if (s.joins || s.wraps) && !slices.Equal(rows, s.live) {
		s.live, below = nil, len(rows)+1 // So all of them are as wide as the window is now, and there are no others.
	}
	at, end := -1, len(rows)-1
	for i, row := range rows {
		if i < len(s.live) && s.live[i] == row && !(i == end && below > len(rows)) {
			continue
		}
		if at < 0 {
			s.top(b)
			b.WriteString(ansi.ResetAutoWrapMode) // The window can be narrower by now.
			at = 0
		}
		if s.joins {
			switch at = i; {
			case i == end && i == 0:
				b.WriteString(eraseBelow)
			case i == end:
				b.WriteString(joinLast)
			case i == 0:
				b.WriteString(ansi.EraseLineRight)
			default:
				b.WriteString(join)
			}
			if row = fit(row, s.width-1); i < end {
				row += "\x1b[9999G " // To the end of the row, whatever that is by now.
			}
			b.WriteString(row)
			continue
		}
		b.WriteString("\r" + strings.Repeat("\n", i-at))
		if at = i; i == end && below > len(rows) {
			b.WriteString(eraseBelow)
		}
		s.put(b, fit(row, s.width))
	}
	s.live, s.under = rows, 0
	if at < 0 {
		return
	}
	s.made = s.width
	b.WriteString("\r" + ansi.SetAutoWrapMode)
	up(b, at)
	if s.kitty {
		b.WriteString(mark)
		s.marked = true
	}
	if s.wraps || s.track {
		s.ask(false)
		b.WriteString(askSize)
	}
}

// fit is a live row as it is on screen.
func fit(row string, width int) string {
	return strings.TrimRight(ansi.Truncate(row, width, ""), " ")
}

func (s *screen) drawPage(b *bytes.Buffer, rows []string) {
	rows = rows[:min(len(rows), s.height)]
	for i := range max(len(rows), len(s.page)) {
		row := ""
		if i < len(rows) {
			row = rows[i]
		}
		if i >= len(s.page) || s.page[i] != row {
			b.WriteString(ansi.CursorPosition(1, i+1))
			s.put(b, ansi.Truncate(row, s.width, ""))
		}
	}
	s.page = rows
}

// put writes a row over what was there. A row that fills the line has to do it first, or it would erase its
// own last letter. A tab skips columns, and so does a wide letter that wraps, so
// those rows clear their place first too.
func (s *screen) put(b *bytes.Buffer, row string) {
	rows, column := rowSize(row, s.width)
	if rows > 1 {
		b.WriteString(eraseBelow)
	} else if strings.Contains(row, "\t") {
		b.WriteString(ansi.EraseLineRight)
	}
	if column >= s.width {
		row = ansi.EraseLineRight + strings.ReplaceAll(row, ansi.EraseLineRight, "")
	} else {
		row += ansi.EraseLineRight
	}
	b.WriteString(row)
}

// rowSize is how many rows of the terminal a line takes, and where it ends in
// the last one.
func rowSize(line string, width int) (rows, column int) {
	width = max(1, width)
	if column = ansi.StringWidth(line); column <= width && !strings.Contains(line, "\t") {
		return 1, column
	}
	rows, column = 1, 0
	var state byte
	for line != "" {
		_, cells, n, next := ansi.DecodeSequence(line, state, nil)
		if line[0] == '\t' {
			column = min((column/8+1)*8, width-1)
		} else if column += cells; column > width {
			rows, column = rows+1, cells
		}
		line, state = line[n:], next
	}
	return rows, column
}

// acquire takes the terminal, and release gives it back as it was, for good or
// for a program that needs it.
func (s *screen) acquire() error {
	raw, err := rawTerminal()
	if err != nil {
		return err
	}
	s.raw = raw
	s.begin()
	return nil
}

// begin starts to draw from where the cursor is.
func (s *screen) begin() {
	s.setOpen(true)
	s.lost()
	s.live, s.low, s.locate = nil, 0, true
	s.do(step{mode: s.modes(true)})
}

func (s *screen) release() {
	if !s.setOpen(false) {
		return
	}
	s.drain()
	s.look, s.locate = false, false // Something else would get the answer.
	tail := s.pending.bytes
	s.pending = frame{}
	frame := append(tail, s.frame(nil)...)
	if s.full {
		s.do(step{page: -1})
		frame = append(frame, s.frame(nil)...)
	}
	_, _ = s.out.Write(slices.Concat(frame, []byte(eraseBelow+s.modes(false))))
	s.raw()
}

// close is for when the program is done with the terminal.
func (s *screen) close() {
	s.release()
	close(s.frames)
}

// onPanic gives the terminal back before the program goes down. Defer it.
func (s *screen) onPanic() {
	if r := recover(); r != nil {
		if s != nil {
			s.release()
		}
		panic(r)
	}
}

func (s *screen) modes(on bool) string {
	pick := func(set, reset string) string {
		if on {
			return set
		}
		return reset
	}
	// Some terminals keep a stack of titles. In the others, an empty one brings back
	// their own.
	seq := pick("\x1b[22;0t\x1b]0;"+s.title+"\a", "\x1b]0;\a\x1b[23;0t")
	seq += pick(ansi.HideCursor, ansi.ShowCursor) + pick(ansi.SetBracketedPasteMode, ansi.ResetBracketedPasteMode)
	if s.focus {
		seq += pick(ansi.SetFocusEventMode+"\x1b[?2031h", "\x1b[?2031l"+ansi.ResetFocusEventMode) // And changes between dark and light.
	}
	return seq + s.keys(on)
}

// keys asks for the ones a terminal leaves out by default, such as shift+enter.
func (s *screen) keys(on bool) string {
	switch {
	case s.kitty && on:
		return ansi.PushKittyKeyboard(ansi.KittyDisambiguateEscapeCodes)
	case s.kitty:
		return ansi.PopKittyKeyboard(1)
	case !s.focus:
		return ""
	case on:
		return ansi.SetModifyOtherKeys1
	}
	return ansi.ResetModifyOtherKeys
}

const (
	wheelOn  = ansi.SetButtonEventMouseMode + ansi.SetSgrExtMouseMode
	wheelOff = ansi.ResetSgrExtMouseMode + ansi.ResetButtonEventMouseMode
)
