package chat

// position is where the live view is on the screen. The terminal scrolls by
// itself, so this counts rows and errs on the safe side: a row that may have
// scrolled away is never touched. After the window changes size it isn't known
// at all, until the terminal says where its cursor is.
type position struct {
	rows   int  // of the live view, as last drawn
	height int  // rows above the live view, since the start
	below  int  // rows from its start to the end of the screen, or more
	exact  bool // below is exact
	scroll int  // estimated rows that can come back when the window grows
	unsure bool // the window changed, and the terminal hasn't answered since
	onText bool // The cursor is still on what a redraw left of a line, above that.
	asked  bool // It's about to. Nothing is drawn until then, so what it says stays true.
}

// moved is for rows printed above the live view, or taken away.
func (p *position) moved(rows int) {
	p.height += rows
	p.scroll += max(0, rows-p.below+1)
	p.below = max(1, p.below-rows) // The cursor takes one.
}

func (p *position) drawn(rows int) {
	p.scroll += max(0, rows-p.below)
	p.rows, p.below = rows, max(p.below, rows)
}

// lost is for when nothing above the live view can be touched, or nothing is there.
func (p *position) lost(screen int) { p.below, p.exact = screen, false }

// look is for a new size in Terminal, which keeps the last row in place, even if it's empty.
// That can push off the row with the cursor, and then the cursor goes to the last row. So
// the next frame asks where it is first.
type look struct {
	rows  []string // from the cursor's row to the end of the screen, before the size changed
	above int      // how many were over those
	live  int      // how many of them weren't empty
	late  bool     // The last frame printed something. If that came too late, they aren't known.
}

// left is what stayed behind, if the cursor isn't on the first of those anymore.
func (l *look) left(at placeMsg) []string {
	if l.live < 2 || l.late || at.row < at.height-1 || height(l.rows, at.width) <= at.height {
		return nil // Better too much than too little.
	}
	rows, _ := without(l.rows, 1, at.width) // The last one is where it went on.
	return rows
}
