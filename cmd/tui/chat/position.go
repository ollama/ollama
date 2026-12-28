package chat

// position is where the live view is on the screen. The terminal scrolls by
// itself, so this counts rows and errs on the safe side: a row that may have
// scrolled away is never touched. After the window changes size it isn't known
// at all, until the terminal says where its cursor is.
type position struct {
	rows   int  // of the live view, as last drawn
	height int  // rows above the live view, since the start
	below  int  // rows from its start to the end of the screen, or more
	unsure bool // the window changed, and the terminal hasn't answered since
	onText bool // The cursor is still on what a redraw left of a line, above that.
	asked  bool // It's about to. Nothing is drawn until then, so what it says stays true.
}

// moved is for rows printed above the live view, or taken away.
func (p *position) moved(rows int) {
	p.height += rows
	p.below = max(1, p.below-rows) // The cursor takes one.
}

func (p *position) drawn(rows int) { p.rows, p.below = rows, max(p.below, rows) }

// lost is for when nothing above the live view can be touched, or nothing is there.
func (p *position) lost(screen int) { p.below = screen }
