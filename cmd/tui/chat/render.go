package chat

import (
	"fmt"
	"strings"
)

type layout struct {
	width, height int // to draw in, which has a minimum
	columns, rows int // of the window itself, to count what's on screen
}

// Reserve the last column to avoid terminal auto-wrap at the right edge.
func newLayout(width, height int) layout {
	return layout{width: max(12, width-1), height: max(5, height), columns: width, rows: height}
}

func (l layout) contentRows(boxHeight int) int { return max(0, l.height-boxHeight-1) }

// frame is what's live on the screen now. It first moves what's finished above it.
func (m *chatModel) frame() []string {
	t := &m.transcript
	t.commit(m.state.WordWrap)
	t.print()
	t.reflow(m.state)
	rows := strings.Split(m.view(), "\n")
	if t.elsewhere() {
		return rows
	}
	above := []string{""} // Between the conversation and what's live.
	if m.overlay.picker == nil && m.overlay.approval == nil {
		above = t.live.above()
	}
	above = above[clamp(len(above)+len(rows)-t.size.rows, 0, len(above)):] // It can be more than there's room for.
	rows = append(above, rows...)
	if t.live.tall > 0 {
		t.live.tall += len(above)
	}
	if over := len(rows) - t.size.rows; over > 0 { // The slash menu can be too much for a small window.
		rows, t.live.tall = rows[over:], 0
	}
	t.drawn(len(rows))
	return rows
}

func (m *chatModel) view() string {
	l := m.layout
	m.transcript.live.tall = 0
	if picker := m.overlay.picker; picker != nil {
		list := picker.RenderCompactContent(max(2, min(9, l.height-6)))
		return list + "\n\n" + keys(l.width, "enter", "to choose", "esc", "to close")
	}
	if p := m.transcript.page; p != nil {
		return p.render(l)
	}
	approving := m.overlay.approval != nil
	running := m.turn != nil
	m.composer.hint = ""
	if m.turn == nil && len(m.sent) == 0 {
		m.composer.hint = "Send a message (/? for help)"
	}
	box := m.composer.box(l)
	available := l.contentRows(len(box) + 1)
	var lines []string
	switch {
	case approving:
		lines := hang(rowTexts(groupRows(m.transcript.live.explored, l.width-gutter, m.transcript.show, true)))
		card := m.overlay.approval.lines(l.width, l.height-1)
		if room := l.height - len(card) - 2; len(lines) > 0 && room > 0 {
			card = append(append(lines[max(0, len(lines)-room):], ""), card...)
		}
		return strings.Join(card, "\n")
	case m.transcript.history != nil:
		lines = m.transcript.visibleLines(l.width, available, nil)
	case running:
		page, controls := m.liveViewport(len(box))
		lines = m.transcript.visibleLines(l.width, page, m.step())
		if len(lines) == 0 && m.transcript.waiting && page > 1 {
			lines = []string{"", ""} // Where the reply starts, so the prompt doesn't move for it.
		} else if len(lines) > 0 && len(lines) < page && lines[len(lines)-1] != "" {
			lines = append(lines, "")
		}
		lines = append(lines, m.transcript.hold(len(lines), page)...)
		lines = append(lines, controls...)
	}
	lines = lines[max(0, len(lines)-available):]
	lines = append(lines, box...)
	if menu := m.composer.menuLines(m.state, l.width); len(menu) > 0 && m.transcript.history == nil {
		return strings.Join(append(lines, menu...), "\n")
	}
	if m.transcript.history != nil {
		return strings.Join(append(lines, keys(l.width, "ctrl+o", "output", "ctrl+t", "thinking", "esc", "close")), "\n")
	}
	return strings.Join(append(lines, m.footer(l.width)), "\n")
}

// Scrolling and rendering share the rows left above the live controls.
func (m *chatModel) liveViewport(boxHeight int) (int, []string) {
	l := m.layout
	available := l.contentRows(boxHeight + 1)
	controls := m.queuedRows(l.width)
	controls = controls[max(0, len(controls)-available):]
	return available - len(controls), controls
}

func contextLabel(tokens int) string {
	switch {
	case tokens >= 1<<20:
		return fmt.Sprintf("%.3gM", float64(tokens)/(1<<20))
	case tokens >= 1024:
		return fmt.Sprintf("%dK", tokens/1024)
	default:
		return fmt.Sprint(tokens)
	}
}
