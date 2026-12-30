package chat

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"github.com/charmbracelet/x/ansi"
)

type layout struct {
	width, height int // to draw in, which has a minimum
	columns, rows int // of the window itself, to count what's on screen
	widest        int // how many columns text uses at most, or 0 for the default
}

// Reserve the last column to avoid terminal auto-wrap at the right edge.
func newLayout(width, height int) layout {
	return layout{width: max(12, width-1), height: max(5, height), columns: width, rows: height}
}

// text is how wide words get.
func (l layout) text() int { return min(l.width, cmp.Or(l.widest, defaultWidth)) }

func (l layout) contentRows(boxHeight int) int { return max(0, l.height-boxHeight-1) }

// frame is what's live on the screen now. It first moves what's finished above it.
func (m *chatModel) frame() []string {
	t := &m.transcript
	t.finishView(m.sent)
	t.commitThoughts()
	t.commit(m.state.WordWrap)
	t.print()
	t.reflow()
	if t.reader != nil {
		t.layOutReader(m.layout)
	}
	rows := strings.Split(m.view(), "\n")
	if t.elsewhere() {
		return rows
	}
	above := t.aboveLive() // Between the conversation and what's live.
	if m.overlay.picker != nil || m.overlay.approval != nil {
		above = []string{""}
	}
	above = above[clamp(len(above)+len(rows)-t.size.rows, 0, len(above)):] // It can be more than there's room for.
	rows = append(above, rows...)
	t.live.top = len(above)
	if over := len(rows) - t.size.rows; over > 0 {
		rows, t.live.tall = rows[over:], 0
	}
	t.drawn(len(rows))
	return rows
}

func (m *chatModel) view() string {
	l, t := m.layout, &m.transcript
	t.live.tall = 0
	switch {
	case m.overlay.picker != nil:
		list := m.overlay.picker.RenderCompactContent(max(2, min(9, l.height-6)))
		return list + "\n\n" + keys("Enter", "to choose", "Esc", "to close")
	case t.page != nil:
		return t.page.render(l)
	case m.overlay.approval != nil:
		return strings.Join(m.overlay.approval.lines(min(l.text(), l.columns), l.rows), "\n")
	case t.reader != nil:
		return t.reader.render(l)
	}
	m.composer.hint = ""
	if m.turn == nil && len(m.sent) == 0 {
		m.composer.hint = "Send a message (/? for help)"
	}
	box := append(m.composer.box(l), "")
	menu := m.composer.menuLines(m.state, l.width, l.rows-len(box))
	var lines, next []string
	page := l.contentRows(len(box) + max(1, len(menu)))
	if m.turn != nil {
		next = m.queuedRows(l.text())
		next = next[max(0, len(next)-page):]
		page -= len(next)
		wait := ""
		if text := m.waiting(); text != "" {
			wait = gray.Render(ansi.Truncate(text, l.text(), "…"))
		}
		if lines = t.visibleLines(wait, page); len(lines) > 0 && len(lines) < page && lines[len(lines)-1] != "" {
			lines = append(lines, "")
		}
	}
	lines = slices.Concat(lines, t.hold(len(lines), page), next)
	lines = append(lines, box...)
	if len(menu) > 0 {
		return strings.Join(append(lines, menu...), "\n")
	}
	return strings.Join(append(lines, m.footer(l.width)), "\n")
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
