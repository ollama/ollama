package chat

import (
	"fmt"
	"strings"
)

type layout struct {
	width, height int
}

// Reserve the last column to avoid terminal auto-wrap at the right edge.
func newLayout(width, height int) layout {
	return layout{width: max(12, width-1), height: max(5, height)}
}

func (l layout) contentRows(boxHeight int) int { return max(0, l.height-boxHeight-1) }

func (m *chatModel) View() string {
	view := m.view()
	if !m.transcript.reading() && m.transcript.history == nil {
		// One blank row between the conversation and what's live, unless it's
		// the next step in a list.
		if !m.transcript.continuesList() {
			view = "\n" + view
		}
		m.transcript.viewRows = strings.Count(view, "\n") + 1
	}
	return inlineStart + view
}

func (m *chatModel) view() string {
	l := m.layout
	if picker := m.overlay.picker; picker != nil {
		list := picker.RenderCompactContent(max(2, min(9, l.height-6)))
		return list + "\n\n" + keys(l.width, "enter", "to choose", "esc", "to close")
	}
	if p := m.transcript.page; p != nil {
		return p.render(l)
	}
	approving := m.overlay.approval != nil
	running := m.turn != nil
	m.composer.first = m.turn == nil && len(m.transcript.blocks) <= 1
	m.composer.hint = ""
	if m.turn == nil && len(m.sent) == 0 {
		m.composer.hint = "Send a message (/? for help)"
	}
	box := m.composer.box(l)
	available := l.contentRows(len(box) + 1)
	var lines []string
	switch {
	case approving:
		lines := hang(groupRows(m.transcript.live.explored, l.width-gutter, m.transcript.show, true))
		card := m.overlay.approval.lines(l.width, l.height-1)
		if len(lines) > 0 && len(lines)+1+len(card) < l.height {
			card = append(append(lines, ""), card...)
		}
		return strings.Join(card, "\n")
	case m.transcript.history != nil:
		lines = m.transcript.visibleLines(l.width, available)
	case running:
		page, controls := m.liveViewport(len(box))
		lines = m.transcript.visibleLines(l.width, page)
		if len(lines) > 0 && len(lines) < page && lines[len(lines)-1] != "" {
			lines = append(lines, "")
		}
		lines = append(lines, controls...)
		// When words stop for a while, the status line fits in the blank row
		// above the prompt, so nothing moves.
		if live := &m.transcript.live; live.answering() && !live.talking() && l.height >= 16 {
			box[0] = hang([]string{m.statusLine(l.width - gutter)})[0]
		}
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
	if !m.transcript.live.answering() {
		status := append([]string{m.statusLine(l.width - gutter)}, m.transcript.outputTail(l.width-gutter)...)
		controls = append(append(hang(status), ""), controls...)
	}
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
