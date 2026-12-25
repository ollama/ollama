package chat

import tea "github.com/charmbracelet/bubbletea"

type historyView struct {
	lines        []string
	rows, scroll int
}

func (h *historyView) limit() int { return max(0, len(h.lines)-h.rows) }

func (m *chatModel) layoutHistory() {
	h := m.transcript.history
	atTop := h.scroll > 0 && h.scroll == h.limit()
	m.transcript.wordWrap = m.state.WordWrap
	h.lines = m.transcript.all(m.layout.width)
	h.rows = m.layout.contentRows(len(m.composer.box(m.layout)))
	h.scroll = min(h.scroll, h.limit())
	if atTop {
		h.scroll = h.limit()
	}
}

func (m *transcript) historyKey(k tea.KeyMsg) tea.Cmd {
	h := m.history
	page := max(1, h.rows-1)
	limit := h.limit()
	switch k.String() {
	case "up", "ctrl+p":
		h.scroll = min(limit, h.scroll+1)
		return nil
	case "down", "ctrl+n":
		h.scroll = max(0, h.scroll-1)
		return nil
	case "pgup":
		h.scroll = min(limit, h.scroll+page)
		return nil
	case "pgdown":
		h.scroll = max(0, h.scroll-page)
		if h.scroll > 0 {
			return nil
		}
	case "home", "ctrl+home":
		h.scroll = limit
		return nil
	case "esc", "ctrl+c", "end", "ctrl+end":
	default:
		return nil
	}
	m.history = nil
	return tea.Sequence(leaveReader(), m.print())
}

// Only capture the wheel on the alternate screen. Normal scrollback and
// selection stay with the terminal while chatting.
func enterReader() tea.Cmd { return tea.Sequence(tea.EnterAltScreen, tea.EnableMouseCellMotion) }
func leaveReader() tea.Cmd { return tea.Sequence(tea.DisableMouse, tea.ExitAltScreen) }
