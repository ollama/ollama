package chat

import tea "github.com/charmbracelet/bubbletea"

type historyView struct {
	lines        []string
	rows, scroll int
}

func (h *historyView) limit() int { return max(0, len(h.lines)-h.rows) }

func (m *chatModel) openHistory(key string) tea.Cmd {
	if len(m.transcript.entries) == 0 {
		return nil
	}
	h := &historyView{}
	m.transcript.history = h
	m.transcript.entries = groupCompletedToolEntries(m.transcript.entries)
	m.layoutHistory()
	h.scroll = h.limit()
	if key == "pgup" {
		h.scroll = min(h.scroll, max(1, h.rows-1))
	}
	return enterReader()
}

func (m *chatModel) layoutHistory() {
	h := m.transcript.history
	atTop := h.scroll > 0 && h.scroll == h.limit()
	m.transcript.wordWrap = m.state.WordWrap
	h.lines = m.transcript.transcriptLines(m.layout.width)
	h.rows = m.layout.contentRows(len(m.composer.box(m.layout, false)))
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
	return leaveReader()
}

// Only capture the wheel on the alternate screen. Normal scrollback and
// selection stay with the terminal while chatting.
func enterReader() tea.Cmd { return tea.Sequence(tea.EnterAltScreen, tea.EnableMouseCellMotion) }
func leaveReader() tea.Cmd { return tea.Sequence(tea.DisableMouse, tea.ExitAltScreen) }

func (m *transcript) liveKey(key string, page int) {
	page = max(1, page)
	limit := max(0, len(m.live.lines)-page)
	m.live.scroll = min(limit, m.live.scroll)
	switch key {
	case "pgup":
		m.live.scroll = min(limit, m.live.scroll+page)
	case "pgdown":
		m.live.scroll = max(0, m.live.scroll-page)
	case "ctrl+home":
		m.live.scroll = limit
	case "ctrl+end":
		m.live.scroll = 0
	}
}
