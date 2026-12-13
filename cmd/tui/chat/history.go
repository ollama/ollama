package chat

import tea "github.com/charmbracelet/bubbletea"

type historyView struct {
	lines  []string
	scroll int
}

// Keep native scrollback intact while browsing or expanding previous calls.
func (m *transcript) openHistory(key string, l layout, wrap bool) tea.Cmd {
	if len(m.entries) == 0 {
		return nil
	}
	m.history = &historyView{}
	m.wordWrap = wrap
	m.layoutHistory(l)
	switch key {
	case "pgup":
		m.history.scroll = min(max(0, len(m.history.lines)-l.height+4), max(1, l.height-5))
	case "ctrl+home":
		m.history.scroll = max(0, len(m.history.lines)-l.height+4)
	}
	return enterReader()
}

func (m *transcript) layoutHistory(l layout) {
	m.entries = groupCompletedToolEntries(m.entries)
	m.history.lines = m.transcriptLines(l.width)
}

func (m *transcript) historyKey(k tea.KeyMsg, l layout) tea.Cmd {
	page := max(1, l.height-5)
	limit := max(0, len(m.history.lines)-l.height+4)
	switch k.String() {
	case "up", "ctrl+p":
		m.history.scroll = min(limit, m.history.scroll+1)
		return nil
	case "down", "ctrl+n":
		m.history.scroll = max(0, m.history.scroll-1)
		return nil
	case "pgup":
		m.history.scroll = min(limit, m.history.scroll+page)
		return nil
	case "pgdown":
		m.history.scroll = max(0, m.history.scroll-page)
		if m.history.scroll > 0 {
			return nil
		}
	case "home", "ctrl+home":
		m.history.scroll = limit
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
