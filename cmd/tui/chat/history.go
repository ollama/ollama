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
	m.expanded = key == "ctrl+o"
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
	for i, e := range m.entries {
		if entryHasToolOutputMode(e) && e.expanded != m.expanded {
			m.entries[i].expanded = m.expanded
			m.markEntryDirty(i)
		}
	}
	m.history.lines = m.transcriptLines(l.width)
}

func (m *transcript) historyKey(k tea.KeyMsg, l layout) tea.Cmd {
	page := max(1, l.height-5)
	limit := max(0, len(m.history.lines)-l.height+4)
	switch k.String() {
	case "ctrl+o":
		if m.expanded {
			break
		}
		m.expanded = true
		m.layoutHistory(l)
		return nil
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
	m.expanded = false
	m.history = nil
	return leaveReader()
}

// Only capture the wheel on the alternate screen. Normal scrollback and
// selection stay with the terminal while chatting.
func enterReader() tea.Cmd { return tea.Sequence(tea.EnterAltScreen, tea.EnableMouseCellMotion) }
func leaveReader() tea.Cmd { return tea.Sequence(tea.DisableMouse, tea.ExitAltScreen) }

func (m *transcript) scrollWheel(delta int, l layout) {
	switch {
	case m.history != nil:
		m.history.scroll = clamp(m.history.scroll+delta, 0, max(0, len(m.history.lines)-l.height+4))
	case m.live.overflow:
		m.live.scroll = clamp(m.live.scroll+delta, 0, max(0, len(m.live.lines)-l.height+4))
	}
}

func (m *transcript) liveKey(key string, s State, l layout) tea.Cmd {
	page := max(1, l.height-4)
	limit := max(0, len(m.live.lines)-page)
	switch key {
	case "ctrl+o":
		m.expanded = !m.expanded
		return m.reflow(s, l)
	case "pgup":
		m.live.scroll = min(limit, m.live.scroll+page)
	case "pgdown":
		m.live.scroll = max(0, m.live.scroll-page)
	case "ctrl+home":
		m.live.scroll = limit
	case "ctrl+end":
		m.live.scroll = 0
	}
	return nil
}
