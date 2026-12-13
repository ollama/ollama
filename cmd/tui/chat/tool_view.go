package chat

import (
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/cmd/tui"
)

type toolViewer struct {
	calls  []chatEntry
	lines  []string
	offset int
}

func (m *chatModel) openToolView() tea.Cmd {
	t := &m.transcript
	v := &toolViewer{}
	for _, entry := range t.entries {
		switch entry.role {
		case "tool":
			v.calls = append(v.calls, entry)
		case "tool_group":
			v.calls = append(v.calls, entry.tools...)
		}
	}
	if active := t.live.tool; active != nil {
		v.calls = append(v.calls, chatEntry{detail: active.ToolName, args: active.Args, content: t.live.output, status: active.ToolStatus})
	}
	for _, call := range t.live.pending {
		if active := t.live.tool; active != nil && active.ToolCallID == call.ID {
			continue
		}
		v.calls = append(v.calls, chatEntry{detail: call.Function.Name, args: call.Function.Arguments.ToMap()})
	}
	fromHistory := t.history != nil
	t.history = nil
	if len(v.calls) == 0 {
		m.notice = "No tool output yet"
		if fromHistory {
			return leaveReader()
		}
		return nil
	}
	m.notice = ""
	t.toolView = v
	v.reflow(m.layout)
	v.offset = v.limit(m.layout)
	if fromHistory || t.live.overflow {
		return nil
	}
	return enterReader()
}

func (m *transcript) closeToolView() tea.Cmd {
	if m.toolView == nil {
		return nil
	}
	m.toolView = nil
	if m.live.overflow {
		return nil
	}
	return tea.Sequence(leaveReader(), m.commit(""))
}

func (v *toolViewer) reflow(l layout) {
	v.lines = nil
	for i, call := range v.calls {
		if i > 0 {
			v.lines = append(v.lines, "")
		}
		label := tui.TerminalText(toolInvocationLabel(call.detail, call.args))
		status := string(call.status)
		if status == "" {
			status = "pending"
		}
		v.lines = append(v.lines, styledRows(label+" · "+status, l.width, chatHeaderStyle)...)
		v.lines = append(v.lines, renderToolCallDetailLines(call, l.width)...)
		if content := tui.TerminalText(strings.TrimRight(call.content, "\n")); content != "" {
			if looksLikeUnifiedDiff(content) {
				v.lines = append(v.lines, splitRenderedBody(renderDiffForView(content, l.width))...)
			} else {
				v.lines = append(v.lines, styledRows(content, l.width, chatToolOutputStyle)...)
			}
		}
	}
	v.offset = min(v.offset, v.limit(l))
}

func (v *toolViewer) limit(l layout) int { return max(0, len(v.lines)-(l.height-2)) }

func (v *toolViewer) move(delta int, l layout) {
	v.offset = clamp(v.offset+delta, 0, v.limit(l))
}

func (v *toolViewer) view(l layout) string {
	rows := []string{chatHeaderStyle.Render("Tool output")}
	rows = append(rows, v.lines[v.offset:min(len(v.lines), v.offset+l.height-2)]...)
	rows = append(rows, chatMetaStyle.Render(ansi.Truncate("↑/↓ scroll   pgup/pgdn page   ctrl+o / esc close", l.width, "…")))
	return strings.Join(rows, "\n")
}

func (m *chatModel) toolViewKey(k tea.KeyMsg) tea.Cmd {
	v := m.transcript.toolView
	l := m.layout
	switch k.String() {
	case "esc", "ctrl+o", "ctrl+c":
		return m.transcript.closeToolView()
	case "up", "ctrl+p":
		v.move(-1, l)
	case "down", "ctrl+n":
		v.move(1, l)
	case "pgup":
		v.move(2-l.height, l)
	case "pgdown":
		v.move(l.height-2, l)
	case "home", "ctrl+home":
		v.offset = 0
	case "end", "ctrl+end":
		v.offset = v.limit(l)
	}
	return nil
}
