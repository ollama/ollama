package chat

import (
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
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
		case "tool", "compaction_summary":
			v.calls = append(v.calls, entry)
		case "tool_group":
			v.calls = append(v.calls, entry.tools...)
		}
	}
	if active := t.live.tool; active != nil {
		v.calls = append(v.calls, chatEntry{
			detail: active.ToolName, args: active.Args, content: t.live.output,
			status: active.ToolStatus, approval: t.live.approvals[active.ToolCallID],
		})
	}
	for _, call := range t.live.pending {
		if active := t.live.tool; active != nil && active.ToolCallID == call.ID {
			continue
		}
		v.calls = append(v.calls, chatEntry{
			detail: call.Function.Name, args: call.Function.Arguments.ToMap(), approval: t.live.approvals[call.ID],
		})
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
	if fromHistory {
		return tea.DisableMouse
	}
	return t.enterReader()
}

func (v *toolViewer) reflow(l layout) {
	opening := v.lines == nil
	v.lines = nil
	for i, call := range v.calls {
		if i > 0 {
			v.lines = append(v.lines, "")
		}
		if opening && i == len(v.calls)-1 {
			v.offset = len(v.lines)
		}
		if call.role == "compaction_summary" {
			v.lines = append(v.lines, compactionHeading(call, l.width, false))
			if call.detail != "" {
				v.lines = append(v.lines, chatMetaStyle.Render(ansi.Truncate("    "+call.detail, l.width, "…")))
			}
			v.lines = append(v.lines, "")
			body := strings.ReplaceAll(call.content, "\t", "    ")
			v.lines = append(v.lines, indentLines(strings.Split(ansi.Hardwrap(body, l.width-4, true), "\n"), "    ")...)
			continue
		}
		status := string(call.status)
		if status == "" {
			status = "pending"
		}
		v.lines = append(v.lines, toolCallLines(call.detail, call.args, status, l.width)...)
		if lines := call.approval.lines(l.width); len(lines) > 0 {
			v.lines = append(v.lines, "")
			v.lines = append(v.lines, lines...)
			if call.status == agent.ToolStatusDenied {
				// The tool didn't run. Its result is the refusal sent back to the model.
				continue
			}
		}
		if content := tui.TerminalText(strings.TrimRight(call.content, "\n")); content != "" {
			v.lines = append(v.lines, "")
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
	rows = append(rows, chatMetaStyle.Render(ansi.Truncate("↑↓ scroll   pgup/pgdn page   ctrl+o/esc close", l.width, "…")))
	return strings.Join(rows, "\n")
}

func (m *chatModel) toolViewKey(k tea.KeyMsg) tea.Cmd {
	v := m.transcript.toolView
	l := m.layout
	switch k.String() {
	case "esc", "ctrl+o", "ctrl+c":
		return m.transcript.closeReader()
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
