package chat

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestToolViewerOpensAtFullCallBeforeLongOutput(t *testing.T) {
	m := chatModel{layout: newLayout(42, 13), turn: testTurn(t)}
	command := "printf '" + strings.Repeat("a", 32) + "    " + strings.Repeat("b", 65) + " THE-END'"
	args := map[string]any{"command": command, "timeout": 30}
	m.Update(agent.Event{Payload: &agent.ToolFinished{
		ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: args,
		Content: strings.Repeat("output\n", 80) + "final result",
	}})
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	view := strings.ReplaceAll(stripChatANSI(m.View()), "\n", "")
	if !strings.Contains(view, "$ "+command) || !strings.Contains(view, "timeout: 30") || strings.Count(view, "printf") != 1 {
		t.Fatalf("expected the whole call once above its output, got %q", view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnd})
	if !strings.Contains(m.View(), "final result") {
		t.Fatal("cannot reach the end of tool output")
	}
}

func TestApprovalPagesPreserveCommandAndExtraArguments(t *testing.T) {
	m := chatModel{layout: newLayout(29, 12), turn: testTurn(t)}
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	command := "printf '" + strings.Repeat("abc  def ", 20) + "END'"
	msg.req.AddToolCall("shell", "bash", "scope", map[string]any{"command": command, "timeout": 45})
	m.Update(msg)
	view := func() string {
		text := stripChatANSI(m.View())
		for _, row := range strings.Split(text, "\n") {
			if lipgloss.Width(row) > m.layout.width {
				t.Fatalf("clipped approval row %q", row)
			}
		}
		return text
	}
	if first := view(); !strings.Contains(first, "$ printf") || !strings.Contains(first, "pgup/pgdn") {
		t.Fatal(first)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnd})
	if last := view(); !strings.Contains(last, "END'") || !strings.Contains(last, "timeout: 45") || !strings.Contains(last, "› 1. Approve once") {
		t.Fatal(last)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyHome})
	if !strings.Contains(view(), "$ printf") || len(msg.answer) != 0 {
		t.Fatal("navigation should return to the beginning without approving")
	}
}

func TestToolViewerDoesNotChangeThinking(t *testing.T) {
	for _, hide := range []bool{false, true} {
		m := chatModel{turn: testTurn(t), state: State{Preferences: Preferences{HideThinking: hide}}, layout: newLayout(96, 19)}
		m.composer.insertInputRunes([]rune("keep my draft"))
		m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "reasoning prefix"}})
		m.Update(agent.Event{Payload: &agent.MessageDelta{Content: strings.Repeat("answer row\n", 69) + "answer tail"}})
		m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
		if !strings.Contains(m.View(), "No tool output yet") || m.transcript.toolView != nil || m.state.HideThinking != hide {
			t.Fatal("empty tool viewer affected the chat")
		}
		m.Update(tea.KeyMsg{Type: tea.KeyCtrlHome})
		if view := stripChatANSI(m.View()); strings.Contains(view, "reasoning prefix") == hide || !strings.Contains(view, "│ keep my draft") {
			t.Fatalf("scope of Ctrl+O changed thinking or clipped the live viewport: %s", view)
		}
	}
}

func TestToolSnapshotAcrossTurnAndHistory(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(96, 19)}
	m.composer.insertInputRunes([]rune("keep my draft"))
	m.transcript.entries = []chatEntry{{role: "thinking", content: "private history"}, {role: "assistant", content: "only in chat"}}
	m.Update(agent.Event{Payload: &agent.ToolStarted{ToolCallID: "a", ToolName: "read", ToolStatus: agent.ToolStatusRunning, Args: map[string]any{"path": "main.go", "offset": 12}}})
	m.Update(agent.Event{Payload: &agent.ToolOutput{ToolCallID: "a", Content: "first output"}})
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	frame := m.View()
	if !strings.Contains(frame, "first output") || !strings.Contains(frame, "offset: 12") || strings.Contains(frame, "only in chat") || strings.Contains(frame, "private history") {
		t.Fatalf("bad snapshot: %s", frame)
	}
	m.Update(agent.Event{Payload: &agent.ToolOutput{ToolCallID: "a", Content: "more output"}})
	m.Update(agent.Event{Payload: &agent.ToolFinished{ToolCallID: "a", ToolName: "read", Content: "final output", ToolStatus: agent.ToolStatusDone}})
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "latest answer"}})
	m.Update(doneMsg{})
	if m.View() != frame || m.transcript.lastAnswer != "latest answer" || m.turn != nil {
		t.Fatal("tool snapshot moved or stalled the worker")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if !strings.Contains(m.View(), "│ keep my draft") || len(m.transcript.committed) != 0 {
		t.Fatal("closing the viewer lost the draft or left unprinted output")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyPgUp})
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if view := m.View(); !strings.Contains(view, "final output") || strings.Contains(view, "private history") || strings.Contains(view, "latest answer") {
		t.Fatalf("Ctrl+O from history did not isolate tools: %s", view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if m.transcript.history != nil || m.transcript.toolView != nil {
		t.Fatal("did not return to chat")
	}
}

func TestToolViewerScrollAndPendingCalls(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(48, 8)}
	m.transcript.entries = []chatEntry{{role: "tool_group", tools: []chatEntry{{detail: "read", status: agent.ToolStatusDone, content: "first line\n" + strings.Repeat("middle value\n", 60) + "last line"}}}}
	m.Update(agent.Event{Payload: &agent.ToolCallDetected{ToolCalls: []api.ToolCall{{ID: "next", Function: api.ToolCallFunction{Name: "web_search"}}}}})
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if view := stripChatANSI(m.View()); !strings.Contains(view, "last line") || !strings.Contains(view, "pending") {
		t.Fatalf("missing tail or queued call: %s", view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlHome})
	if !strings.Contains(m.View(), "first line") {
		t.Fatal("cannot scroll to first tool")
	}
	m.Update(tea.WindowSizeMsg{Width: 30, Height: 10})
	if !strings.Contains(m.View(), "first line") {
		t.Fatal("resize moved the reader")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyPgDown})
	if strings.Contains(m.View(), "first line") {
		t.Fatal("PageDown did not scroll the tool output")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlEnd})
	if !strings.Contains(m.View(), "last line") {
		t.Fatal("tool output was truncated")
	}
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.AddToolCall("next", "web_search", "search", nil)
	m.Update(msg)
	if m.transcript.toolView != nil || m.overlay.approval == nil {
		t.Fatal("viewer blocked approval")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if m.transcript.toolView != nil || len(msg.answer) != 0 {
		t.Fatal("Ctrl+O bypassed an approval")
	}
}
