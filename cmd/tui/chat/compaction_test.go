package chat

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestCompactionDuringTurn(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(96, 19)}
	m.state.Context = 128 << 10
	m.composer.insertInputRunes([]rune("draft"))
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "Previous answer"}})
	m.Update(agent.Event{Payload: &agent.CompactionStarted{}})
	m.Update(agent.Event{Payload: &agent.CompactionProgress{Tokens: 25}})
	if !strings.Contains(m.View(), "Compacting context… 25 tokens") {
		t.Fatal(m.View())
	}
	m.Update(agent.Event{Payload: &agent.Compacted{
		Content:         "Found the cause.\nRun the tests next.",
		CompactionStats: agent.CompactionStats{BeforeTokens: 106 << 10, AfterTokens: 12 << 10, KeptTurns: 3},
	}})
	if view := stripChatANSI(m.View()); !strings.Contains(view, "~9% of 128K") || strings.Contains(view, "Compacting") {
		t.Fatal(view)
	}
	history := stripChatANSI(m.transcript.renderTranscript(m.layout.width))
	if !strings.Contains(history, "• Context compacted  ~106K → ~12K tokens  ctrl+o to expand\n    Found the cause.") ||
		strings.Contains(history, "Run the tests") || !strings.HasPrefix(history, "Previous answer") {
		t.Fatalf("history = %q", history)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	view := stripChatANSI(m.View())
	if !strings.Contains(view, "Automatic · Last 3 turns kept in full") || !strings.Contains(view, "Found the cause.\n    Run the tests next.") ||
		strings.Contains(view, "Previous answer") || strings.Contains(view, "ctrl+o to expand") {
		t.Fatal(view)
	}
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "Next response"}})
	m.Update(agent.Event{Payload: &agent.MetricsEvent{Metrics: &api.Metrics{PromptEvalCount: 16 << 10, EvalCount: 15}}})
	if stripChatANSI(m.View()) != view {
		t.Fatal("the summary moved during generation")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if view := stripChatANSI(m.View()); !strings.Contains(view, "Next response") || !strings.Contains(view, "│ draft") ||
		!strings.Contains(view, "12% of 128K") || strings.Contains(view, "~12%") {
		t.Fatal(view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.AddToolCall("1", "bash", "", map[string]any{"command": "go test"})
	m.Update(msg)
	if !strings.Contains(m.View(), "Allow this action?") || m.transcript.toolView != nil {
		t.Fatal("summary obscured an approval")
	}
}

func TestCompactionHistoryAndResize(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(90, 16)}
	m.state.Context = 1 << 20
	m.loadTranscript(agent.CompactionSummaryMessages("Previous result.\nSecond line.", true))
	c := Compaction{Summary: strings.Repeat("界", 100) + "\nDetails\x1b[2J", Stats: agent.CompactionStats{BeforeTokens: 5300, AfterTokens: 832}}
	m.Update(doneMsg{reply: Reply{State: m.state.SessionState, Result: Result{Action: c}}})
	if !strings.Contains(m.View(), "<1% of 1M") {
		t.Fatal(m.View())
	}
	m.Update(tea.KeyMsg{Type: tea.KeyPgUp})
	if view := stripChatANSI(m.View()); strings.Count(view, "Context compacted") != 2 || strings.Contains(view, "Details") {
		t.Fatal(view)
	}
	for _, width := range []int{13, 34, 45, 76} {
		m.Update(tea.WindowSizeMsg{Width: width, Height: 18})
		for _, line := range m.transcript.history.lines {
			if ansi.StringWidth(line) >= width {
				t.Fatalf("line too wide for %d columns: %q", width, line)
			}
		}
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	view := stripChatANSI(m.View())
	if !strings.Contains(view, "Previous result.\n    Second line.") || !strings.Contains(view, "Manual · /compact") ||
		!strings.Contains(view, "Details�[2J") || strings.Contains(view, "Conversation summary:") || strings.Contains(view, agent.CompactionContinueInstruction) {
		t.Fatal(view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	Clear{}.apply(&m)
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if !strings.Contains(m.View(), "No tool output yet") || m.transcript.estimated || m.transcript.tokens != 0 {
		t.Fatal("clear left a summary or estimate behind")
	}
}

func TestSkippedCompactionLeavesUsageIntact(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 24)}
	m.Update(agent.Event{Payload: &agent.MetricsEvent{Metrics: &api.Metrics{PromptEvalCount: 4096}}})
	m.Update(agent.Event{Payload: &agent.CompactionStarted{}})
	m.Update(agent.Event{Payload: &agent.CompactionSkipped{Content: "nothing to compact"}})
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if !strings.Contains(m.View(), "No tool output yet") || m.transcript.estimated || m.transcript.tokens != 4096 {
		t.Fatal("skipped compaction published a result")
	}
}
