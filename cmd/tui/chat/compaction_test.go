package chat

import (
	"context"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestCompactionDuringTurn(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(96, 19)}
	m.composer.insertInputRunes([]rune("draft"))
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "Previous answer"}})
	m.Update(agent.Event{Payload: &agent.CompactionStarted{}})
	if !strings.Contains(m.shows(), "Compacting") {
		t.Fatal(m.shows())
	}
	m.Update(agent.Event{Payload: &agent.Compacted{
		Content:         "Found the cause.\nRun the tests next.",
		CompactionStats: agent.CompactionStats{BeforeTokens: 106 << 10, AfterTokens: 12 << 10, KeptTurns: 3},
	}})
	m.transcript.print()
	folded := m.transcript.shown()
	m.shows()
	if !strings.Contains(folded, "Compacted conversation, 106K to 12K tokens") || strings.Contains(folded, "Found the cause") || strings.Contains(m.shows(), "Compacting") {
		t.Fatal(folded)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if open := m.shows(); !strings.Contains(open, "Found the cause.") || !strings.Contains(open, "Run the tests next.") {
		t.Fatal(open)
	}
}

func TestCompactionHistoryAndResize(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(90, 16)}
	m.loadTranscript(agent.CompactionSummaryMessages("Previous result.\nSecond line.", true))
	c := Compaction{Summary: strings.Repeat("界", 100) + "\nDetails\x1b[2J", Stats: agent.CompactionStats{BeforeTokens: 5300, AfterTokens: 832}}
	m.Update(doneMsg{reply: Reply{State: m.state.SessionState, Result: Result{Action: c}}})
	for _, width := range []int{13, 34, 45, 76} {
		m.layout = newLayout(width, 18)
		for _, line := range m.transcript.all(m.layout) {
			if ansi.StringWidth(line) > width {
				t.Fatalf("line too wide for %d columns: %q", width, line)
			}
		}
	}
	if view := strings.Join(m.transcript.all(m.layout), "\n"); strings.Count(view, "Compacted conversation") != 2 || !strings.Contains(view, "Previous result.") || !strings.Contains(view, "Details") ||
		strings.Contains(view, "\x1b[2J") || strings.Contains(view, agent.CompactionContinueInstruction) {
		t.Fatal(view)
	}
	Clear{}.apply(&m)
	if strings.Contains(m.shown(), "Summarized") || m.transcript.estimated || m.transcript.tokens != 0 {
		t.Fatal("clear left a summary or estimate behind")
	}
}

func TestSkippedCompactionLeavesUsageIntact(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 24)}
	m.Update(agent.Event{Payload: &agent.MetricsEvent{Metrics: &api.Metrics{PromptEvalCount: 4096}}})
	m.Update(agent.Event{Payload: &agent.CompactionStarted{}})
	m.Update(agent.Event{Payload: &agent.CompactionSkipped{Content: "nothing to compact"}})
	if strings.Contains(m.shown(), "Summarized") || m.transcript.estimated || m.transcript.tokens != 4096 {
		t.Fatal("skipped compaction published a result")
	}
}

func TestCompactSaysWhatItDoes(t *testing.T) {
	m := openWindow(t, "", 60, 12)
	m.turn, m.state.Loaded = nil, true
	m.exec = func(context.Context, Input, agent.EventSink, agent.ApprovalPrompter) (Reply, error) {
		stats := agent.CompactionStats{BeforeTokens: 7000, AfterTokens: 2000}
		return Reply{State: m.state.SessionState, Result: Result{Action: Compaction{Summary: "It works now.", Stats: stats}}}, nil
	}
	m.composer.insertInputRunes([]rune("/compact"))
	m.begin(Input{Text: "/compact", Command: Work{Doing: "Compacting"}}, m.composer.draft)
	m.composer.reset()
	m.frame()
	if text := strings.Join(m.term.text(), "\n"); !strings.Contains(text, ">>> /compact\n\nCompacting…\n\n>>>") {
		t.Fatalf("while it runs:\n%s", text)
	}
	m.Update(work(m.turn.wait()))
	m.frame()
	if text := strings.Join(m.term.text(), "\n"); !strings.Contains(text, ">>> /compact\n\nCompacted conversation, 6.8K to 2K tokens.\n\n>>>") {
		t.Fatalf("after:\n%s", text)
	}
}
