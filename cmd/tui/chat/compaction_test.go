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
	folded := m.shown()
	if !strings.Contains(folded, "Summarized the conversation, 106K to 12K tokens") || strings.Contains(folded, "Found the cause") || strings.Contains(m.shows(), "Compacting") {
		t.Fatal(folded)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	if open := m.shown(); !strings.Contains(open, "Found the cause.") || !strings.Contains(open, "Run the tests next.") || !strings.Contains(m.shows(), "draft") {
		t.Fatal(open)
	}
}

func TestCompactionHistoryAndResize(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(90, 16)}
	m.loadTranscript(agent.CompactionSummaryMessages("Previous result.\nSecond line.", true))
	c := Compaction{Summary: strings.Repeat("界", 100) + "\nDetails\x1b[2J", Stats: agent.CompactionStats{BeforeTokens: 5300, AfterTokens: 832}}
	m.Update(doneMsg{reply: Reply{State: m.state.SessionState, Result: Result{Action: c}}})
	m.transcript.show.output = true
	for _, width := range []int{13, 34, 45, 76} {
		m.layout = newLayout(width, 18)
		for _, line := range strings.Split(m.shown(), "\n") {
			if ansi.StringWidth(line) > width {
				t.Fatalf("line too wide for %d columns: %q", width, line)
			}
		}
	}
	if view := m.shown(); strings.Count(view, "Summarized the conversation") != 2 || !strings.Contains(view, "Previous result.") || !strings.Contains(view, "Details") ||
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
