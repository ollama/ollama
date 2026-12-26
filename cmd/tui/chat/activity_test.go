package chat

import (
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestThinkingActivity(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 12)}
	m.state.SuppressThinking = true
	m.composer.insertInputRunes([]rune("my draft"))
	m.Update(api.ChatRequest{})
	a := m.transcript.live.activity
	tick := func(elapsed time.Duration) string {
		m.Update(activityTick{a, a.started.Add(elapsed)})
		return stripChatANSI(m.View())
	}
	if view := tick(time.Second); !strings.Contains(view, "Waiting for model…  1s") || strings.Contains(view, "tokens") {
		t.Fatal(view)
	}
	m.Update(streamFrame{delta: agent.Event{Payload: &agent.ThinkingDelta{Thinking: "私密文"}}})
	m.Update(streamFrame{delta: agent.Event{Payload: &agent.ThinkingDelta{Thinking: "secret"}}})
	before := tick(4 * time.Second)
	after := tick(4*time.Second + activityInterval)
	if before == after || !strings.Contains(after, "Thinking…  4s  ·  ~3 tokens") || !strings.Contains(after, "│ my draft") {
		t.Fatalf("expected motion between tokens:\n%s\n%s", before, after)
	}
	if m.transcript.live.thinking != "" || strings.Contains(after, "secret") {
		t.Fatal("counting retained suppressed reasoning")
	}
	m.Update(tea.WindowSizeMsg{Width: 24, Height: 10})
	if view := tick(5 * time.Second); !strings.Contains(view, "Thinking…  5s") || strings.Contains(view, "~3") {
		t.Fatal(view)
	}
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "answer"}})
	if view := tick(6 * time.Second); strings.Contains(view, "Thinking…") || !strings.Contains(view, "answer") {
		t.Fatal(view)
	}
	m.Update(doneMsg{})
	if history := m.transcript.renderTranscript(80); strings.Contains(history, "Thinking") || strings.Contains(history, "secret") {
		t.Fatal(history)
	}
}

func TestActivityTicksBelongToOneRequest(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 14)}
	m.Update(api.ChatRequest{})
	first := m.transcript.live.activity
	m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "visible reasoning"}})
	m.Update(activityTick{first, first.started.Add(time.Second)})
	if view := stripChatANSI(m.View()); !strings.Contains(view, "visible reasoning") || !strings.Contains(view, "Thinking…  1s") {
		t.Fatal(view)
	}
	m.Update(agent.Event{Payload: &agent.ToolCallDetected{}})
	if view := stripChatANSI(m.View()); strings.Contains(view, "Thinking…") || !strings.Contains(view, "Checking permissions") {
		t.Fatal(view)
	}
	m.Update(api.ChatRequest{})
	second := m.transcript.live.activity
	if _, cmd := m.Update(activityTick{first, first.started.Add(time.Minute)}); cmd != nil {
		t.Fatal("late timer from the previous tool round restarted")
	}
	m.Update(activityTick{second, second.started.Add(time.Second)})
	if view := stripChatANSI(m.View()); strings.Contains(view, "tokens") || !strings.Contains(view, "Waiting for model…  1s") {
		t.Fatal(view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if _, cmd := m.Update(activityTick{second, second.started.Add(2 * time.Second)}); cmd != nil || strings.Contains(m.View(), "Waiting for model") {
		t.Fatal("canceled request kept animating")
	}
}
