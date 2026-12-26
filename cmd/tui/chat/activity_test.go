package chat

import (
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestActivityTicksBelongToOneRequest(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 14)}
	m.Update(api.ChatRequest{})
	first := m.transcript.live.activity
	if _, cmd := m.Update(activityTick{first, first.started.Add(time.Second)}); cmd == nil {
		t.Fatal("the timer stopped during its own request")
	}
	m.Update(agent.Event{Payload: &agent.ToolCallDetected{}})
	m.Update(api.ChatRequest{})
	second := m.transcript.live.activity
	if _, cmd := m.Update(activityTick{first, first.started.Add(time.Minute)}); cmd != nil {
		t.Fatal("late timer from the previous tool round restarted")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if _, cmd := m.Update(activityTick{second, second.started.Add(2 * time.Second)}); cmd != nil {
		t.Fatal("canceled request kept its timer")
	}
}
