package chat

import (
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestActivityTicksBelongToOneTurn(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 14)}
	first := turnTick{m.turn}
	m.Update(api.ChatRequest{})
	m.Update(agent.Event{Payload: &agent.ToolCallDetected{}})
	m.Update(api.ChatRequest{})
	if _, cmd := m.Update(first); cmd == nil {
		t.Fatal("the timer stopped between tool rounds")
	}
	m.Update(doneMsg{})
	m.turn = testTurn(t)
	if _, cmd := m.Update(first); cmd != nil {
		t.Fatal("late timer from the previous turn restarted")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if _, cmd := m.Update(turnTick{m.turn}); cmd != nil {
		t.Fatal("canceled turn kept its timer")
	}
}
