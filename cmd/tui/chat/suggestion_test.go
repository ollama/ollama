package chat

import (
	"context"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
)

func TestComposerSuggestion(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(80, 15)}
	placeholder := func() string {
		return strings.Trim(stripChatANSI(m.composer.box(m.layout, false)[1]), "│ ")
	}
	ready := m.requestSuggestion(func(context.Context) string { return "Explain how this package is tested." })
	if placeholder() != "Message Ollama" || len(m.composer.input) != 0 {
		t.Fatal("launch delayed the empty composer")
	}
	m.Update(ready())
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if got := placeholder(); got != "Explain how this package is tested." {
		t.Fatal(got)
	}
	if m.turn != nil || len(m.composer.input) != 0 || len(m.transcript.entries) != 0 || len(m.composer.promptHistory) != 0 {
		t.Fatal("empty Enter submitted or recorded the suggestion")
	}
	m.key(tea.KeyMsg{Type: tea.KeyTab})
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(" Start here.")})
	if got := string(m.composer.input); m.turn != nil || got != "Explain how this package is tested. Start here." || len(m.composer.promptHistory) != 0 {
		t.Fatal(got)
	}
}

func TestSuggestionSurvivesArrowNavigation(t *testing.T) {
	for _, when := range []string{"before history", "in history", "after history"} {
		t.Run(when, func(t *testing.T) {
			m := chatModel{ctx: t.Context(), layout: newLayout(80, 15)}
			m.composer.addPromptHistory("Older prompt")
			const text = "Explain the tests."
			ready := m.requestSuggestion(func(context.Context) string { return text })
			if when == "before history" {
				m.Update(ready())
			}
			m.key(tea.KeyMsg{Type: tea.KeyLeft})
			m.key(tea.KeyMsg{Type: tea.KeyUp})
			if when == "in history" {
				m.Update(ready())
			}
			if string(m.composer.input) != "Older prompt" || strings.Contains(m.View(), text) {
				t.Fatal("suggestion replaced recalled input")
			}
			m.key(tea.KeyMsg{Type: tea.KeyDown})
			m.key(tea.KeyMsg{Type: tea.KeyRight})
			if when == "after history" {
				m.Update(ready())
			}
			if !strings.Contains(m.View(), text) || len(m.composer.input) != 0 {
				t.Fatal("returning to the empty draft lost the suggestion")
			}
			m.key(tea.KeyMsg{Type: tea.KeyTab})
			if string(m.composer.input) != text || m.turn != nil {
				t.Fatal("Tab should restore an editable draft")
			}
		})
	}
}

func TestSuggestionIgnoresLateResult(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(36, 10), state: State{SessionState: SessionState{Commands: Catalog{{Name: "/help", Description: "Show commands"}}}}}
	var requestCtx context.Context
	late := m.requestSuggestion(func(ctx context.Context) string { requestCtx = ctx; return "Stale suggestion." })
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("/")})
	m.Update(late())
	if requestCtx.Err() == nil || m.composer.suggestion != "" || !strings.Contains(m.View(), "/help") {
		t.Fatal("stale suggestion interfered with slash completion")
	}
	m.key(tea.KeyMsg{Type: tea.KeyCtrlU})
	first := m.requestSuggestion(func(context.Context) string { return "Old response." })
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	fresh := m.requestSuggestion(func(context.Context) string { return strings.Repeat("界", 60) })
	m.Update(fresh())
	m.Update(first())
	for _, width := range []int{12, 19, 41, 82} {
		m.layout = newLayout(width, 12)
		box := m.composer.box(m.layout, false)
		if len(box) != 3 {
			t.Fatalf("placeholder wrapped at %d: %q", width, box)
		}
		for _, line := range box {
			if ansi.StringWidth(line) > m.layout.width {
				t.Fatalf("overflow at width %d: %q", width, line)
			}
		}
	}
	m.key(tea.KeyMsg{Type: tea.KeyTab})
	if got := string(m.composer.input); got != strings.Repeat("界", 60) {
		t.Fatalf("accepted %q", got)
	}
}

func TestSuggestionVisibleBeforeAllocation(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(90, 18)}
	m.state.Model = "first"
	m.state.ReviewerAfterWarmup = func(context.Context) func() SessionState {
		return func() SessionState {
			t.Fatal("stale allocation committed after a model switch")
			return SessionState{}
		}
	}
	suggest := m.requestSuggestion(func(context.Context) string { return "Explain the tests." })
	_, lookup := m.Update(suggest())
	if lookup == nil || !strings.Contains(m.View(), "Explain the tests.") {
		t.Fatal("waiting for allocation blocked the suggestion")
	}
	m.exec = func(context.Context, Input, agent.EventSink, agent.ApprovalPrompter) (Reply, error) {
		return Reply{State: SessionState{Model: "second"}}, nil
	}
	done := m.start(Input{Text: "/model second"})
	m.Update(done())
	m.Update(lookup())
	if m.state.Model != "second" {
		t.Fatal("late result changed the selected model")
	}
}

func TestAccountCommitWaitsForWorker(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(90, 18), turn: testTurn(t)}
	applied := false
	m.Update(accountMsg(func() SessionState {
		applied = true
		return SessionState{Model: "current", Reviewer: "available"}
	}))
	if applied {
		t.Fatal("account discovery touched the active worker's session")
	}
	m.Update(doneMsg{reply: Reply{State: SessionState{Model: "current"}}})
	if !applied || m.state.Reviewer != "available" {
		t.Fatal("account state was lost at turn completion")
	}
}
