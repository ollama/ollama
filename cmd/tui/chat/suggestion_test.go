package chat

import (
	"context"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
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

func TestFollowupRequiresIdleComposerAndSuccessfulTurn(t *testing.T) {
	for _, tc := range []struct {
		name                    string
		draft, canceled, failed bool
		want                    bool
	}{
		{"fresh", false, false, false, true}, {"draft", true, false, false, false}, {"interrupted", false, true, false, false}, {"failed", false, false, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := chatModel{ctx: t.Context(), layout: newLayout(80, 15), turn: testTurn(t)}
			if tc.draft {
				m.composer.insertInputRunes([]rune("keep my draft"))
			}
			if tc.canceled {
				m.turn.cancel()
			}
			done := doneMsg{reply: Reply{Followup: func(context.Context) string { return "Suggest a follow-up." }}}
			if tc.failed {
				done.err = context.DeadlineExceeded
			}
			m.Update(done)
			if (m.suggestion != nil) != tc.want || tc.draft && string(m.composer.input) != "keep my draft" {
				t.Fatal("unexpected follow-up or lost draft")
			}
			m.dismissSuggestion()
		})
	}
}
