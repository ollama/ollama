package chat

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/api"
)

func TestPromptScreens(t *testing.T) {
	body := strings.Repeat("instructions\n", 10) + "final instruction"
	for _, tc := range []struct {
		title string
		open  func(*chatModel) tea.Cmd
	}{
		{"System prompt", SystemPrompt(body).apply},
		{"Prompt", Preview{Request: api.ChatRequest{
			Messages: []api.Message{{Role: "system", Content: body}},
		}}.apply},
	} {
		t.Run(tc.title, func(t *testing.T) {
			m := chatModel{layout: newLayout(50, 8)}
			m.composer.insertInputRunes([]rune("draft"))
			if tc.open(&m) == nil {
				t.Fatal("screen did not enter alternate mode")
			}
			view := stripChatANSI(m.View())
			if !strings.Contains(view, tc.title) || !strings.Contains(view, "enter/esc close") {
				t.Fatalf("missing heading or close controls:\n%s", view)
			}
			m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
			if m.transcript.toolView != nil || m.overlay.page == nil {
				t.Fatal("Ctrl+O replaced the screen")
			}
			m.key(tea.KeyMsg{Type: tea.KeyEnd})
			if !strings.Contains(stripChatANSI(m.View()), "final instruction") {
				t.Fatal("could not scroll to end of prompt")
			}
			m.Update(tea.WindowSizeMsg{Width: 48, Height: 9})
			m.key(tea.KeyMsg{Type: tea.KeyHome})
			if strings.Contains(stripChatANSI(m.View()), "final instruction") {
				t.Fatal("Home did not return to the start")
			}
			if cmd := m.key(tea.KeyMsg{Type: tea.KeyEsc}); cmd == nil || m.overlay.page != nil || string(m.composer.input) != "draft" {
				t.Fatal("Escape did not leave the reader with the draft intact")
			}
		})
	}
}

func TestPromptScreenWrapsNarrowRequestFields(t *testing.T) {
	debug := chatPromptDebug{request: api.ChatRequest{Model: "first-model-part-second-model-part"}}
	got := strings.Join(debug.promptDebugLines(12), "")
	if !strings.Contains(stripChatANSI(got), "first-model-part-second-model-part") {
		t.Fatalf("narrow preview clipped the model name: %q", got)
	}
}
