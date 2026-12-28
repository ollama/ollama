package chat

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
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
			tc.open(&m)
			if steps := m.transcript.take(); len(steps) != 1 || steps[0].page != 1 || steps[0].wheel {
				t.Fatal("prompt should enter the full screen without capturing mouse drags")
			}
			view := stripChatANSI(m.shows())
			if !strings.Contains(view, tc.title) || !strings.Contains(view, "enter/esc close") {
				t.Fatalf("missing heading or close controls:\n%s", view)
			}
			m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
			if m.transcript.page == nil {
				t.Fatal("Ctrl+O replaced the screen")
			}
			m.key(tea.KeyMsg{Type: tea.KeyEnd})
			if !strings.Contains(stripChatANSI(m.shows()), "final instruction") {
				t.Fatal("could not scroll to end of prompt")
			}
			m.Update(tea.WindowSizeMsg{Width: 48, Height: 9})
			m.key(tea.KeyMsg{Type: tea.KeyHome})
			if strings.Contains(stripChatANSI(m.shows()), "final instruction") {
				t.Fatal("Home did not return to the start")
			}
			m.key(tea.KeyMsg{Type: tea.KeyEsc})
			if steps := m.transcript.take(); len(steps) != 1 || steps[0].page != -1 || m.transcript.page != nil || string(m.composer.input) != "draft" {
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

func TestLivePromptStaysOnOpenedRequest(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 24)}
	m.state.SuppressThinking = true
	m.state.Commands = Catalog{{Name: "/prompt", Resolve: func(_, _ string) Invocation {
		return Local{Run: func(s Snapshot) Result {
			return Result{Action: Preview{Request: *s.Request}}
		}}
	}}}
	m.composer.insertInputRunes([]rune("draft"))
	m.Update(api.ChatRequest{Messages: []api.Message{{Role: "user", Content: "original question"}}})
	m.dispatch(Input{Text: "/prompt"}, false)
	initial := m.shows()
	if !strings.Contains(initial, "original question") {
		t.Fatal(initial)
	}
	m.Update(agent.Event{Payload: &agent.ToolFinished{ToolName: "read", Content: "file output", ToolStatus: agent.ToolStatusDone}})
	second := api.ChatRequest{Messages: []api.Message{{Role: "assistant", Content: "second round", Thinking: "private"}}}
	m.Update(second)
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: strings.Repeat("line\n", 30) + "live tail"}})
	if m.shows() != initial {
		t.Fatal("tool result or next request replaced the open snapshot or printed into it")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if !strings.Contains(m.shows(), "live tail") || m.turn.ctx.Err() != nil || string(m.composer.input) != "draft" {
		t.Fatal("closing the preview disrupted the worker or draft")
	}
	m.dispatch(Input{Text: "/prompt"}, false)
	current := m.shows()
	if !strings.Contains(current, "second round") || strings.Contains(current, "private") || second.Messages[0].Thinking != "private" {
		t.Fatal("reopening must display the newest request without exposing or mutating suppressed thinking")
	}
	m.Update(doneMsg{reply: Reply{State: m.state.SessionState}})
	if m.shows() != current || m.turn != nil || m.transcript.lastAnswer == "" {
		t.Fatal("turn did not finish behind the preview")
	}
	m.transcript.take()
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if m.shows(); len(m.transcript.take()) != 2 || m.transcript.reading() {
		t.Fatal("closing the preview did not flush the buffered output")
	}
}
