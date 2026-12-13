package chat

import (
	"context"

	tea "github.com/charmbracelet/bubbletea"
)

// Suggest runs independently of the conversation worker and its event sink.
type Suggest func(context.Context) string

type (
	suggestionRequest struct{ cancel context.CancelFunc }
	suggestionMsg     struct {
		request *suggestionRequest
		text    string
	}
)

func (m *chatModel) canSuggest() bool {
	return m.turn == nil && m.armedKey == "" && len(m.composer.input) == 0 &&
		!m.overlay.fullscreen() && m.overlay.approval == nil &&
		m.transcript.toolView == nil && m.transcript.history == nil
}

func (m *chatModel) requestSuggestion(generate Suggest) tea.Cmd {
	if generate == nil || !m.canSuggest() {
		return nil
	}
	m.dismissSuggestion()
	ctx, cancel := context.WithCancel(m.ctx)
	request := &suggestionRequest{cancel: cancel}
	m.suggestion = request
	return func() tea.Msg {
		defer cancel()
		return suggestionMsg{request: request, text: generate(ctx)}
	}
}

func (m *chatModel) dismissSuggestion() {
	if m.suggestion != nil {
		m.suggestion.cancel()
		m.suggestion = nil
	}
	m.composer.suggestion = ""
}
