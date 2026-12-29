package chat

import (
	"os"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/cmd/tui"
)

type editedMsg struct {
	text string
	err  error
}

// editPrompt opens what's typed so far in the person's editor.
func (m *chatModel) editPrompt() (tea.Cmd, error) {
	file, err := os.CreateTemp("", "ollama-prompt-*.txt")
	if err != nil {
		return nil, err
	}
	path := file.Name()
	_, err = file.WriteString(m.composer.editorText())
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}
	command, commandErr := tui.EditorCommand(path)
	if err == nil {
		err = commandErr
	}
	if err != nil {
		os.Remove(path)
		return nil, err
	}
	// Bubble Tea would hand the editor our wrapped output, which isn't a terminal.
	command.Stdin, command.Stdout, command.Stderr = os.Stdin, os.Stdout, os.Stderr
	return m.leave(tea.ExecProcess(command, func(err error) tea.Msg {
		defer os.Remove(path)
		if err != nil {
			return editedMsg{err: err}
		}
		text, err := os.ReadFile(path)
		return editedMsg{strings.TrimRight(string(text), "\r\n"), err}
	})), nil
}

func (m *composer) editorText() string {
	return m.expandPastedTextPlaceholders(string(m.input))
}

func (m *composer) replace(text string) {
	m.inputPastedTexts = nil // The editor got the text, with only media still represented by placeholders.
	m.input = normalizeInputRunes([]rune(text))
	m.inputCursor, m.inputCursorSet = len(m.input), true
	m.complete = 0
	m.resetPromptHistoryCursor()
	m.syncInputPlaceholders()
}
