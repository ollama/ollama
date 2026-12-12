package chat

import (
	"slices"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/readline"
)

const maxPromptHistory = 100

type chatInputAttachment struct {
	placeholder, kind string
	data              api.ImageData
}

// Placeholders belong to the draft that references them. Move the entire
// draft aside during history navigation so returning restores the payloads.
type draft struct {
	input            []rune
	inputCursor      int
	inputCursorSet   bool
	inputAttachments []chatInputAttachment
	inputPastedTexts []chatInputPastedText
}

type composer struct {
	draft
	imageID, audioID, pastedTextID int
	complete                       int

	promptHistory []string
	promptActive  bool
	promptCursor  int
	promptDraft   draft
	history       *readline.History
}

func newComposer(history bool) composer {
	var c composer
	if history && !envconfig.NoHistory() {
		if h, err := readline.NewHistory(); err == nil {
			c.history = h
			c.promptHistory = normalizePromptHistory(h.Buf.Values())
		}
	}
	return c
}

func (m *composer) loadHistory(messages []api.Message) {
	var prompts []string
	for _, msg := range messages {
		if msg.Role == "user" {
			prompts = append(prompts, msg.Content)
		}
	}
	prompts = normalizePromptHistory(prompts)
	if len(prompts) > 0 && (len(prompts) > len(m.promptHistory) || !slices.Equal(m.promptHistory[len(m.promptHistory)-len(prompts):], prompts)) {
		m.promptHistory = normalizePromptHistory(append(m.promptHistory, prompts...))
	}
	m.resetPromptHistoryCursor()
}

func (m *composer) remember(text string) {
	m.addPromptHistory(text)
	if m.history == nil && !envconfig.NoHistory() {
		m.history, _ = readline.NewHistory()
	}
	if m.history != nil {
		m.history.Add(text)
	}
}

func (m *composer) reset() {
	m.draft = draft{}
	m.complete = 0
	m.resetPromptHistoryCursor()
}

func (m *composer) take(s State) (string, Input) {
	raw := strings.TrimSpace(string(m.input))
	if raw == "" || m.completeInput(s) {
		return "", Input{}
	}
	in := Input{Text: m.expandPastedTextPlaceholders(raw)}
	for _, a := range m.activeInputAttachmentsFor(raw) {
		in.Images = append(in.Images, a.data)
		in.Text = strings.ReplaceAll(in.Text, a.placeholder, "")
	}
	m.reset()
	return raw, in
}

func (m *composer) edit(k tea.KeyMsg, s State) error {
	key := k.String()
	switch key {
	case "ctrl+j", "alt+enter", "shift+enter":
		m.insertInputNewline()
	case "tab":
		m.completeInput(s)
	case "up", "down", "ctrl+p", "ctrl+n":
		delta := 1
		if key == "up" || key == "ctrl+p" {
			delta = -1
		}
		if !m.moveCompletion(s, delta) && !m.moveInputCursorVertical(delta) {
			m.movePromptHistory(delta)
		}
	case "left", "ctrl+b":
		m.moveInputCursorHorizontal(-1)
	case "right", "ctrl+f":
		m.moveInputCursorHorizontal(1)
	case "alt+left", "ctrl+left":
		m.moveInputCursorWord(-1)
	case "alt+right", "ctrl+right":
		m.moveInputCursorWord(1)
	case "home", "ctrl+a":
		m.moveInputCursorToLineStart()
	case "end", "ctrl+e":
		m.moveInputCursorToLineEnd()
	case "ctrl+w", "alt+backspace":
		m.deleteInputWordBackward()
	case "ctrl+u":
		m.deleteInputRange(0, m.normalizedInputCursor())
	case "ctrl+k":
		m.deleteInputRange(m.normalizedInputCursor(), len(m.input))
	case "backspace", "ctrl+h":
		m.deleteInputBackward()
	case "delete":
		m.deleteInputForward()
	default:
		if isShiftEnterCSI(k) {
			m.insertInputNewline()
		} else if k.Type == tea.KeyRunes || k.Type == tea.KeySpace {
			if !k.Alt || !m.handleInputAltRunes(k.Runes) {
				return m.insertInputRunesFromKey(k.Runes, k.Paste, s.MultiModal)
			}
		}
	}
	return nil
}

func (m *composer) box(l layout, approving bool) []string {
	width, height := l.width, l.height
	cursor := m.normalizedInputCursor()
	placeholder := "Message Ollama   / for commands"
	if width < len(placeholder)+4 {
		placeholder = "Message Ollama"
	}
	if approving {
		cursor, placeholder = -1, ""
	}
	bodyLines := clamp(height-7, 1, maxInputBoxBodyLines)
	if approving {
		bodyLines = 1
	}
	return renderInputBoxLines(tui.TerminalText(string(m.input)), cursor, width, bodyLines, placeholder)
}
