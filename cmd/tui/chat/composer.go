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
	top, width                     int   // first row shown of a long prompt, and where it wraps
	dropped                        draft // cleared without being sent
	files                          projectFiles
	hint                           string // what an empty prompt says
	first                          bool   // nothing but the header is above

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
	m.draft, m.dropped = draft{}, draft{}
	m.complete = 0
	m.resetPromptHistoryCursor()
}

// drop clears the prompt. The up arrow brings it back.
func (m *composer) drop() {
	d := m.draft
	m.reset()
	m.dropped = d
}

func (m *composer) submission(raw string) Input {
	in := Input{Text: m.expandPastedTextPlaceholders(raw)}
	for _, a := range m.activeInputAttachmentsFor(raw) {
		in.Images = append(in.Images, a.data)
		in.Text = strings.ReplaceAll(in.Text, a.placeholder, "")
	}
	return in
}

func (m *composer) edit(k tea.KeyMsg, s State) error {
	key := keyName(k)
	switch key {
	case "ctrl+j", "alt+enter":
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
		if k.Type == tea.KeyRunes || k.Type == tea.KeySpace {
			if !k.Alt || !m.handleInputAltRunes(k.Runes) {
				return m.insertInputRunesFromKey(k.Runes, k.Paste, s.MultiModal)
			}
		}
	}
	return nil
}

func (m *composer) box(l layout) []string {
	width, height := l.width, l.height
	cursor := m.normalizedInputCursor()
	lines, top := renderInputBoxLines(tui.TerminalText(string(m.input)), m.hint, cursor, width, clamp(height-9, 1, maxInputBoxBodyLines), m.top)
	m.top, m.width = top, width-gutter
	if height >= 16 && !m.first {
		lines = append([]string{"", "", ""}, lines...) // Room for the status line, with air around it.
	}
	return lines
}
