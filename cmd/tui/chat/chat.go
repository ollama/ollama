package chat

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"unicode"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

type State struct {
	SkillDescriptions                                    map[string]string
	Permissions                                          *agent.ApprovalState
	SuppressThinking                                     bool
	Model, Dir, Reviewer                                 string
	Context                                              int
	MultiModal, HideThinking, Verbose, History, WordWrap bool
	Commands                                             []string
}

type Input struct {
	Text   string
	Images []api.ImageData
}

type Reply struct {
	Preview      *api.ChatRequest
	Estimate     int
	Loaded       []api.Message
	State        State
	Text         string
	Clear        bool
	Picker       string
	Items        []tui.SelectItem
	RefreshItems func() ([]tui.SelectItem, error)
}

// Execute runs on a worker. The UI owns the terminal and serializes commands,
// streamed events, approval decisions, and the final state of each turn.
type Execute func(context.Context, Input, agent.EventSink, agent.ApprovalPrompter) (Reply, error)

// chatModel owns focus and routes Bubble Tea messages. The worker only
// receives an Input and the turn's event and approval interfaces.
type chatModel struct {
	ctx   context.Context
	exec  Execute
	state State

	composer   composer
	transcript transcript
	turn       *turn
	overlay    overlay
	layout     layout

	notice, armedKey string
}

func Run(ctx context.Context, state State, initial []api.Message, exec Execute) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	m := &chatModel{
		ctx: ctx, exec: exec, state: state,
		composer: newComposer(state.History),
		layout:   newLayout(80, 24),
	}
	m.loadTranscript(initial)
	_, err := tea.NewProgram(m, tea.WithContext(ctx), tea.WithoutSignalHandler()).Run()
	return err
}

// An explicit --hidethinking also applies to the expandable transcript
// and request preview. Never change the messages sent back to the model.
func (s State) displayMessages(messages []api.Message) []api.Message {
	if !s.SuppressThinking {
		return messages
	}
	visible := slices.Clone(messages)
	for i := range visible {
		visible[i].Thinking = ""
	}
	return visible
}

func (m *chatModel) loadTranscript(messages []api.Message) {
	m.transcript.load(m.state.displayMessages(messages))
	if m.state.History {
		m.composer.loadHistory(messages)
	}
}

func (m *chatModel) Init() tea.Cmd {
	return m.layout.printBlock(chatHeaderStyle.Render("Ollama") + "  " + clean(m.state.Model) + "\n" + chatMetaStyle.Render(clean(m.state.Dir)) + "\n")
}

func (m *chatModel) start(in Input) tea.Cmd {
	m.notice = ""
	switch in.Text {
	case "/model", "/local", "/cloud", "/load", "/reviewer model":
	default:
		m.transcript.live.status = "Working…"
	}
	m.turn = startTurn(m.ctx, m.exec, in)
	return m.turn.wait()
}

func (m *chatModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch v := msg.(type) {
	case tea.WindowSizeMsg:
		m.layout = newLayout(v.Width, v.Height)
		return m, m.transcript.reflow(m.state, m.layout)
	case tea.MouseMsg:
		m.scrollWheel(v)
	case tea.KeyMsg:
		return m, m.key(v)
	case approvalMsg:
		if m.turn.ctx.Err() == nil {
			m.overlay.approval = newApprovalPrompt(v)
		}
		return m, m.turn.wait()
	case streamFrame:
		print := m.transcript.event(v.delta, m.state, m.layout)
		if v.next != nil {
			return m, tea.Sequence(print, func() tea.Msg { return v.next })
		}
		return m, tea.Sequence(print, m.turn.wait())
	case agent.Event:
		return m, tea.Sequence(m.transcript.event(v, m.state, m.layout), m.turn.wait())
	case doneMsg:
		m.turn.cancel()
		m.turn = nil
		m.state = v.reply.State
		m.notice = ""
		open := m.overlay.open(v.reply)
		if v.reply.Loaded != nil {
			m.loadTranscript(v.reply.Loaded)
		}
		if v.reply.Clear {
			m.transcript = transcript{}
			return m, tea.ClearScreen
		}
		return m, tea.Sequence(m.transcript.finish(v.reply.Text, v.err, m.layout), open)
	case pickerItemsMsg:
		if v.picker == m.overlay.picker {
			if v.err != nil {
				m.overlay = overlay{}
				m.notice = v.err.Error()
			} else {
				v.picker.SetItems(v.items, v.current)
			}
		}
	case externalClosedMsg:
		m.notice = ""
		if v.err != nil {
			m.notice = v.err.Error()
		}
	case chatClipboardCopiedMsg:
		m.notice = fmt.Sprintf("Copied %d characters", v.chars)
	case chatClipboardErrorMsg:
		m.notice = v.err.Error()
	}
	return m, nil
}

func (m *chatModel) scrollWheel(msg tea.MouseMsg) {
	delta := 3
	switch msg.Type {
	case tea.MouseWheelUp:
	case tea.MouseWheelDown:
		delta = -delta
	default:
		return
	}
	if p := m.overlay.preview; p != nil {
		p.move(-delta, m.layout)
		return
	}
	m.transcript.scrollWheel(delta, m.layout)
}

func (m *chatModel) key(k tea.KeyMsg) tea.Cmd {
	key := k.String()
	if m.armedKey != "" && m.armedKey != key {
		m.armedKey, m.notice = "", ""
	}
	if m.overlay.fullscreen() {
		selected, cmd := m.overlay.key(k, m.layout)
		if selected != "" {
			return m.start(Input{Text: selected})
		}
		return cmd
	}
	if m.transcript.history != nil {
		return m.transcript.historyKey(k, m.layout)
	}

	running := m.turn != nil
	if running && (key == "esc" || key == "ctrl+c") {
		m.turn.cancel()
		m.overlay.approval = nil
		m.notice = "Stopping…"
		return nil
	}
	if m.overlay.approval != nil || key == "shift+tab" {
		if m.overlay.permissionKey(k, m.state) {
			m.transcript.live.status = "Working…"
		}
		return nil
	}
	if running {
		switch key {
		case "ctrl+o", "ctrl+home", "ctrl+end", "pgup", "pgdown":
			return m.transcript.liveKey(key, m.state, m.layout)
		case "enter", "ctrl+d", "ctrl+r", "ctrl+l", "ctrl+g", "ctrl+t":
			return nil
		}
	}
	switch key {
	case "ctrl+c", "ctrl+d":
		if len(m.composer.input) > 0 {
			if key == "ctrl+c" {
				m.composer.reset()
				m.notice = ""
			}
			return nil
		}
		if m.armedKey == key {
			return tea.Quit
		}
		m.armedKey, m.notice = key, "press "+key+" again to quit"
	case "esc":
		if len(m.composer.input) > 0 && m.armedKey != key {
			m.armedKey, m.notice = key, "press esc again to clear input"
			return nil
		}
		m.armedKey, m.notice = "", ""
		m.composer.reset()
	case "ctrl+o", "ctrl+home", "pgup":
		return m.transcript.openHistory(key, m.layout, m.state.WordWrap)
	case "ctrl+l":
		return tea.ClearScreen
	case "ctrl+r":
		return m.start(Input{Text: "/model"})
	case "ctrl+g", "ctrl+t":
		cmd, notice := openExternal(key, m.state.Dir)
		m.notice = notice
		return cmd
	case "enter":
		return m.submit()
	default:
		if err := m.composer.edit(k, m.state, running); err != nil {
			m.notice = err.Error()
		}
	}
	return nil
}

func (m *chatModel) submit() tea.Cmd {
	raw, in := m.composer.take(m.state)
	switch raw {
	case "":
		return nil
	case "/bye", "/exit", "/quit":
		return tea.Quit
	case "/copy":
		if m.transcript.lastAnswer == "" {
			m.notice = "No response to copy"
			return nil
		}
		return copyCountedCmd(m.ctx, m.transcript.lastAnswer)
	}
	if m.state.History {
		m.composer.remember(in.Text)
	}
	return tea.Sequence(m.transcript.user(raw, m.layout), m.start(in))
}

func clean(text string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsControl(r) && r != '\n' && r != '\t' {
			return '�'
		}
		return r
	}, text)
}

func clamp(n, lo, hi int) int { return min(max(n, lo), hi) }
