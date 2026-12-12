package chat

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

type State struct {
	Permissions                                          *agent.ApprovalState
	SuppressThinking                                     bool
	Model, Dir, Reviewer                                 string
	Context                                              int
	MultiModal, HideThinking, Verbose, History, WordWrap bool
	Commands                                             []Command
}

type Input struct {
	Text   string
	Images []api.ImageData
}

type Reply struct {
	State  State
	Text   string
	Action ReplyAction
}

// A command can request one terminal action, applied on the UI goroutine.
type ReplyAction interface {
	apply(*chatModel) tea.Cmd
}

type Load []api.Message

func (messages Load) apply(m *chatModel) tea.Cmd {
	m.loadTranscript(messages)
	return nil
}

type Clear struct{}

func (Clear) apply(m *chatModel) tea.Cmd {
	m.transcript = transcript{}
	return tea.ClearScreen
}

// Execute runs on a worker. The UI owns the terminal and serializes commands,
// streamed events, approval decisions, and the final state of each turn.
type Execute func(context.Context, Input, agent.EventSink, agent.ApprovalPrompter) (Reply, error)

type chatModel struct {
	ctx   context.Context //nolint:containedctx // Bubble Tea callbacks start workers under the terminal session lifetime.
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
	_, err := tea.NewProgram(m, tea.WithOutput(&inlineOutput{File: os.Stdout}), tea.WithContext(ctx), tea.WithoutSignalHandler()).Run()
	return err
}

// --hidethinking hides reasoning in the transcript and preview while preserving the model history.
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
	return m.layout.printBlock(chatHeaderStyle.Render("Ollama") + "  " + tui.TerminalText(m.state.Model) + "\n" + chatMetaStyle.Render(tui.TerminalText(m.state.Dir)) + "\n")
}

func (m *chatModel) start(in Input) tea.Cmd {
	m.notice = ""
	if !m.state.opensPicker(in.Text) {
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
		// Display settings belong to the event loop and can change mid-turn.
		v.reply.State.History = m.state.History
		v.reply.State.Verbose = m.state.Verbose
		v.reply.State.WordWrap = m.state.WordWrap
		m.state = v.reply.State
		m.notice = ""
		m.overlay = overlay{}
		var action tea.Cmd
		if v.err == nil && v.reply.Action != nil {
			action = v.reply.Action.apply(m)
		}
		return m, tea.Sequence(m.transcript.finish(v.reply.Text, v.err, m.layout), action)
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
		case "ctrl+d", "ctrl+r", "ctrl+l", "ctrl+g", "ctrl+t":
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
		if running && m.turn.ctx.Err() == nil {
			m.notice = ""
		}
		if err := m.composer.edit(k, m.state); err != nil {
			m.notice = err.Error()
		}
	}
	return nil
}

func (m *chatModel) submit() tea.Cmd {
	raw := strings.TrimSpace(string(m.composer.input))
	if strings.HasPrefix(raw, "/") && m.composer.completeInput(m.state) {
		return nil
	}
	name, arg, _ := strings.Cut(raw, " ")
	command := m.state.command(name)
	if command.Apply != nil && command.Apply(&m.state, strings.TrimSpace(arg)) {
		m.composer.reset()
		m.notice = ""
		return m.transcript.reflow(m.state, m.layout)
	}
	if m.turn != nil && m.state.command(raw).Local != CopyAnswer {
		if command.Name != "" {
			m.notice = "Press enter after this response to run " + name
		}
		return nil
	}
	raw, in := m.composer.take(m.state)
	if raw == "" {
		return nil
	}
	switch m.state.command(raw).Local {
	case Quit:
		return tea.Quit
	case CopyAnswer:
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

func clamp(n, lo, hi int) int { return min(max(n, lo), hi) }
