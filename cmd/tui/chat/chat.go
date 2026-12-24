package chat

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

type Preferences struct {
	HideThinking, Verbose, History, WordWrap bool
}

// A refresh performs I/O off the UI thread and returns a commit to run
// only while the turn worker is idle.
type SessionRefresh func(context.Context) func() SessionState

type State struct {
	SessionState
	Preferences
	InitialSuggestion Suggest
	InitialAllocation SessionRefresh
	DiscoverAccount   SessionRefresh
}

type SessionState struct {
	Permissions          *agent.ApprovalState
	SuppressThinking     bool
	Model, Dir, Reviewer string
	ReviewerPending      bool
	ThinkingEffort       string
	Context              int
	MultiModal           bool
	Commands             Catalog
}

type Input struct {
	Text           string
	Command        Invocation
	Images         []api.ImageData
	ThinkingEffort string
}

type Reply struct {
	State SessionState
	Result
	RefreshAllocation SessionRefresh
}

type Result struct {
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
	m.transcript.load(nil)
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
	pendingEffort    string
	suggestion       *suggestionRequest
	pendingAccount   accountMsg
	allocation       *allocationRequest
}

func Run(ctx context.Context, state State, initial []api.Message, exec Execute) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	m := &chatModel{
		ctx: ctx, exec: exec, state: state,
		composer:   newComposer(state.History),
		transcript: transcript{tmux: os.Getenv("TMUX") != ""},
		layout:     newLayout(80, 24),
	}
	if len(initial) != 0 {
		m.state.InitialSuggestion = nil
	}
	m.loadTranscript(initial)
	output := &inlineOutput{File: os.Stdout}
	opts := []tea.ProgramOption{tea.WithContext(ctx), tea.WithoutSignalHandler(), tea.WithOutput(output)}
	if interactiveTerminal() {
		output.kitty = kittyTerminal()
		opts = append(opts, tea.WithInput(&keyInput{File: os.Stdin, kitty: output.kitty}))
	}
	_, err := tea.NewProgram(m, opts...).Run()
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
	header := m.transcript.printBlock(m.layout, chatHeaderStyle.Render("Ollama")+"  "+tui.TerminalText(m.state.Model)+"\n"+chatMetaStyle.Render(tui.TerminalText(m.state.Dir))+"\n")
	suggest := m.requestSuggestion(m.state.InitialSuggestion)
	m.state.InitialSuggestion = nil
	var account, allocation tea.Cmd
	if discover := m.state.DiscoverAccount; discover != nil {
		account = func() tea.Msg { return accountMsg(discover(m.ctx)) }
		m.state.DiscoverAccount = nil
	}
	if suggest == nil {
		allocation = m.refreshAllocation(m.state.InitialAllocation)
	}
	return tea.Batch(header, suggest, account, allocation)
}

type accountMsg func() SessionState

type allocationRequest struct{ cancel context.CancelFunc }

type allocationMsg struct {
	request *allocationRequest
	commit  func() SessionState
}

func (m *chatModel) refreshAllocation(refresh SessionRefresh) tea.Cmd {
	m.state.InitialAllocation = nil
	if refresh == nil {
		return nil
	}
	ctx, cancel := context.WithCancel(m.ctx)
	request := &allocationRequest{cancel: cancel}
	m.allocation = request
	return func() tea.Msg {
		defer cancel()
		return allocationMsg{request, refresh(ctx)}
	}
}

func (m *chatModel) start(in Input) tea.Cmd {
	m.state.InitialAllocation = nil
	if m.allocation != nil {
		m.allocation.cancel()
		m.allocation = nil
	}
	m.dismissSuggestion()
	m.notice = ""
	in.ThinkingEffort, m.pendingEffort = m.pendingEffort, ""
	work, _ := in.Command.(Work)
	var before tea.Cmd
	if work.BeforeStart != nil {
		before = work.BeforeStart.apply(m)
	}
	if !work.Picker {
		m.transcript.live.status = "Working…"
	}
	m.turn = startTurn(m.ctx, m.exec, in)
	if before != nil {
		return tea.Sequence(before, m.turn.wait())
	}
	return m.turn.wait()
}

func (m *chatModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch v := msg.(type) {
	case suggestionMsg:
		if v.request == m.suggestion && v.request != nil {
			m.suggestion = nil
			m.composer.suggestion = v.text
		}
		return m, m.refreshAllocation(m.state.InitialAllocation)
	case allocationMsg:
		if m.allocation == v.request && m.turn == nil {
			m.allocation = nil
			m.state.SessionState = v.commit()
		}
	case accountMsg:
		if m.turn != nil {
			m.pendingAccount = v
		} else {
			m.state.SessionState = v()
		}
	case tea.WindowSizeMsg:
		m.layout = newLayout(v.Width, v.Height)
		if m.transcript.history != nil {
			m.layoutHistory()
			return m, nil
		}
		if reader := m.transcript.toolView; reader != nil {
			reader.reflow(m.layout)
		}
		return m, m.transcript.reflow(m.state, m.layout)
	case tea.MouseMsg:
		m.scrollWheel(v)
	case tea.KeyMsg:
		return m, m.key(v)
	case api.ChatRequest:
		m.turn.request = &v
		if m.turn.ctx.Err() != nil {
			return m, m.turn.wait()
		}
		a := &modelActivity{started: time.Now()}
		m.transcript.live.activity = a
		m.transcript.live.status = "Working…"
		if m.transcript.live.verifying {
			m.transcript.live.status = "Verifying…"
		}
		return m, tea.Batch(m.turn.wait(), a.tick(300*time.Millisecond))
	case activityTick:
		if a := m.transcript.live.activity; a != nil && a == v.request {
			a.elapsed = v.at.Sub(a.started)
			return m, a.tick(activityInterval)
		}
	case reviewerMsg:
		m.state.Reviewer, m.state.Context = v.reviewer, v.window
		m.state.ReviewerPending = false
		return m, m.turn.wait()
	case approvalMsg:
		if m.turn.ctx.Err() == nil {
			m.transcript.live.activity = nil
			closeViewer := m.transcript.closeReader()
			m.overlay = overlay{approval: newApprovalPrompt(v)}
			return m, tea.Sequence(closeViewer, m.turn.wait())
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
		if m.state.Model != v.reply.State.Model {
			m.pendingEffort = ""
			m.overlay = overlay{}
		}
		m.state.SessionState = v.reply.State
		if m.pendingAccount != nil {
			m.state.SessionState = m.pendingAccount()
			m.pendingAccount = nil
		}
		m.overlay.approval = nil
		m.notice = ""
		var closeViewer, action tea.Cmd
		if v.err == nil && v.reply.Action != nil {
			closeViewer = m.transcript.closeReader()
		}
		finish := m.transcript.finish(v.reply.Text, v.err, m.state, m.layout)
		if v.err == nil && v.reply.Action != nil {
			action = v.reply.Action.apply(m)
		}
		m.turn = nil
		return m, tea.Batch(tea.Sequence(closeViewer, finish, action), m.refreshAllocation(v.reply.RefreshAllocation))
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
	if p := m.transcript.page; p != nil {
		p.move(-delta, m.layout)
		return
	}
	if v := m.transcript.toolView; v != nil {
		v.move(-delta, m.layout)
		return
	}
	if p := m.overlay.approval; p != nil {
		p.offset = clamp(p.offset-delta, 0, p.maxOffset)
		return
	}
	if h := m.transcript.history; h != nil {
		h.scroll = clamp(h.scroll+delta, 0, h.limit())
	} else if live := &m.transcript.live; live.screen == liveReader {
		page, _ := m.liveViewport(len(m.composer.box(m.layout, false)))
		live.scroll = clamp(live.scroll+delta, 0, max(0, len(live.lines)-max(1, page)))
	}
}

func (m *chatModel) key(k tea.KeyMsg) tea.Cmd {
	key := shortcut(k)
	if key == "tab" && !k.Paste && m.composer.suggestion != "" && m.canSuggest() {
		m.composer.insertInputRunes([]rune(m.composer.suggestion))
		m.dismissSuggestion()
		return nil
	}
	switch key {
	case "up", "down", "left", "right":
	case "enter":
		if len(m.composer.input) != 0 {
			m.dismissSuggestion()
		}
	default:
		m.dismissSuggestion()
	}
	if m.armedKey != "" && m.armedKey != key {
		m.armedKey, m.notice = "", ""
	}
	if m.overlay.picker != nil {
		if selected := m.overlay.pickerKey(k); selected != "" {
			return m.dispatch(Input{Text: selected}, false)
		}
		return nil
	}
	if page := m.transcript.page; page != nil {
		switch k.Type {
		case tea.KeyEsc, tea.KeyCtrlC, tea.KeyEnter:
			return m.transcript.closeReader()
		}
		page.key(k, m.layout)
		return nil
	}
	if m.transcript.toolView != nil {
		return m.toolViewKey(k)
	}
	if key == "ctrl+o" && m.overlay.approval == nil && (m.turn == nil || m.turn.ctx.Err() == nil) {
		return m.openToolView()
	}
	if m.transcript.history != nil {
		return m.transcript.historyKey(k)
	}

	running := m.turn != nil
	if running && (key == "esc" || key == "ctrl+c") {
		m.turn.cancel()
		m.transcript.live.activity = nil
		m.transcript.live.status = ""
		m.overlay.approval = nil
		m.notice = "Stopping…"
		return nil
	}
	if m.overlay.approval != nil || key == "shift+tab" {
		if m.permissionKey(k) {
			m.transcript.live.status = "Working…"
		}
		return nil
	}
	if running {
		switch key {
		case "ctrl+home", "ctrl+end", "pgup", "pgdown":
			page, _ := m.liveViewport(len(m.composer.box(m.layout, false)))
			m.transcript.liveKey(key, page)
			return nil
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
	case "ctrl+home", "pgup":
		return m.openHistory(key)
	case "ctrl+l":
		m.transcript.recent = nil
		return tea.ClearScreen
	case "ctrl+r":
		return m.dispatch(Input{Text: "/model"}, false)
	case "ctrl+g", "ctrl+t":
		cmd, notice := openExternal(key, m.state.Dir)
		m.notice = notice
		return cmd
	case "enter":
		return m.submit()
	default:
		if !running || m.turn.ctx.Err() == nil {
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
	if raw == "" || m.turn != nil && !strings.HasPrefix(raw, "/") {
		return nil
	}
	if m.composer.completeInput(m.state) {
		return nil
	}
	return m.dispatch(m.composer.submission(raw), true)
}

func clamp(n, lo, hi int) int { return min(max(n, lo), hi) }
