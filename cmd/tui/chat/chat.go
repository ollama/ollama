package chat

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
	"golang.org/x/term"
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
	InitialAllocation SessionRefresh
	DiscoverAccount   SessionRefresh
}

type SessionState struct {
	Permissions          *agent.ApprovalState
	SuppressThinking     bool
	Loaded               bool // in memory, as far as we know
	Model, Dir, Reviewer string
	ReviewerPending      bool
	ThinkingEffort       string
	DefaultEffort        string // the level the model uses when none is chosen
	Context              int
	MultiModal           bool
	Commands             Catalog
}

type Input struct {
	Text           string
	Command        Invocation
	Images         []api.ImageData
	ThinkingEffort string
	ID             int // numbers the messages sent to the model
	Back           int // the message this one replaces, with everything after it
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
	m.transcript.load(nil, m.state.WordWrap, m.header())
	m.transcript.clearScreen()
	m.sent, m.back = nil, goingBack{}
	return nil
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
	passing          bool // notice goes away by itself
	passed           int  // counts those, so only the last one's timer matters
	queued           []queuedInput
	sent             []sent
	sentID           int
	back             goingBack
	input            *keyInput
	screen           *screen
	console          *consoleInput  // on Windows
	measure          func() tea.Msg // the size of the window now
	measured         tea.WindowSizeMsg
	colors           terminalColors
	watching         watching
	pendingEffort    string
	pendingAccount   accountMsg
	allocation       *allocationRequest
	typed            time.Time    // the last key meant for the prompt
	asking           *approvalMsg // a question waiting for a pause in typing
	quitting         bool
	answered         string // the last model to reply, so it's in memory
}

func Run(ctx context.Context, state State, initial []api.Message, exec Execute) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	m := &chatModel{
		ctx: ctx, exec: exec, state: state,
		composer: newComposer(state.History),
		layout:   newLayout(80, 24),
	}
	m.transcript.size = m.layout
	m.transcript.show.thinking = !state.HideThinking
	m.transcript.wrapsBands = os.Getenv("TERM") == "xterm-ghostty"
	m.colors = readColors()
	m.loadTranscript(initial, m.header())

	options := []tea.ProgramOption{tea.WithoutRenderer(), tea.WithContext(ctx), tea.WithoutSignalHandler()}
	if m.console = newConsoleInput(); m.console != nil {
		m.input = &keyInput{from: m.console}
		options = append(options, tea.WithInput(&plainKeys{from: m.input}))
	} else if interactiveTerminal() {
		m.input = &keyInput{File: os.Stdin, kitty: kittyTerminal()}
		options = append(options, tea.WithInput(m.input))
	}
	p := tea.NewProgram(m, options...)
	m.screen, m.measure = newScreen(os.Stdout, 80, 24, func() { p.Send(frameMsg{}) }), terminalSize
	m.screen.title = "ollama - " + tui.TerminalText(filepath.Base(shortPath(m.state.Dir)))
	if m.input != nil {
		m.input.send = p.Send
		m.screen.focus, m.screen.kitty, m.screen.joins = m.console == nil, m.input.kitty, m.console == nil && vscodeTerminal()
		m.screen.ask, m.screen.wraps, m.transcript.splits = m.input.ask, m.transcript.wrapsBands, m.screen.joins
		go watchTheme(ctx, func() { p.Send(themeMsg{}) })
	}

	ended := cancelOnSignal(ctx, cancel)
	defer signal.Stop(ended)

	if err := m.screen.acquire(); err != nil {
		return err
	}
	defer m.screen.close()
	m.Update(terminalSize())
	watchSize(ctx, m.console, func() { p.Send(terminalSize()) })
	_, err := p.Run()
	m.console.pause()
	m.letGo()
	select {
	case sig := <-ended:
		endBy(sig)
	default:
	}
	return err
}

// cancelOnSignal cancels when the program is told to end. It leaves the signal in
// the channel, for when the terminal is back in order.
func cancelOnSignal(ctx context.Context, cancel func()) chan os.Signal {
	ended := make(chan os.Signal, 1)
	signal.Notify(ended, endSignals...)
	go func() {
		select {
		case sig := <-ended:
			signal.Reset(sig) // A second one doesn't wait.
			ended <- sig
			cancel()
		case <-ctx.Done():
		}
	}()
	return ended
}

// frameMsg comes when a frame that had to wait can be drawn.
type frameMsg struct{}

func terminalSize() tea.Msg {
	if width, height, err := term.GetSize(int(os.Stdout.Fd())); err == nil && width > 0 {
		return tea.WindowSizeMsg{Width: width, Height: height}
	}
	return nil
}

func interactiveTerminal() bool {
	return runtime.GOOS != "windows" && term.IsTerminal(int(os.Stdin.Fd())) && term.IsTerminal(int(os.Stdout.Fd()))
}

func kittyTerminal() bool {
	return !multiplexed() && (os.Getenv("TERM") == "xterm-kitty" || os.Getenv("KITTY_WINDOW_ID") != "")
}

// vscodeTerminal is for the one in VS Code, and in editors made from it.
func vscodeTerminal() bool { return !multiplexed() && os.Getenv("TERM_PROGRAM") == "vscode" }

// multiplexed is inside tmux or screen. They inherit what the terminal around them
// set, but they're a terminal of their own.
func multiplexed() bool { return os.Getenv("TMUX") != "" || os.Getenv("STY") != "" }

// letGo gives the terminal back, with everything that's finished on it.
func (m *chatModel) letGo() {
	m.transcript.print()
	m.screen.do(m.transcript.take()...)
	m.screen.release()
}

// handOff gives the terminal to run, which blocks, and takes it back.
func (m *chatModel) handOff(run func() error, then func(error) tea.Msg) tea.Cmd {
	return tea.Sequence(func() tea.Msg {
		m.console.pause()
		return nil
	}, tea.Exec(handedOff{m, run}, then))
}

type handedOff struct {
	m   *chatModel
	run func() error
}

func (h handedOff) Run() error {
	h.m.letGo()
	err := h.run()
	if again := h.m.screen.acquire(); err == nil {
		err = again
	}
	h.m.console.resume()
	return err
}

func (handedOff) SetStdin(io.Reader)  {}
func (handedOff) SetStdout(io.Writer) {}
func (handedOff) SetStderr(io.Writer) {}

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

func (m *chatModel) loadTranscript(messages []api.Message, before ...block) {
	m.loadSent(messages, m.transcript.load(m.state.displayMessages(messages), m.state.WordWrap, before...))
	if m.state.History {
		m.composer.loadHistory(messages)
	}
}

func (m *chatModel) Init() tea.Cmd {
	var account tea.Cmd
	if discover := m.state.DiscoverAccount; discover != nil {
		account = func() tea.Msg { return accountMsg(discover(m.ctx)) }
		m.state.DiscoverAccount = nil
	}
	return tea.Batch(account, m.refreshAllocation(m.state.InitialAllocation))
}

type accountMsg func() SessionState

// resizedMsg comes once a window has stopped changing. What was printed wraps
// again then, rather than at every step of a drag.
type resizedMsg layout

const resizeTakes = 150 * time.Millisecond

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
	m.notice = ""
	in.ThinkingEffort, m.pendingEffort = m.pendingEffort, ""
	work, _ := in.Command.(Work)
	var before tea.Cmd
	if work.BeforeStart != nil {
		before = work.BeforeStart.apply(m)
	}
	if !work.Opens {
		m.transcript.live.status = "Working…"
	}
	m.transcript.tally, m.transcript.live.since = tally{}, time.Now()
	m.turn = startTurn(m.ctx, m.exec, in, m.screen.onPanic)
	if before != nil {
		return tea.Batch(m.turn.tick(), tea.Sequence(before, m.turn.wait()))
	}
	return tea.Batch(m.turn.tick(), m.turn.wait())
}

// noticeTakes is how long a notice stays when it only confirms what was done.
const noticeTakes = 2 * time.Second

type noticeOver struct {
	number int
	text   string
}

// confirm shows a notice that goes away by itself.
func (m *chatModel) confirm(text string) { m.notice, m.passing = text, true }

func (m *chatModel) View() string { return "" } // The screen draws.

func (m *chatModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	if m.screen != nil {
		defer m.screen.onPanic()
	}
	_, cmd := m.update(msg)
	if m.passing {
		// Started here, the timer can't hold up commands that run one by one.
		m.passing = false
		m.passed++
		over := noticeOver{m.passed, m.notice}
		cmd = tea.Batch(cmd, tea.Tick(noticeTakes, func(time.Time) tea.Msg { return over }))
	}
	if m.screen == nil {
		return m, cmd
	}
	if _, typed := msg.(tea.KeyMsg); !m.transcript.asked && m.screen.ready(typed) {
		cmd = tea.Batch(cmd, m.draw())
	}
	return m, cmd
}

// draw looks at the size itself. The news of a change can come after a frame that
// moves around rows the terminal has already wrapped again.
func (m *chatModel) draw() (cmd tea.Cmd) {
	if size, ok := m.measure().(tea.WindowSizeMsg); ok && size != m.measured {
		if m.measured = size; size.Width != m.screen.width || size.Height != m.screen.height {
			_, cmd = m.update(size)
		}
	}
	t := &m.transcript
	if t.broken != nil && t.unsure && !t.elsewhere() {
		m.screen.do(append(t.take(), step{asks: true})...)
		m.screen.draw(nil, nil)
		return tea.Batch(cmd, m.asked())
	}
	rows, steps := m.frame(), t.take()
	if t.redrawing != nil && !m.input.syncs() {
		t.redrawing = nil
	}
	if t.half = t.redrawing != nil || t.half && t.elsewhere(); t.redrawing != nil {
		last := &steps[len(steps)-1]
		*last = step{over: t.redrawing.over, asks: true, redraw: true}
		cmd = tea.Batch(cmd, m.asked())
	} else if m.screen.locate && !t.elsewhere() {
		cmd = tea.Batch(cmd, m.asked())
	}
	m.screen.do(steps...)
	var shown func()
	if p := m.overlay.approval; p != nil && p.shown.Load() == 0 {
		shown = func() { p.shown.Store(time.Now().UnixNano()) }
	}
	m.screen.draw(rows, shown)
	return cmd
}

// asked is for when the terminal is about to be asked where its cursor is.
func (m *chatModel) asked() tea.Cmd {
	m.transcript.asked = true
	return tea.Tick(answerTakes, func(time.Time) tea.Msg { return noAnswerMsg{} })
}

// noAnswerMsg comes when it had long enough to answer.
type noAnswerMsg struct{}

// resize follows what the terminal did to the live rows when the window changed.
func (m *chatModel) resize(width, height int) {
	leave := 0
	drawn, known := m.input.drawn()
	if known && (width != m.screen.width || height != m.screen.height) {
		if rows := m.screen.pushed(width, height, drawn); rows > 0 {
			leave = m.transcript.keep(m.screen.live, rows)
		}
	}
	m.screen.resize(width, height, leave)
	m.transcript.lost(height)
}

func (m *chatModel) update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch v := msg.(type) {
	case noticeOver:
		if v == (noticeOver{m.passed, m.notice}) {
			m.notice = ""
		}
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
		before := m.layout.width
		if m.screen != nil {
			m.resize(v.Width, v.Height)
		}
		m.layout = newLayout(v.Width, v.Height)
		m.transcript.size = m.layout
		m.transcript.live.held = false
		m.transcript.asked = m.transcript.redrawing != nil // Another answer can be from before.
		if m.transcript.history != nil {
			m.layoutHistory()
		}
		if size := m.layout; m.transcript.done > 0 {
			m.transcript.unsure, m.transcript.resized = true, m.transcript.resized || size.width != before
			return m, tea.Tick(resizeTakes, func(time.Time) tea.Msg { return resizedMsg(size) })
		}
	case resizedMsg:
		if layout(v) != m.layout {
			return m, nil
		}
		if m.input != nil {
			m.screen.locate = true
		}
	case placeMsg:
		t, same := &m.transcript, v.width == m.screen.width && v.height == m.screen.height
		if t.asked && t.redrawing != nil {
			m.screen.goOn(t.redrawn(v))
		} else if t.asked && (same || v.width == 0) {
			t.placed(v.row, v.column > 0)
		} else if t.asked && t.broken != nil { // The news of its new size can take a while, and this can't wait.
			t.asked = false
			return m.update(tea.WindowSizeMsg{Width: v.width, Height: v.height})
		}
		t.asked = false
	case noAnswerMsg:
		if !m.input.placing() {
			m.transcript.asked = false
			if t := &m.transcript; t.redrawing != nil {
				m.screen.goOn(t.redrawn(placeMsg{row: t.redrawing.over, width: m.screen.width}))
			}
		}
	case tea.MouseMsg:
		m.scrollWheel(v)
	case tea.FocusMsg:
		m.askForColors()
	case themeMsg:
		m.watching.changed = time.Now()
		return m, m.followTheme()
	case colorTick:
		return m, m.followTheme()
	case terminalColors:
		m.recolor(v)
	case tea.KeyMsg:
		return m, m.key(v)
	case api.ChatRequest:
		m.replaceSent()
		m.turn.request = &v
		if m.turn.ctx.Err() != nil {
			return m, m.turn.wait()
		}
		m.transcript.tally, m.transcript.live.since = tally{}, time.Now()
		m.transcript.live.status = "Working…"
		if m.transcript.live.verifying {
			m.transcript.live.status = "Verifying…"
		}
		m.transcript.live.reading = m.unread(v)
		m.wait()
		return m, m.turn.wait()
	case turnTick:
		if v.turn == m.turn && m.turn != nil && m.turn.ctx.Err() == nil {
			m.transcript.tally.roll()
			m.wait()
			return m, m.turn.tick()
		}
	case reviewerMsg:
		m.state.Reviewer, m.state.Context = v.reviewer, v.window
		m.state.ReviewerPending = false
		return m, m.turn.wait()
	case approvalMsg:
		if m.turn.ctx.Err() == nil {
			m.asking = &v
			return m, tea.Batch(m.ask(), m.turn.wait())
		}
		return m, m.turn.wait()
	case askMsg:
		return m, m.ask()
	case streamFrame: // thinking or words
		m.answered = m.state.Model
		m.transcript.event(v.delta, m.state)
		if v.next != nil {
			return m, func() tea.Msg { return v.next }
		}
		return m, m.turn.wait()
	case agent.Event:
		switch v.Payload.(type) {
		case *agent.Compacted:
			if r := m.turn.replacing; r != nil {
				r.compacted = &v
				return m, m.turn.wait()
			}
		case *agent.ThinkingDelta, *agent.MessageDelta, *agent.ToolCallDetected:
			m.answered = m.state.Model
		}
		m.transcript.event(v, m.state)
		return m, m.turn.wait()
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
		m.overlay.approval, m.asking = nil, nil
		m.notice = ""
		act := v.err == nil && v.reply.Action != nil
		if act {
			m.transcript.closeReader()
		}
		m.transcript.finish(v.reply.Text, v.err, m.state)
		var action tea.Cmd
		if act {
			action = v.reply.Action.apply(m)
		}
		if v.err != nil && len(m.queued) > 0 {
			m.giveBack(m.turn.command || m.turn.replacing != nil)
		}
		if r := m.turn.replacing; r != nil {
			if len(m.composer.input) == 0 {
				m.back, m.composer.draft = goingBack{on: true, at: r.at}, r.draft
			} else {
				m.composer.dropped = r.draft
				m.leaveBack()
			}
		}
		m.turn = nil
		if m.quitting {
			return m, m.leave(tea.Quit)
		}
		if len(m.queued) > 0 {
			return m, tea.Sequence(action, m.sendQueued())
		}
		return m, tea.Batch(action, m.refreshAllocation(v.reply.RefreshAllocation))
	case pickerItemsMsg:
		if v.picker == m.overlay.picker {
			if v.err != nil {
				m.overlay = overlay{}
				m.notice = v.err.Error()
			} else {
				v.picker.SetItems(v.items, v.current)
			}
		}
	case editedMsg:
		m.watching.leaving = false
		if v.err != nil {
			m.notice = v.err.Error()
		} else {
			m.composer.replace(v.text)
		}
		return m, terminalSize
	case imageMsg:
		if !m.composer.finishPaste(v) {
			return m, nil
		}
		if v.err != nil {
			m.notice = v.err.Error()
		} else if m.notice == pastingImage && !m.composer.pasting() {
			m.notice = "Image ready, press enter to send"
		}
	case filesMsg:
		m.composer.listedFiles(v)
	case resumedMsg:
		m.watching.leaving = false
		m.transcript.leftScreen()
		return m, terminalSize
	case chatClipboardCopiedMsg:
		m.confirm(fmt.Sprintf("Copied %d characters", v.chars))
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
	if p := m.overlay.approval; p != nil {
		p.offset = clamp(p.offset-delta, 0, p.maxOffset)
		return
	}
	if h := m.transcript.history; h != nil {
		h.scroll = clamp(h.scroll+delta, 0, h.limit())
	}
}

// keyName is empty for typed words. A word can arrive in one read, and "up" or
// "enter" must not act as a key.
func keyName(k tea.KeyMsg) string {
	if k.Type == tea.KeyRunes && !k.Alt && len(k.Runes) > 1 {
		return ""
	}
	return k.String()
}

func (m *chatModel) key(k tea.KeyMsg) tea.Cmd {
	key := keyName(k)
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
			m.transcript.closeReader()
			return nil
		}
		page.key(k, m.layout)
		return nil
	}
	if (key == "ctrl+o" || key == "ctrl+t") && m.overlay.approval == nil {
		return m.toggle(key == "ctrl+o")
	}
	if m.transcript.history != nil {
		return m.transcript.historyKey(k)
	}

	running := m.turn != nil
	if running && (k.Type == tea.KeyEsc || key == "ctrl+c") {
		return m.stop()
	}
	if m.asking != nil && key == "shift+tab" {
		m.typed = time.Time{}
		return m.ask()
	}
	if m.overlay.approval != nil && !m.overlay.approval.seen() {
		return nil
	}
	if m.overlay.approval == nil {
		m.typed = time.Now()
	}
	if m.overlay.approval != nil || key == "shift+tab" {
		if !running || m.turn.ctx.Err() == nil {
			m.notice = ""
		}
		if m.permissionKey(k) {
			m.transcript.live.status = "Working…"
		}
		return nil
	}
	if running {
		switch key {
		case "up":
			if len(m.queued) > 0 && len(m.composer.input) == 0 {
				m.unqueue()
				return nil
			}
		}
	}
	switch key {
	case "ctrl+c", "ctrl+d":
		if len(m.composer.input) > 0 {
			if key == "ctrl+c" {
				m.composer.drop()
				m.notice = ""
				m.leaveBack()
			}
			return nil
		}
		if m.armedKey == key {
			return Exit{}.apply(m)
		}
		m.armedKey, m.notice = key, "Press "+key+" again to quit"
	case "esc", "alt+esc":
		// Bubble Tea decodes two Esc presses in the same read as Alt+Esc.
		typed := len(m.composer.input) > 0
		switch {
		case m.back.on:
			m.composer.reset()
			m.leaveBack()
			return nil
		case !typed && len(m.sent) == 0:
			return nil
		case !k.Alt && m.armedKey != key:
			m.armedKey, m.notice = key, "Press esc again to clear"
			if !typed {
				m.notice = "Press esc again to edit your last message"
			}
			return nil
		}
		m.armedKey, m.notice = "", ""
		if !typed {
			m.goBack(len(m.sent) - 1)
			return nil
		}
		m.composer.drop()
	case "ctrl+l":
		m.transcript.leftScreen()
		m.transcript.clearScreen()
	case "ctrl+r":
		return m.dispatch(Input{Text: "/model"}, false)
	case "ctrl+g":
		cmd, err := m.editPrompt()
		if err != nil {
			m.notice = err.Error()
		}
		return cmd
	case "ctrl+v", "alt+v":
		if !m.state.MultiModal {
			m.notice = tui.TerminalText(m.state.Model) + " can’t see images"
			return nil
		}
		m.notice = ""
		return m.composer.pasteImage(m.ctx)
	case "ctrl+z":
		if runtime.GOOS == "windows" {
			return nil // It has nothing to come back with.
		}
		return m.leave(m.handOff(suspend, func(error) tea.Msg { return resumedMsg{} }))
	case "enter":
		return m.submit()
	default:
		if !running || m.turn.ctx.Err() == nil {
			m.notice = ""
		}
		if delta := map[string]int{"up": -1, "ctrl+p": -1, "down": 1, "ctrl+n": 1}[key]; m.back.on && delta != 0 {
			if m.composer.moveCompletion(m.state, delta) || m.composer.moveInputCursorVertical(delta) {
				return nil
			}
			m.moveBack(delta)
			return nil
		}
		if err := m.composer.edit(k, m.state); err != nil {
			m.notice = err.Error()
		}
		return m.composer.listFiles(m.ctx, m.state.Dir)
	}
	return nil
}

func (m *chatModel) stop() tea.Cmd {
	m.turn.cancel()
	m.transcript.live.status = ""
	m.overlay.approval, m.asking = nil, nil
	m.notice = "Stopping…"
	return nil
}

const (
	typingPause = time.Second
	answerAfter = 400 * time.Millisecond
)

type (
	askMsg     struct{}
	resumedMsg struct{}
)

// ask shows a question once the person stops typing. A key meant for the prompt
// must never answer it.
func (m *chatModel) ask() tea.Cmd {
	if m.asking == nil {
		return nil
	}
	if wait := typingPause - time.Since(m.typed); wait > 0 || m.overlay.picker != nil {
		return tea.Tick(max(wait, 100*time.Millisecond), func(time.Time) tea.Msg { return askMsg{} })
	}
	m.transcript.closeReader()
	m.overlay = overlay{approval: newApprovalPrompt(*m.asking)}
	m.asking = nil
	return nil
}

func (m *chatModel) submit() tea.Cmd {
	raw := strings.TrimSpace(string(m.composer.input))
	if raw == "" {
		return nil
	}
	if m.turn != nil && m.back.on {
		return nil
	}
	if m.composer.pasting() {
		m.notice = pastingImage
		return nil
	}
	if m.composer.completeInput(m.state) {
		return nil
	}
	return m.dispatch(m.composer.submission(raw), true)
}

func clamp(n, lo, hi int) int { return min(max(n, lo), hi) }
