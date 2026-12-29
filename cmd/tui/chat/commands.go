package chat

import (
	"context"
	"os"
	"regexp"
	"slices"
	"strings"
	"unicode"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

type Command struct {
	Name, Description  string
	Aliases, Arguments []string
	Resolve            func(name, arg string) Invocation
}

type Catalog []Command

func (c Catalog) lookup(name string) Command {
	for _, cmd := range c {
		if cmd.Name == name || slices.Contains(cmd.Aliases, name) {
			return cmd
		}
	}
	return Command{}
}

func SplitCommand(text string) (string, string) {
	text = strings.TrimSpace(text)
	i := strings.IndexFunc(text, unicode.IsSpace)
	if i < 0 {
		return text, ""
	}
	return text[:i], strings.TrimSpace(text[i:])
}

func (c Catalog) Resolve(text string) Invocation {
	name, arg := SplitCommand(text)
	cmd := c.lookup(name)
	if cmd.Resolve == nil {
		return nil
	}
	return cmd.Resolve(cmd.Name, arg)
}

// Local handlers only see values captured on the event loop.
type Snapshot struct {
	Preferences
	Request                 *api.ChatRequest
	Width                   int
	Model, Reviewer, Effort string
	Mode, EffectiveMode     agent.ApprovalMode
	SuppressThinking        bool
}

func (s State) Snapshot() Snapshot {
	v := Snapshot{Preferences: s.Preferences, Model: s.Model, Reviewer: s.Reviewer, Effort: s.ThinkingEffort, SuppressThinking: s.SuppressThinking}
	if s.Permissions != nil {
		v.Mode = s.Permissions.Mode()
		v.EffectiveMode = s.Permissions.EffectiveMode(s.Reviewer != "")
	}
	return v
}

type Invocation interface{ invocation() }

type Local struct {
	Run      func(Snapshot) Result
	IdleOnly bool
	WhenIdle *Work
}

type Work struct {
	Run         func(context.Context) (Result, error)
	Opens       bool // It shows something to look at, and prints nothing.
	BeforeStart ReplyAction
}

// Skills enter the normal model turn with its event sink and approval prompter.
type Skill struct{ Name, Prompt string }

func (Local) invocation() {}
func (Work) invocation()  {}
func (Skill) invocation() {}

type Notice string

func (n Notice) apply(m *chatModel) tea.Cmd {
	m.notice = string(n)
	return nil
}

type DisplayChange struct {
	Preferences
	Notice string
}

func (d DisplayChange) apply(m *chatModel) tea.Cmd {
	before := m.state.Preferences
	m.state.Preferences = d.Preferences
	m.confirm(d.Notice)
	m.transcript.show.thinking, m.transcript.stale = !d.HideThinking, before.HideThinking != d.HideThinking
	if before.WordWrap != d.WordWrap || before.HideThinking != d.HideThinking {
		return tea.Sequence(m.transcript.print(), m.transcript.reflow(m.state, m.layout))
	}
	return nil
}

type CyclePermissions struct{}

func (CyclePermissions) apply(m *chatModel) tea.Cmd {
	m.cyclePermissions()
	return nil
}

func (m *chatModel) cyclePermissions() agent.ApprovalMode {
	if m.turn != nil {
		m.turn.permissionsEdited = true
	}
	return m.state.Permissions.Cycle(m.state.Reviewer != "")
}

type PermissionMode agent.ApprovalMode

func (mode PermissionMode) apply(m *chatModel) tea.Cmd {
	if m.state.Permissions != nil {
		m.state.Permissions.SetMode(agent.ApprovalMode(mode))
		if m.turn != nil {
			m.turn.permissionsEdited = true
		}
	}
	return nil
}

// A reviewer lookup can finish after a newer Shift+Tab or /reviewer choice.
type ReviewerSelected struct{}

func (ReviewerSelected) apply(m *chatModel) tea.Cmd {
	policy := m.state.Permissions
	if m.turn == nil || !m.turn.permissionsEdited {
		policy.SetMode(agent.ApprovalModeAuto)
	}
	mode := policy.EffectiveMode(m.state.Reviewer != "")
	text := "Approval mode: " + mode.String()
	if mode == agent.ApprovalModeAuto {
		text += " · reviewer " + m.state.Reviewer
	}
	return m.transcript.commandText(text, m.layout)
}

type NextEffort string

func (effort NextEffort) apply(m *chatModel) tea.Cmd {
	m.pendingEffort = string(effort)
	return nil
}

type CopyAnswer struct{}

func (CopyAnswer) apply(m *chatModel) tea.Cmd {
	if m.transcript.lastAnswer == "" {
		return Notice("No response to copy").apply(m)
	}
	return copyCountedCmd(m.ctx, m.transcript.lastAnswer)
}

type Exit struct{}

// Exit stops the answer first, so what it did so far is on screen.
func (Exit) apply(m *chatModel) tea.Cmd {
	if m.turn == nil || m.quitting {
		return m.leave(tea.Quit)
	}
	m.quitting = true
	return m.stop()
}

// Picker selections and shortcuts keep the composer's existing draft.
func (m *chatModel) dispatch(in Input, fromComposer bool) tea.Cmd {
	if len(in.Images) == 0 {
		in.Command = m.state.Commands.Resolve(in.Text)
	}
	if m.back.on && fromComposer && !toModel(in.Command) {
		return tea.Sequence(m.leaveBack(), m.dispatch(in, true))
	}
	if name, _ := SplitCommand(in.Text); in.Command == nil && mistyped(name) {
		m.notice = "No command " + name
		return nil
	}
	var d draft
	if fromComposer {
		d = m.composer.draft
		m.composer.reset()
	}
	local, ok := in.Command.(Local)
	if m.turn != nil && (!ok || local.IdleOnly) {
		if !fromComposer {
			d.input = []rune(in.Text)
		}
		m.queued = append(m.queued, queuedInput{d, in})
		return nil
	}
	return m.begin(in, d)
}

// begin runs an input that's ready, without disturbing a newer draft.
func (m *chatModel) begin(in Input, d draft) tea.Cmd {
	if local, ok := in.Command.(Local); ok {
		if m.turn != nil || local.WhenIdle == nil {
			return m.runLocal(local, in.Text, len(d.input) > 0)
		}
		in.Command = *local.WhenIdle
	}
	if len(d.input) == 0 {
		return m.start(in)
	}
	if m.state.History {
		m.composer.remember(in.Text)
	}
	if work, ok := in.Command.(Work); ok && work.Opens {
		return m.start(in)
	}
	if !toModel(in.Command) {
		return tea.Sequence(m.transcript.user(strings.TrimSpace(string(d.input)), m.layout), m.start(in))
	}
	m.sentID++
	in.ID = m.sentID
	if m.back.on {
		in.Back = m.sent[m.back.at].id
		start := m.start(in)
		m.turn.replacing = &replacement{at: m.back.at, draft: d}
		m.back = goingBack{}
		return start
	}
	return tea.Sequence(m.send(d), m.start(in))
}

var commandName = regexp.MustCompile(`^/[a-z][a-z_-]*$`)

// mistyped is a command that doesn't exist, rather than a message about a path.
func mistyped(name string) bool {
	if !commandName.MatchString(name) {
		return false
	}
	_, err := os.Stat(name)
	return err != nil
}

// toModel reports whether the model gets a message, rather than a command
// running here.
func toModel(invocation Invocation) bool {
	_, skill := invocation.(Skill)
	return invocation == nil || skill
}

func (m *chatModel) runLocal(local Local, text string, fromComposer bool) tea.Cmd {
	snapshot := m.state.Snapshot()
	snapshot.Width = m.layout.width
	if m.turn != nil {
		snapshot.Request = m.turn.request
	}
	if m.pendingEffort != "" {
		snapshot.Effort = m.pendingEffort
	}
	result := local.Run(snapshot)
	m.notice = ""
	var echo, print, action tea.Cmd
	// Above an answer that fills the screen, nobody would see it.
	if m.turn != nil && result.Text != "" && m.transcript.viewRows+strings.Count(result.Text, "\n")+1 >= m.layout.height {
		output := tui.TerminalText(result.Text)
		return m.openPage(tui.TerminalText(text), "Command output", func(width int) []string {
			return strings.Split(ansi.Wrap(output, width, ""), "\n")
		})
	}
	if result.Text != "" {
		if fromComposer {
			if m.state.History {
				m.composer.remember(text)
			}
			echo = m.transcript.user(text, m.layout)
		}
		print = m.transcript.commandText(result.Text, m.layout)
	}
	if result.Action != nil {
		action = result.Action.apply(m)
	}
	if echo == nil && print == nil {
		return action
	}
	return tea.Sequence(echo, print, action)
}
