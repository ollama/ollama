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

func (c Catalog) help() string {
	var b strings.Builder
	for _, cmd := range c {
		names := strings.Join(append([]string{cmd.Name}, cmd.Aliases...), " ")
		fmt.Fprintf(&b, "%-18s  %s\n", names, cmd.Description)
	}
	return strings.TrimSuffix(b.String(), "\n")
}

// Local handlers only see values captured on the event loop.
type Snapshot struct {
	Preferences
	Request                       *api.ChatRequest
	Width                         int
	Model, Reviewer, Effort, Help string
	Mode, EffectiveMode           agent.ApprovalMode
	SuppressThinking              bool
}

func (s State) Snapshot() Snapshot {
	v := Snapshot{Preferences: s.Preferences, Model: s.Model, Reviewer: s.Reviewer, Effort: s.ThinkingEffort, SuppressThinking: s.SuppressThinking, Help: s.Commands.help()}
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
	Picker      bool
	BeforeStart ReplyAction
}

type InteractiveWork func(context.Context, agent.ApprovalPrompter) (Result, error)

func (InteractiveWork) invocation() {}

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
	m.state.Preferences, m.notice = d.Preferences, d.Notice
	if before.WordWrap != d.WordWrap || before.HideThinking != d.HideThinking {
		return m.transcript.reflow(m.state, m.layout)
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
	return Notice("Model effort " + effort + " for the next request").apply(m)
}

type CopyAnswer struct{}

func (CopyAnswer) apply(m *chatModel) tea.Cmd {
	if m.transcript.lastAnswer == "" {
		return Notice("No response to copy").apply(m)
	}
	return copyCountedCmd(m.ctx, m.transcript.lastAnswer)
}

type Exit struct{}

func (Exit) apply(*chatModel) tea.Cmd { return tea.Quit }

// Picker selections and shortcuts keep the composer's existing draft.
func (m *chatModel) dispatch(in Input, fromComposer bool) tea.Cmd {
	var invocation Invocation
	if len(in.Images) == 0 {
		invocation = m.state.Commands.Resolve(in.Text)
	}
	if local, ok := invocation.(Local); ok && (!local.IdleOnly || m.turn == nil) {
		if m.turn != nil || local.WhenIdle == nil {
			return m.runLocal(local, in.Text, fromComposer)
		}
		invocation = *local.WhenIdle
	}
	if m.turn != nil {
		if invocation != nil {
			name, _ := SplitCommand(in.Text)
			m.notice = "Press enter after this response to run " + name
		}
		return nil
	}
	in.Command = invocation
	if !fromComposer {
		return m.start(in)
	}
	raw := strings.TrimSpace(string(m.composer.input))
	m.composer.reset()
	if m.state.History {
		m.composer.remember(in.Text)
	}
	return tea.Sequence(m.transcript.user(raw, m.layout), m.start(in))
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
	if fromComposer {
		m.composer.reset()
	}
	m.notice = ""
	var echo, print, action tea.Cmd
	if result.Text != "" {
		if fromComposer {
			if m.state.History {
				m.composer.remember(text)
			}
			echo = m.transcript.user(text, m.layout)
		}
		print = m.transcript.commandText(result.Text, m.layout)
		if m.transcript.live.screen == liveReader && result.Action == nil {
			name, _ := SplitCommand(text)
			action = m.openCommandPage(name, result.Text)
		}
	}
	if result.Action != nil {
		action = result.Action.apply(m)
	}
	if echo == nil && print == nil {
		return action
	}
	return tea.Sequence(echo, print, action)
}
