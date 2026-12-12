package chat

import (
	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

// Pickers and previews open after a command finishes. Only an approval
// can interrupt an active turn and return an answer to its worker.
type overlay struct {
	approval *approvalPrompt
	preview  *chatPromptDebug
	picker   *tui.SelectorModel
	command  string
}

type pickerItemsMsg struct {
	picker  *tui.SelectorModel
	current string
	items   []tui.SelectItem
	err     error
}

type Preview struct {
	Request  api.ChatRequest
	Estimate int
}

func (p Preview) apply(m *chatModel) tea.Cmd {
	p.Request.Messages = m.state.displayMessages(p.Request.Messages)
	m.overlay.preview = &chatPromptDebug{request: p.Request, tokens: p.Estimate, window: m.state.Context}
	return enterReader()
}

type Picker struct {
	Command, Title, Current string
	Items                   []tui.SelectItem
	RefreshItems            func() ([]tui.SelectItem, error)
}

func (p Picker) apply(m *chatModel) tea.Cmd {
	picker := tui.NewModelSelectorModel(p.Title, p.Items, p.Current, "")
	m.overlay.picker, m.overlay.command = &picker, p.Command
	if p.RefreshItems == nil {
		return nil
	}
	return func() tea.Msg {
		items, err := p.RefreshItems()
		return pickerItemsMsg{picker: &picker, current: p.Current, items: items, err: err}
	}
}

func (o *overlay) fullscreen() bool {
	return o.picker != nil || o.preview != nil
}

func (o *overlay) view(l layout) string {
	if o.preview != nil {
		return o.preview.render(l)
	}
	return o.picker.RenderCompactContent(max(2, min(9, l.height-6)))
}

func (o *overlay) key(k tea.KeyMsg, l layout) (string, tea.Cmd) {
	if o.preview != nil {
		switch k.Type {
		case tea.KeyEsc, tea.KeyCtrlC, tea.KeyEnter:
			o.preview = nil
			return "", leaveReader()
		default:
			o.preview.key(k, l)
		}
		return "", nil
	}
	switch k.String() {
	case "esc", "ctrl+c":
		*o = overlay{}
	case "enter":
		if item, ok := o.picker.SelectedItem(); ok {
			command := o.command + " " + item.Name
			*o = overlay{}
			return command, nil
		}
	default:
		o.picker.UpdateNavigation(k)
	}
	return "", nil
}

// A home-folder confirmation has no grantable scope. It must always get
// an explicit answer, even if Shift+Tab would otherwise switch to Full.
func (o *overlay) permissionKey(k tea.KeyMsg, s State) bool {
	var decision *agent.Approval
	if k.Type == tea.KeyShiftTab && s.Permissions != nil && !k.Paste {
		if o.approval != nil && len(approvalScopes(o.approval.req)) == 0 {
			return false
		}
		if s.Permissions.Cycle(s.Reviewer != "") == agent.ApprovalModeFull && o.approval != nil {
			decision = &agent.Approval{Decision: agent.ApproveOnce}
		}
	} else if o.approval != nil {
		decision = o.approval.choose(k)
	}
	if decision == nil {
		return false
	}
	o.approval.answer <- *decision
	o.approval = nil
	return true
}
