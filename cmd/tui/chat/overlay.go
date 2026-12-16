package chat

import (
	"slices"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

type overlay struct {
	approval *approvalPrompt
	page     *textPage
	picker   *tui.SelectorModel
	command  string
}

type pickerItemsMsg struct {
	picker  *tui.SelectorModel
	current string
	items   []tui.SelectItem
	err     error
}

type SystemPrompt string

func (p SystemPrompt) apply(m *chatModel) tea.Cmd {
	text := tui.TerminalText(string(p))
	if text == "" {
		text = "No system prompt"
	}
	return m.overlay.openReader("System prompt", "Current system instructions", func(width int) []string {
		return strings.Split(ansi.Wrap(text, width, ""), "\n")
	})
}

type Preview struct {
	Request  api.ChatRequest
	Estimate int
}

func (p Preview) apply(m *chatModel) tea.Cmd {
	p.Request.Messages = m.state.displayMessages(p.Request.Messages)
	debug := &chatPromptDebug{request: p.Request, tokens: p.Estimate, window: m.state.Context}
	return m.overlay.openReader("Prompt", "Request preview", debug.promptDebugLines)
}

func (o *overlay) openReader(title, subtitle string, lines func(int) []string) tea.Cmd {
	if o.fullscreen() {
		return nil
	}
	o.page = &textPage{title: title, subtitle: subtitle, lines: lines, alternate: true}
	return enterReader()
}

type Picker struct {
	Command, Title, Current string
	Items                   []tui.SelectItem
	RefreshItems            func() ([]tui.SelectItem, error)
}

func (p Picker) apply(m *chatModel) tea.Cmd {
	if m.overlay.fullscreen() {
		return nil
	}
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
	return o.picker != nil || o.page != nil
}

func (o *overlay) view(l layout) string {
	if o.page != nil {
		return o.page.render(l)
	}
	return o.picker.RenderCompactContent(max(2, min(9, l.height-6)))
}

func (o *overlay) key(k tea.KeyMsg, l layout) (string, tea.Cmd) {
	if o.page != nil {
		switch k.Type {
		case tea.KeyEsc, tea.KeyCtrlC, tea.KeyEnter:
			alternate := o.page.alternate
			o.page = nil
			if alternate {
				return "", leaveReader()
			}
		default:
			o.page.key(k, l)
		}
		return "", nil
	}
	switch k.String() {
	case "esc", "ctrl+c":
		*o = overlay{}
	case "enter":
		if item, ok := o.picker.SelectedItem(); ok {
			arg := item.Value
			if arg == "" {
				arg = item.Name
			}
			command := o.command + " " + arg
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
func (m *chatModel) permissionKey(k tea.KeyMsg) bool {
	o, s := &m.overlay, m.state
	var decision *agent.Approval
	if k.Type == tea.KeyShiftTab && s.Permissions != nil && !k.Paste {
		if o.approval != nil && len(approvalScopes(o.approval.req)) == 0 {
			return false
		}
		if m.cyclePermissions() == agent.ApprovalModeFull && o.approval != nil {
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

type textPage struct {
	title, subtitle string
	lines           func(width int) []string
	scroll          int
	alternate       bool
}

func commandPage(name, text string) *textPage {
	text = tui.TerminalText(text)
	return &textPage{title: name, subtitle: "Command output", lines: func(width int) []string {
		return strings.Split(ansi.Hardwrap(text, width, true), "\n")
	}}
}

func (m *textPage) move(delta int, l layout) {
	limit := max(0, len(m.lines(l.width))-l.height+4)
	m.scroll = clamp(clamp(m.scroll, 0, limit)+delta, 0, limit)
}

func (m *textPage) key(k tea.KeyMsg, l layout) {
	page := max(1, l.height-4)
	switch k.Type {
	case tea.KeyUp, tea.KeyCtrlP:
		m.move(-1, l)
	case tea.KeyDown, tea.KeyCtrlN:
		m.move(1, l)
	case tea.KeyPgUp:
		m.move(-page, l)
	case tea.KeyPgDown:
		m.move(page, l)
	case tea.KeyHome, tea.KeyCtrlHome:
		m.scroll = 0
	case tea.KeyEnd, tea.KeyCtrlEnd:
		m.move(len(m.lines(l.width)), l)
	}
}

func (m *textPage) render(l layout) string {
	width, height := l.width, l.height
	header := []string{
		chatPickerTitleStyle.Render(m.title),
		chatPickerMetaStyle.Render(m.subtitle),
		"",
	}
	footer := chatPickerMetaStyle.Render("enter/esc close • ↑/↓ scroll • pgup/pgdn page")
	bodyHeight := max(0, height-len(header)-1)
	body := m.lines(width)
	maxScroll := max(0, len(body)-bodyHeight)
	scroll := clamp(m.scroll, 0, maxScroll)
	if bodyHeight < len(body) {
		body = body[scroll:min(len(body), scroll+bodyHeight)]
	}

	lines := slices.Clone(header)
	lines = append(lines, body...)
	for len(lines) < height-1 {
		lines = append(lines, "")
	}
	lines = append(lines, footer)
	return renderFrameLines(lines, width, height)
}
