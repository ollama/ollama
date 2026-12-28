package chat

import (
	"context"
	"fmt"
	"os"
	"strings"
	"sync/atomic"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
	"github.com/ollama/ollama/internal/fileedit"
)

type approvalChoice struct {
	label    string
	decision agent.Approval
}

type toolApproval struct {
	review *agent.ReviewDecision
	manual string
}

func (a toolApproval) lines(width int) []string {
	var lines []string
	if a.review != nil && a.review.Outcome != "deny" { // A denial is always shown.
		lines = reviewLines(a.review, width)
	}
	if a.manual != "" {
		lines = append(lines, styledRows(a.manual, width, chatMetaStyle)...)
	}
	return lines
}

type approvalPrompt struct {
	approvalMsg
	choices                         []approvalChoice
	cursor, offset, page, maxOffset int

	shown atomic.Int64 // when the person could first see it

	detail []string // for a width and a theme: comparing a long file takes a while
	width  int
	dark   bool
}

func newApprovalPrompt(msg approvalMsg) *approvalPrompt {
	p := &approvalPrompt{approvalMsg: msg}
	if msg.trustDir != "" {
		p.choices = []approvalChoice{
			{"No, exit", agent.Approval{Decision: agent.DenyAndContinue}},
			{"Yes, I trust this folder", agent.Approval{Decision: agent.ApproveOnce}},
		}
		return p
	}
	p.choices = append(p.choices, approvalChoice{"Yes", agent.Approval{Decision: agent.ApproveOnce}})
	if scopes := approvalScopes(msg.req); len(scopes) > 0 {
		p.choices = append(p.choices, approvalChoice{approvalScopeLabel(msg.req), agent.Approval{Decision: agent.ApproveScopes(scopes)}})
	}
	p.choices = append(p.choices, approvalChoice{"No", agent.Approval{Decision: agent.DenyAndContinue, Reason: "The user declined this action."}})
	return p
}

func approvalScopeLabel(req agent.ApprovalRequest) string {
	if len(req.Calls) > 1 {
		return "Yes, and don’t ask again for these"
	}
	switch name := req.Calls[0].ToolName; name {
	case "bash", "powershell":
		return "Yes, and don’t ask again for this command"
	case "read", "write", "edit":
		return "Yes, and don’t ask again for this file"
	case "web_search":
		return "Yes, and don’t ask again for searches"
	case "web_fetch":
		return "Yes, and don’t ask again for web pages"
	default:
		return "Yes, and don’t ask again for " + tui.TerminalText(name)
	}
}

func approvalScopes(request agent.ApprovalRequest) []string {
	seen := make(map[string]bool, len(request.Calls))
	var scopes []string
	for _, call := range request.Calls {
		scope := call.ApprovalScope
		if scope == "" {
			return nil
		}
		if seen[scope] {
			continue
		}
		seen[scope] = true
		scopes = append(scopes, scope)
	}
	return scopes
}

func reviewLines(review *agent.ReviewDecision, width int) []string {
	title := "Auto review"
	switch review.Outcome {
	case "deny":
		title += " denied"
	case "allow":
		title += " allowed"
	}
	var meta string
	if review.Risk != "" {
		meta += " (" + review.Risk + " risk)"
	}
	if review.Model != "" {
		meta += " · " + review.Model
	}
	header := chatHeaderStyle.Render(title) + chatMetaStyle.Render(tui.TerminalText(meta))
	lines := strings.Split(ansi.Wrap(header, width, ""), "\n")
	if reason := strings.TrimSpace(review.Rationale); reason != "" {
		text := ansi.Wrap(tui.TerminalText(reason), width-2, "")
		lines = append(lines, indentLines(strings.Split(text, "\n"), "  ")...)
	}
	return lines
}

func editApprovalSummary(args map[string]any) string {
	if plan, err := fileedit.Parse(args); err == nil && args["edits"] != nil {
		oldChars, newChars := 0, 0
		for _, edit := range plan.Edits {
			oldChars += len([]rune(edit.OldText))
			newChars += len([]rune(edit.NewText))
		}
		return fmt.Sprintf("edits: %d (old: %d chars, new: %d chars)", len(plan.Edits), oldChars, newChars)
	}
	if raw, ok := args["edits"]; ok {
		if s, ok := raw.(string); ok {
			return fmt.Sprintf("edits: %d chars", len([]rune(s)))
		}
	}

	var lines []string
	if oldText, ok := rawStringArg(args, "old_text"); ok {
		lines = append(lines, fmt.Sprintf("old_text: %d chars", len([]rune(oldText))))
	}
	if newText, ok := rawStringArg(args, "new_text"); ok {
		lines = append(lines, fmt.Sprintf("new_text: %d chars", len([]rune(newText))))
	}
	return strings.Join(lines, "\n")
}

func (p *approvalPrompt) choose(msg tea.KeyMsg) *agent.Approval {
	if msg.Paste {
		return nil
	}
	count := len(p.choices)
	switch msg.Type {
	case tea.KeyLeft, tea.KeyUp:
		p.cursor = (p.cursor + count - 1) % count
	case tea.KeyRight, tea.KeyDown, tea.KeyTab:
		p.cursor = (p.cursor + 1) % count
	case tea.KeyPgUp:
		p.offset = max(0, p.offset-p.page)
	case tea.KeyPgDown:
		p.offset = min(p.maxOffset, p.offset+p.page)
	case tea.KeyHome, tea.KeyCtrlHome:
		p.offset = 0
	case tea.KeyEnd, tea.KeyCtrlEnd:
		p.offset = p.maxOffset
	case tea.KeyEnter:
		return &p.choices[p.cursor].decision
	case tea.KeyRunes:
		switch key := msg.String(); key {
		case "1", "2", "3":
			if i := int(msg.Runes[0] - '1'); i < count {
				return &p.choices[i].decision
			}
		case "y", "n":
			for i := range p.choices {
				if p.choices[i].decision.Allowed() == (key == "y") {
					return &p.choices[i].decision
				}
			}
		}
	}
	return nil
}

// lines draws the question in the box the person types in. Long details page.
func (p *approvalPrompt) lines(width, height int) []string {
	inner := width - gutter
	title := "Trust this folder?"
	detail := strings.Split(ansi.Hardwrap(tui.TerminalText(p.trustDir), inner, true), "\n")
	if p.trustDir == "" {
		if dark := lipgloss.HasDarkBackground(); p.detail == nil || p.width != inner || p.dark != dark {
			p.detail, p.width, p.dark = approvalBody(p.req, inner), inner, dark
		}
		title, detail = approvalTitle(p.req), p.detail
	}
	room := height - len(p.choices) - 3
	// Keep the full target visible while paging the diff. If the question
	// itself fills the screen, page through it along with the diff.
	body := styledRows(title, inner, bold)
	if len(body) >= room {
		detail = append(body, detail...)
		body = nil
	}
	room -= len(body)
	p.page = clamp(room-2, 1, max(1, len(detail)))
	p.maxOffset = max(0, len(detail)-p.page)
	p.offset = min(p.offset, p.maxOffset)
	if len(body) > 0 && room >= p.page+1 {
		body = append(body, "")
	}
	body = append(body, detail[p.offset:min(len(detail), p.offset+p.page)]...)
	if room >= p.page+2 {
		body = append(body, "")
	}
	for i, choice := range p.choices {
		label := ansi.Truncate(fmt.Sprintf("%d. %s", i+1, choice.label), inner-2, "…")
		if i == p.cursor {
			body = append(body, bold.Render("▸ "+label))
		} else {
			body = append(body, "  "+label)
		}
	}
	pairs := []string{"enter", "to choose"}
	if p.maxOffset > 0 {
		pairs = append([]string{"pgup/pgdn", fmt.Sprintf("%d of %d lines", p.offset+p.page, len(detail))}, pairs...)
	}
	return append(hang(append(body, "")), keys(width, pairs...))
}

// seen reports whether it was on screen long enough for a key to be meant for it.
func (p *approvalPrompt) seen() bool {
	at := p.shown.Load()
	return at != 0 && time.Since(time.Unix(0, at)) >= answerAfter
}

type TerminalTrustPrompter struct{}

func (TerminalTrustPrompter) TrustFolder(ctx context.Context, dir string) (bool, error) {
	m := &approvalModel{approvalPrompt: newApprovalPrompt(approvalMsg{trustDir: dir}), width: 80, height: 24}
	_, err := tea.NewProgram(m, tea.WithContext(ctx), tea.WithOutput(os.Stderr), tea.WithoutSignalHandler()).Run()
	if ctx.Err() != nil {
		return false, ctx.Err()
	}
	if err != nil {
		return false, err
	}
	if m.result == nil {
		return false, context.Canceled
	}
	return m.result.Allowed(), nil
}

type approvalModel struct {
	*approvalPrompt
	width, height int
	result        *agent.Approval
}

func (m *approvalModel) Init() tea.Cmd { return nil }
func (m *approvalModel) View() string {
	if m.result != nil {
		return ""
	}
	return strings.Join(m.lines(max(12, m.width-1), m.height), "\n")
}

func (m *approvalModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch v := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = v.Width, v.Height
	case tea.KeyMsg:
		if v.Type == tea.KeyEsc || v.Type == tea.KeyCtrlC {
			return m, tea.Quit
		}
		if m.result = m.choose(v); m.result != nil {
			return m, tea.Quit
		}
	}
	return m, nil
}
