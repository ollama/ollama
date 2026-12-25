package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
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
	if a.review != nil {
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
}

func newApprovalPrompt(msg approvalMsg) *approvalPrompt {
	p := &approvalPrompt{approvalMsg: msg}
	if msg.skillsDir != "" {
		p.choices = []approvalChoice{
			{"Trust project skills for this session", agent.Approval{Decision: agent.ApproveOnce}},
			{"Continue without project skills", agent.Approval{Decision: agent.DenyAndContinue}},
		}
		p.cursor = 1
		return p
	}
	p.choices = append(p.choices, approvalChoice{"Approve once", agent.Approval{Decision: agent.ApproveOnce}})
	if scopes := approvalScopes(msg.req); len(scopes) > 0 {
		p.choices = append(p.choices, approvalChoice{approvalScopeLabel(msg.req), agent.Approval{Decision: agent.ApproveScopes(scopes)}})
	}
	p.choices = append(p.choices, approvalChoice{"Deny", agent.Approval{Decision: agent.DenyAndContinue, Reason: "The user declined this action."}})
	return p
}

func approvalScopeLabel(req agent.ApprovalRequest) string {
	if len(req.Calls) != 1 {
		return "Always allow these requests"
	}
	switch name := req.Calls[0].ToolName; name {
	case "bash", "powershell":
		return "Always allow this command"
	case "read", "write", "edit":
		return "Always allow " + name + " on this file"
	case "skill":
		return "Always allow this skill"
	case "web_search":
		return "Always allow web searches"
	case "web_fetch":
		return "Always allow web fetches"
	default:
		return "Always allow " + tui.TerminalText(name)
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

func approvalLines(req agent.ApprovalRequest, width int) []string {
	var lines []string
	if req.DeniedReview != nil {
		lines = reviewLines(req.DeniedReview, width)
	}
	for _, c := range req.Calls {
		if len(lines) > 0 {
			lines = append(lines, "")
		}
		lines = append(lines, toolCallLines(c.ToolName, c.Args, "", width)...)
	}
	return lines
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
	edits := rawEditEntries(args)
	if len(edits) > 0 {
		oldChars, newChars := 0, 0
		for _, entry := range edits {
			if oldText, ok := editEntryText(entry, "old_text"); ok {
				oldChars += len([]rune(oldText))
			}
			if newText, ok := editEntryText(entry, "new_text"); ok {
				newChars += len([]rune(newText))
			}
		}
		return fmt.Sprintf("edits: %d (old: %d chars, new: %d chars)", len(edits), oldChars, newChars)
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

func rawEditEntries(args map[string]any) []map[string]any {
	raw, ok := args["edits"]
	if !ok {
		return nil
	}
	if s, ok := raw.(string); ok {
		var decoded []map[string]any
		if err := json.Unmarshal([]byte(s), &decoded); err != nil {
			return nil
		}
		return decoded
	}
	items, ok := raw.([]any)
	if !ok {
		return nil
	}
	entries := make([]map[string]any, 0, len(items))
	for _, item := range items {
		if entry, ok := item.(map[string]any); ok {
			entries = append(entries, entry)
		}
	}
	return entries
}

func editEntryText(entry map[string]any, snake string) (string, bool) {
	if value, ok := entry[snake].(string); ok {
		return value, true
	}
	camel := strings.TrimSuffix(snake, "_text") + "Text"
	if value, ok := entry[camel].(string); ok {
		return value, true
	}
	return "", false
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
		switch msg.String() {
		case "1", "2", "3":
			if i := int(msg.Runes[0] - '1'); i < count {
				return &p.choices[i].decision
			}
		case "y":
			return &p.choices[0].decision
		case "n":
			return &p.choices[count-1].decision
		}
	}
	return nil
}

func (p *approvalPrompt) lines(width, height int) []string {
	title := "Allow this action?"
	detail := approvalLines(p.req, width)
	if p.skillsDir != "" {
		title = "Trust skills from this project?"
		detail = strings.Split(ansi.Hardwrap(tui.TerminalText(p.skillsDir), width, true), "\n")
		const notice = "Project skills can guide the model and override personal skills."
		detail = append(detail, strings.Split(ansi.Wrap(notice, width, ""), "\n")...)
	}
	room := height - len(p.choices)
	p.page = max(1, room-2)
	p.maxOffset = max(0, len(detail)-p.page)
	p.offset = min(p.offset, p.maxOffset)
	var lines []string
	if room >= 2 {
		if room == 2 && p.maxOffset > 0 && p.skillsDir == "" {
			title = "Allow?  pgup/pgdn"
		}
		lines = append(lines, chatHeaderStyle.Render(ansi.Truncate(title, width, "…")))
		if len(detail)+2 <= p.page {
			lines = append(lines, "")
		}
	}
	lines = append(lines, detail[p.offset:min(len(detail), p.offset+p.page)]...)
	if len(lines)+len(p.choices)+1 < height {
		lines = append(lines, "")
	}
	for i, choice := range p.choices {
		label := fmt.Sprintf("%d. %s", i+1, choice.label)
		if i == p.cursor {
			lines = append(lines, chatPickerSelectedStyle.Render(ansi.Truncate("› "+label, width, "…")))
		} else {
			lines = append(lines, ansi.Truncate("  "+label, width, "…"))
		}
	}
	if room >= 3 {
		hint := "↑↓ move   enter select   esc stop"
		if p.maxOffset > 0 {
			hint = fmt.Sprintf("pgup/pgdn %d/%d   enter select   esc stop", p.offset+p.page, len(detail))
		}
		lines = append(lines, chatMetaStyle.Render(ansi.Truncate(hint, width, "…")))
	}
	return lines
}

// TerminalApproval uses the same selector when a single prompt runs in a TTY.
type TerminalApproval struct{}

func (TerminalApproval) PromptApproval(ctx context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	return promptTerminal(ctx, approvalMsg{req: req})
}

func (TerminalApproval) TrustSkills(ctx context.Context, dir string) (bool, error) {
	answer, err := promptTerminal(ctx, approvalMsg{skillsDir: dir})
	return answer.Allowed(), err
}

func promptTerminal(ctx context.Context, msg approvalMsg) (agent.Approval, error) {
	m := &approvalModel{approvalPrompt: newApprovalPrompt(msg), width: 80, height: 24}
	_, err := tea.NewProgram(m, tea.WithContext(ctx), tea.WithOutput(os.Stderr), tea.WithoutSignalHandler()).Run()
	if ctx.Err() != nil {
		return agent.Approval{}, ctx.Err()
	}
	if err != nil {
		return agent.Approval{}, err
	}
	if m.result == nil {
		return agent.Approval{}, context.Canceled
	}
	return *m.result, nil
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
