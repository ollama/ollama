package chat

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	coreagent "github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

type chatEntry struct {
	role     string
	content  string
	label    string
	detail   string
	status   coreagent.ToolStatus
	approval toolApproval
	args     map[string]any
	tools    []chatEntry
	metrics  *api.Metrics
	dir      string // where a step ran
	started  time.Time
	took     time.Duration
	tokens   int // written in it so far
}

const (
	defaultViewWidth  = 80
	defaultViewHeight = 24
)

func renderMetricsLines(metrics *api.Metrics, width int) []string {
	if metrics == nil {
		return nil
	}
	var lines []string
	for _, line := range metrics.SummaryLines() {
		lines = append(lines, styledRows(line, width, chatMetaStyle)...)
	}
	return lines
}

func historyRoleStyle(role string) lipgloss.Style {
	switch role {
	case "system":
		return chatHistorySystemRoleStyle
	case "user":
		return chatHistoryUserRoleStyle
	case "assistant":
		return chatHistoryAssistantRoleStyle
	case "tool":
		return chatHistoryToolRoleStyle
	default:
		return chatHistoryTitleStyle
	}
}

func reviewStatusLabel(review *coreagent.ReviewDecision, sessionModel string) string {
	if review == nil {
		return ""
	}
	label := fmt.Sprintf("auto review %s (%s risk", review.Outcome, review.Risk)
	if review.Duration > 0 {
		label += ", " + review.Duration.Round(time.Millisecond).String()
	}
	if review.Calls > 1 {
		label += fmt.Sprintf(", %d calls", review.Calls)
	}
	label += ")"
	if review.Model != "" && review.Model != sessionModel {
		label += " · graded by " + review.Model
	}
	return label
}

func formatTokenCount(count int) string {
	if count == 1 {
		return "1 token"
	}
	return fmt.Sprintf("%d tokens", count)
}

func formatInteger(value int) string {
	sign := ""
	if value < 0 {
		sign = "-"
		value = -value
	}
	s := strconv.Itoa(value)
	if len(s) <= 3 {
		return sign + s
	}
	var b strings.Builder
	b.WriteString(sign)
	first := len(s) % 3
	if first == 0 {
		first = 3
	}
	b.WriteString(s[:first])
	for i := first; i < len(s); i += 3 {
		b.WriteByte(',')
		b.WriteString(s[i : i+3])
	}
	return b.String()
}

func renderFrameLines(lines []string, width, height int) string {
	width, height = defaultSize(width, height)
	if len(lines) > height {
		lines = lines[:height]
	}
	out := make([]string, 0, height)
	for _, line := range lines {
		out = append(out, padRenderedLine(clipRenderedLine(line, width), width))
	}
	for len(out) < height {
		out = append(out, strings.Repeat(" ", width))
	}
	return strings.Join(out, "\n")
}

func clipRenderedLine(line string, width int) string {
	if width <= 0 {
		return ""
	}
	line, _, _ = strings.Cut(line, "\n")
	if lipgloss.Width(line) <= width {
		return line
	}
	clipped := lipgloss.NewStyle().MaxWidth(width).Render(line)
	clipped, _, _ = strings.Cut(clipped, "\n")
	return clipped
}

func newChatEntry(entry chatEntry) chatEntry {
	entry.label, entry.detail = tui.TerminalText(entry.label), tui.TerminalText(entry.detail)
	entry.content = tui.TerminalText(entry.content)
	return entry
}

func newSlashEntry(content string) chatEntry {
	return newChatEntry(chatEntry{role: "slash", content: content})
}

func entriesFromMessages(messages []api.Message) []chatEntry {
	entries := make([]chatEntry, 0, len(messages))
	toolCalls := make(map[string]api.ToolCall)
	for _, msg := range messages {
		if summary, ok := coreagent.CompactionSummaryContent(msg); ok {
			entries = append(entries, newChatEntry(chatEntry{role: "compaction_summary", content: summary}))
			continue
		}
		switch msg.Role {
		case "user", "system":
			entries = append(entries, newChatEntry(chatEntry{role: msg.Role, content: msg.Content}))
		case "assistant":
			for _, call := range msg.ToolCalls {
				if call.ID != "" {
					toolCalls[call.ID] = call
				}
			}
			if strings.TrimSpace(msg.Content) != "" {
				entries = append(entries, newChatEntry(chatEntry{role: "assistant", content: msg.Content}))
			}
		case "tool":
			toolName := msg.ToolName
			var args map[string]any
			if call, ok := toolCalls[msg.ToolCallID]; ok {
				if toolName == "" {
					toolName = call.Function.Name
				}
				args = call.Function.Arguments.ToMap()
			}
			entries = append(entries, newChatEntry(chatEntry{
				role:    "tool",
				content: msg.Content,
				detail:  toolName,
				status:  importedToolStatus(msg.Content),
				args:    args,
			}))
		}
	}
	return groupCompletedToolEntries(entries)
}

func indentLines(lines []string, prefix string) []string {
	if len(lines) == 0 {
		return nil
	}
	out := make([]string, len(lines))
	for i, line := range lines {
		if line == "" {
			out[i] = prefix
		} else {
			out[i] = prefix + line
		}
	}
	return out
}

// Stored model messages predate typed tool events. Only interpret text
// while importing them, never when a live tool returns arbitrary file data.
func importedToolStatus(content string) coreagent.ToolStatus {
	text := strings.ToLower(strings.TrimSpace(content))
	switch {
	case strings.HasPrefix(text, "tool execution disabled"):
		return coreagent.ToolStatusDisabled
	case strings.HasPrefix(text, "tool execution skipped"):
		return coreagent.ToolStatusSkipped
	case strings.HasPrefix(text, "tool execution denied"), strings.HasPrefix(text, "tool approval canceled"),
		strings.HasPrefix(text, "the user declined this action."), strings.HasPrefix(text, "auto review denied"):
		return coreagent.ToolStatusDenied
	case strings.HasPrefix(text, "error: "):
		return coreagent.ToolStatusFailed
	default:
		return coreagent.ToolStatusDone
	}
}

func defaultSize(width, height int) (int, int) {
	if width <= 0 {
		width = defaultViewWidth
	}
	if height <= 0 {
		height = defaultViewHeight
	}
	return width, height
}

func pluralSuffix(count int) string {
	if count == 1 {
		return ""
	}
	return "s"
}
