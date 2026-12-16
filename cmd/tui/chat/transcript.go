package chat

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	coreagent "github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

type chatEntry struct {
	role    string
	content string
	label   string
	detail  string
	status  coreagent.ToolStatus
	args    map[string]any
	tools   []chatEntry
	metrics *api.Metrics

	renderKey   chatEntryRenderKey
	renderLines []string
	codeBlocks  map[markdownCodeBlockCacheKey]string
}

const (
	chatMessageIndent     = "  "
	chatUserMessagePrefix = ""
	maxToolPreviewRunes   = 400

	defaultViewWidth  = 80
	defaultViewHeight = 24
)

type chatEntryRenderKey struct {
	wordWrap bool
	width    int
}

func (m *transcript) renderTranscript(width int) string {
	var b strings.Builder
	first := true
	for index, entry := range m.entries {
		prefix, body := renderEntry(entry)
		prefixWidth := lipgloss.Width(prefix)
		continuation := ""
		if prefixWidth > 0 {
			continuation = strings.Repeat(" ", prefixWidth)
		}
		lines := m.renderEntryLinesCached(index, entry, body, width-prefixWidth)
		if len(lines) == 0 {
			continue
		}
		if !first {
			b.WriteByte('\n')
		}
		first = false
		for i, line := range lines {
			if i == 0 {
				b.WriteString(prefix)
				b.WriteString(line)
			} else {
				b.WriteString(continuation)
				b.WriteString(line)
			}
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func (m *transcript) renderEntryLinesCached(index int, entry chatEntry, body string, width int) []string {
	cached := &m.entries[index]
	key := chatEntryRenderKey{width: width, wordWrap: m.wordWrap}
	if cached.renderKey == key && cached.renderLines != nil {
		return cached.renderLines
	}
	lines := m.renderEntryLines(entry, body, width, &cached.codeBlocks)
	cached.renderKey = key
	cached.renderLines = lines
	return lines
}

func (m *transcript) transcriptLines(width int) []string {
	transcript := m.renderTranscript(width)
	transcript = strings.TrimRight(transcript, "\n")
	if transcript == "" {
		return nil
	}
	return strings.Split(transcript, "\n")
}

func renderEntry(entry chatEntry) (string, string) {
	switch entry.role {
	case "review":
		prefix := chatMetaStyle.Render("⟳ ") + " "
		return prefix, entry.label
	case "slash":
		return chatMetaStyle.Render("•") + " ", entry.content
	case "compaction_summary":
		return chatToolDoneStyle.Render("•") + " ", "Compacted summary"
	case "tool":
		prefix := chatMessageIndent + toolStatusStyle(entry.status).Render("•") + " "
		return prefix, toolStatusLine(entry)
	case "tool_group":
		prefix := chatMessageIndent + toolGroupPrefixStyle(entry).Render("•") + " "
		return prefix, chatToolOutputStyle.Render(toolGroupStatusLine(entry))
	case "error":
		return chatErrorStyle.Render("err ") + " ", entry.content
	default:
		return "", tui.TerminalText(entry.content)
	}
}

func (m *transcript) renderEntryLines(entry chatEntry, body string, width int, codeCache *map[markdownCodeBlockCacheKey]string) []string {
	if entry.role == "metrics" {
		return renderMetricsLines(entry.metrics, width)
	}
	if width < 20 {
		width = 20
	}
	switch entry.role {
	case "assistant":
		if !m.wordWrap {
			return splitRenderedBody(ansi.Hardwrap(tui.TerminalText(body), width, true))
		}
		innerWidth := max(1, width-lipgloss.Width(chatMessageIndent))
		return indentLines(splitRenderedBody(renderMarkdownForViewWithCodeCache(body, innerWidth, codeCache)), chatMessageIndent)
	case "thinking":
		return nil
	case "tool", "tool_group":
		return strings.Split(ansi.Wrap(body, width, ""), "\n")
	case "system", "slash":
		return splitRenderedBody(renderMarkdownForViewWithCodeCache(body, width, codeCache))
	case "user":
		return renderUserMessageLines(body, width)
	default:
		return wrapChatText(body, width)
	}
}

func renderUserMessageLines(content string, width int) []string {
	if width < 20 {
		width = 20
	}
	firstPrefix := chatMessageIndent + chatUserMessagePrefix
	continuationPrefix := chatMessageIndent + strings.Repeat(" ", lipgloss.Width(chatUserMessagePrefix))
	innerWidth := max(1, width-lipgloss.Width(firstPrefix))
	lines := wrapChatText(content, innerWidth)
	for i, line := range lines {
		prefix := continuationPrefix
		if i == 0 {
			prefix = firstPrefix
		}
		lines[i] = chatUserBlockStyle.Render(padRenderedLine(prefix+line, width))
	}
	return lines
}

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

func (m *transcript) turnMetricsStatus(width int) string {
	metrics := m.lastTurnMetrics
	if metrics == nil || width <= 0 {
		return ""
	}
	var input, output, cache, speed string
	if metrics.PromptEvalCount > 0 {
		input = formatInteger(metrics.PromptEvalCount) + " in"
		if cached := metrics.PromptEvalCachedCount; cached != nil && *cached >= 0 && *cached <= metrics.PromptEvalCount {
			cache = fmt.Sprintf("%.0f%% cached", 100*float64(*cached)/float64(metrics.PromptEvalCount))
		}
	}
	if metrics.EvalCount > 0 {
		output = formatInteger(metrics.EvalCount) + " out"
		if metrics.EvalDuration > 0 {
			rate := float64(metrics.EvalCount) / metrics.EvalDuration.Seconds()
			switch {
			case rate < 0.01:
				speed = "<0.01 tok/s"
			case rate < 1:
				speed = fmt.Sprintf("%.2f tok/s", rate)
			case rate < 10:
				speed = fmt.Sprintf("%.1f tok/s", rate)
			default:
				speed = fmt.Sprintf("%.0f tok/s", rate)
			}
		}
	}

	const separator = " · "
	remaining := width + lipgloss.Width(separator)
	for _, field := range []*string{&speed, &input, &output, &cache} {
		cost := lipgloss.Width(*field) + lipgloss.Width(separator)
		if cost > remaining {
			*field = ""
		}
		if *field != "" {
			remaining -= cost
		}
	}
	var fields []string
	for _, field := range []string{input, output, cache, speed} {
		if field != "" {
			fields = append(fields, field)
		}
	}
	return strings.Join(fields, separator)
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
		switch msg.Role {
		case "user", "system":
			if _, ok := coreagent.CompactionSummaryContent(msg); ok {
				entries = append(entries, newChatEntry(chatEntry{role: "compaction_summary"}))
				continue
			}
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
			if _, ok := coreagent.CompactionSummaryContent(msg); ok {
				entries = append(entries, newChatEntry(chatEntry{role: "compaction_summary"}))
				continue
			}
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

func splitRenderedBody(body string) []string {
	body = strings.TrimRight(body, "\n")
	if body == "" {
		return []string{""}
	}
	return strings.Split(body, "\n")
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
