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
)

type chatEntry struct {
	role       string
	content    string
	label      string
	detail     string
	status     string
	err        string
	toolID     string
	args       map[string]any
	expanded   bool
	startedAt  time.Time
	finishedAt time.Time
	tools      []chatEntry
	metrics    *api.Metrics

	version     int
	renderKey   chatEntryRenderKey
	renderLines []string
	codeBlocks  map[markdownCodeBlockCacheKey]string
}

const (
	chatMessageIndent       = "  "
	chatUserMessagePrefix   = ""
	maxCtrlOToolOutputRunes = 400

	defaultViewWidth  = 80
	defaultViewHeight = 24
)

type chatEntryRenderKey struct {
	wordWrap bool
	width    int
	version  int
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
	key := chatEntryRenderKey{width: width, version: entry.version, wordWrap: m.wordWrap}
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
	case "user":
		return "", clean(entry.content)
	case "assistant":
		return "", clean(entry.content)
	case "thinking":
		return chatMetaStyle.Render("•") + " ", thinkingStatusLine(entry)
	case "review":
		prefix := chatMetaStyle.Render("⟳ ") + " "
		return prefix, entry.label
	case "slash":
		return chatMetaStyle.Render("•") + " ", entry.content
	case "compaction_summary":
		prefix := toolStatusStyle(entry.status).Render("•") + " "
		return prefix, compactionSummaryStatusLine(entry)
	case "tool":
		prefix := toolStatusStyle(entry.status).Render("•") + " "
		return prefix, toolStatusLine(entry)
	case "tool_group":
		prefix := toolGroupPrefixStyle(entry).Render("•") + " "
		return prefix, toolGroupStatusLine(entry)
	case "error":
		return chatErrorStyle.Render("err ") + " ", entry.content
	case "system":
		return "", clean(entry.content)
	default:
		return "", clean(entry.content)
	}
}

func (m *transcript) renderEntryLines(entry chatEntry, body string, width int, codeCache *map[markdownCodeBlockCacheKey]string) []string {
	if width < 20 {
		width = 20
	}
	switch entry.role {
	case "assistant":
		if !m.wordWrap {
			return splitRenderedBody(ansi.Hardwrap(clean(body), width, true))
		}
		innerWidth := max(1, width-lipgloss.Width(chatMessageIndent))
		lines := indentLines(splitRenderedBody(renderMarkdownForViewWithCodeCache(body, innerWidth, codeCache)), chatMessageIndent)
		lines = append(lines, indentLines(renderMetricsLines(entry.metrics, innerWidth), chatMessageIndent)...)
		return lines
	case "thinking":
		return renderThinkingLines(entry, width)
	case "review":
		return renderReviewLines(entry, width)
	case "system", "slash":
		return splitRenderedBody(renderMarkdownForViewWithCodeCache(body, width, codeCache))
	case "user":
		return renderUserMessageLines(body, width)
	case "compaction_summary":
		return renderCompactionSummaryLines(entry, width)
	case "tool":
		if entryHasExpandableOutput(entry) {
			return renderToolResultLines(entry, width)
		}
		if isToolResultStatus(entry.status) {
			return renderToolResultLines(entry, width)
		}
		return wrapChatText(body, width)
	case "tool_group":
		return renderToolGroupLines(entry, width)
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
	summary := metricsSummaryLines(metrics)
	if len(summary) == 0 {
		return nil
	}
	var lines []string
	for _, line := range summary {
		for _, wrapped := range wrapChatText(line, width) {
			lines = append(lines, chatMetaStyle.Render(wrapped))
		}
	}
	return lines
}

func metricsSummaryLines(metrics *api.Metrics) []string {
	if metrics == nil || metricsEmpty(*metrics) {
		return nil
	}
	var lines []string
	if metrics.TotalDuration > 0 {
		lines = append(lines, fmt.Sprintf("total duration:       %v", metrics.TotalDuration))
	}
	if metrics.LoadDuration > 0 {
		lines = append(lines, fmt.Sprintf("load duration:        %v", metrics.LoadDuration))
	}
	if metrics.PromptEvalCount > 0 {
		lines = append(lines, fmt.Sprintf("prompt eval count:    %d token(s)", metrics.PromptEvalCount))
	}
	if metrics.PromptEvalDuration > 0 {
		lines = append(lines, fmt.Sprintf("prompt eval duration: %s", metrics.PromptEvalDuration))
		lines = append(lines, fmt.Sprintf("prompt eval rate:     %.2f tokens/s", float64(metrics.PromptEvalCount)/metrics.PromptEvalDuration.Seconds()))
	}
	if metrics.EvalCount > 0 {
		lines = append(lines, fmt.Sprintf("eval count:           %d token(s)", metrics.EvalCount))
	}
	if metrics.EvalDuration > 0 {
		lines = append(lines, fmt.Sprintf("eval duration:        %s", metrics.EvalDuration))
		lines = append(lines, fmt.Sprintf("eval rate:            %.2f tokens/s", float64(metrics.EvalCount)/metrics.EvalDuration.Seconds()))
	}
	return lines
}

func metricsEmpty(metrics api.Metrics) bool {
	return metrics.TotalDuration <= 0 &&
		metrics.LoadDuration <= 0 &&
		metrics.PromptEvalCount <= 0 &&
		metrics.PromptEvalDuration <= 0 &&
		metrics.EvalCount <= 0 &&
		metrics.EvalDuration <= 0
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

func renderCompactionSummaryLines(entry chatEntry, width int) []string {
	lines := wrapChatText(compactionSummaryStatusLine(entry), width)
	if !entry.expanded || strings.TrimSpace(entry.content) == "" {
		return lines
	}
	lines = append(lines, "")
	lines = append(lines, indentLines(splitRenderedBody(renderMarkdownForView(entry.content, width-2)), "  ")...)
	return lines
}

func compactionSummaryStatusLine(entry chatEntry) string {
	segment := toolStatusStyle(entry.status).Render(toolStatusLabel(entry))
	if segment == "" {
		return "Compacted summary"
	}
	return fmt.Sprintf("Compacted summary %s", segment)
}

// reviewStatusLabel formats the auto-review verdict for the transcript.
// The grading model is named when it differs from the session model.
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

func renderReviewLines(entry chatEntry, width int) []string {
	lines := wrapChatText(strings.TrimSpace(entry.label), width)
	if !entry.expanded || strings.TrimSpace(entry.content) == "" {
		return lines
	}
	lines = append(lines, "")
	lines = append(lines, indentLines(wrapChatText(entry.content, width-2), "  ")...)
	return lines
}

func renderThinkingLines(entry chatEntry, width int) []string {
	if !entry.expanded || strings.TrimSpace(entry.content) == "" {
		return nil
	}
	lines := wrapChatText(thinkingStatusLine(entry), width)
	lines = append(lines, "")
	lines = append(lines, indentLines(splitRenderedBody(renderMarkdownForView(entry.content, width-2)), "  ")...)
	return lines
}

func thinkingStatusLine(entry chatEntry) string {
	if strings.TrimSpace(entry.label) != "" {
		return clean(entry.label)
	}
	return "Thinking"
}

func formatTokenCount(count int) string {
	if count == 1 {
		return "1 token"
	}
	return fmt.Sprintf("%d tokens", count)
}

// turnMetricsStatus renders the last chat POST's usage segment for the
// status line: input tokens the server evaluated (the full prompt on
// servers that report cached tokens), output tokens it generated, and the
// cache hit rate as a percentage of the input. The segment is omitted
// until Ollama reports usage, and the cache hit is omitted when the server
// does not report cached tokens (older local servers and Ollama Cloud).
func (m *transcript) turnMetricsStatus() string {
	metrics := m.lastTurnMetrics
	if metrics == nil {
		return ""
	}
	input := max(metrics.PromptEvalCount, 0)
	output := max(metrics.EvalCount, 0)
	if input <= 0 && output <= 0 {
		return ""
	}
	status := "in " + formatContextTokenCount(input) + "  out " + formatContextTokenCount(output)
	if metrics.PromptEvalCachedCount != nil && input > 0 {
		cached := max(0, *metrics.PromptEvalCachedCount)
		hit := (cached*100 + input/2) / input
		status += fmt.Sprintf("  ch %d%%", min(hit, 100))
	}
	return status
}

func formatContextTokenCount(value int) string {
	sign := ""
	if value < 0 {
		sign = "-"
		value = -value
	}
	if value >= 950_000 {
		return fmt.Sprintf("%s%dM", sign, int(float64(value)/1_000_000+0.5))
	}
	if value >= 10_240 {
		return fmt.Sprintf("%s%dk", sign, int(float64(value)/1024+0.5))
	}
	return sign + formatInteger(value)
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

func renderFullFrame(content string, width, height int) string {
	width, height = defaultSize(width, height)
	rendered := lipgloss.NewStyle().MaxWidth(width).Render(content)
	lines := strings.Split(strings.TrimRight(rendered, "\n"), "\n")
	if len(lines) > height {
		lines = lines[:height]
	}
	for len(lines) < height {
		lines = append(lines, "")
	}
	return strings.Join(lines, "\n")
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

func truncateRenderedLine(line string, width int) string {
	if width <= 0 || lipgloss.Width(line) <= width {
		return line
	}
	return lipgloss.NewStyle().MaxWidth(width).Render(line)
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
	entry.label, entry.detail = clean(entry.label), clean(entry.detail)
	entry.content, entry.err = clean(entry.content), clean(entry.err)
	if entry.version <= 0 {
		entry.version = 1
	}
	return entry
}

func newSlashEntry(content string) chatEntry {
	return newChatEntry(chatEntry{role: "slash", content: content})
}

func (m *transcript) markEntryDirty(index int) {
	if index < 0 || index >= len(m.entries) {
		return
	}
	entry := &m.entries[index]
	entry.version++
	if entry.version <= 0 {
		entry.version = 1
	}
	entry.renderKey = chatEntryRenderKey{}
	entry.renderLines = nil
}

func entriesFromMessages(messages []api.Message) []chatEntry {
	entries := make([]chatEntry, 0, len(messages))
	toolCalls := make(map[string]api.ToolCall)
	for _, msg := range messages {
		switch msg.Role {
		case "user", "system":
			if summary, ok := compactionSummaryContent(msg); ok {
				entries = append(entries, newChatEntry(chatEntry{
					role:    "compaction_summary",
					content: summary,
					status:  "done",
				}))
				continue
			}
			entries = append(entries, newChatEntry(chatEntry{role: msg.Role, content: msg.Content}))
		case "assistant":
			if strings.TrimSpace(msg.Thinking) != "" {
				entries = append(entries, newChatEntry(chatEntry{
					role:    "thinking",
					content: msg.Thinking,
					label:   "Thinking",
					status:  "done",
				}))
			}
			for _, call := range msg.ToolCalls {
				if call.ID != "" {
					toolCalls[call.ID] = call
				}
			}
			if strings.TrimSpace(msg.Content) != "" {
				entries = append(entries, newChatEntry(chatEntry{role: "assistant", content: msg.Content}))
			}
		case "tool":
			if summary, ok := compactionSummaryContent(msg); ok {
				entries = append(entries, newChatEntry(chatEntry{
					role:    "compaction_summary",
					content: summary,
					status:  "done",
				}))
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
			status := "done"
			if isDisabledToolResult(msg.Content) {
				status = "disabled"
			} else if isDeniedToolResult(msg.Content) {
				status = "denied"
			}
			entries = append(entries, newChatEntry(chatEntry{
				role:    "tool",
				content: msg.Content,
				label:   toolInvocationLabel(toolName, args),
				detail:  toolName,
				status:  status,
				toolID:  msg.ToolCallID,
				args:    args,
			}))
		}
	}
	return groupCompletedToolEntries(entries)
}

func compactionSummaryContent(msg api.Message) (string, bool) {
	return coreagent.CompactionSummaryContent(msg)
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

func toolFinishedStatus(event coreagent.Event) string {
	switch event.ToolStatus {
	case coreagent.ToolStatusDenied:
		return "denied"
	case coreagent.ToolStatusDisabled:
		return "disabled"
	case coreagent.ToolStatusDone:
		return "done"
	}
	// failed/skipped/unknown: derive from content and error fields.
	if isDeniedToolResult(event.Content) || isDeniedToolResult(event.Error) {
		return "denied"
	}
	if event.Error != "" {
		return "error"
	}
	return "done"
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
