package chat

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
)

func toolPreview(entry chatEntry, width int) []string {
	prefix, label := renderEntry(entry)
	indent := strings.Repeat(" ", lipgloss.Width(prefix))
	width = max(1, width-len(indent))
	if entry.status == agent.ToolStatusDenied || entry.status == agent.ToolStatusDone && (entry.detail == "skill" || strings.HasPrefix(entry.detail, "mcp ")) {
		return []string{prefix + ansi.Truncate(label, width, "…")}
	}
	output := strings.TrimSpace(entry.content)
	if entry.status != agent.ToolStatusRunning {
		output = stripInternalToolTruncationMarkers(output)
		diff := looksLikeUnifiedDiff(output)
		if entry.status != agent.ToolStatusDone || diff {
			lines := strings.Split(ansi.Hardwrap(label, width, true), "\n")
			if output != "" {
				lines = append(lines, toolDetailPreview(output, width, diff)...)
			}
			lines[0] = prefix + lines[0]
			for i := 1; i < len(lines); i++ {
				lines[i] = indent + lines[i]
			}
			return lines
		}
	}

	last := strings.LastIndexByte(output, '\n')
	tail := strings.ReplaceAll(strings.TrimSpace(output[last+1:]), "\t", "    ")
	hint := ""
	if last >= 0 || ansi.StringWidth(tail) > width || ansi.StringWidth(label) > width {
		if width >= 32 {
			hint = chatMetaStyle.Render("  ctrl+o to expand")
		} else if width >= 18 {
			hint = chatMetaStyle.Render("  ctrl+o")
		}
	}
	lines := []string{prefix + ansi.Truncate(label, width-lipgloss.Width(hint), "…") + hint}
	if tail != "" {
		lines = append(lines, indent+chatToolOutputStyle.Render(ansi.Truncate(tail, width, "…")))
	}
	return lines
}

func toolDetailPreview(output string, width int, diff bool) []string {
	runes := []rune(output)
	truncated := len(runes) > maxToolPreviewRunes
	if truncated {
		output = string(runes[:maxToolPreviewRunes])
	}
	var rows []string
	limit := 5
	if diff {
		limit = 10
		rows = splitRenderedBody(renderDiffForView(output, width))
	} else {
		rows = styledRows(output, width, chatToolOutputStyle)
	}
	if len(rows) > limit {
		rows = rows[:limit]
		truncated = true
	}
	if truncated {
		rows = append(rows, chatMetaStyle.Render(ansi.Truncate("… ctrl+o to expand", width, "…")))
	}
	return rows
}

func styleLines(lines []string, style lipgloss.Style) []string {
	for i := range lines {
		lines[i] = style.Render(lines[i])
	}
	return lines
}

func stripInternalToolTruncationMarkers(output string) string {
	if !strings.Contains(output, "[tool output truncated: ") {
		return output
	}
	lines := strings.Split(output, "\n")
	filtered := lines[:0]
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "[tool output truncated: ") && strings.HasSuffix(trimmed, "]") {
			continue
		}
		filtered = append(filtered, line)
	}
	return strings.TrimSpace(strings.Join(filtered, "\n"))
}

func looksLikeUnifiedDiff(output string) bool {
	hasOldFile := false
	hasNewFile := false
	hasHunk := false
	for line := range strings.SplitSeq(output, "\n") {
		switch {
		case strings.HasPrefix(line, "diff --git "):
			return true
		case strings.HasPrefix(line, "--- "):
			hasOldFile = true
		case strings.HasPrefix(line, "+++ "):
			hasNewFile = true
		case strings.HasPrefix(line, "@@ "):
			hasHunk = true
		}
	}
	return hasHunk || (hasOldFile && hasNewFile)
}

func renderDiffForView(diff string, width int) string {
	lines := strings.Split(strings.TrimRight(diff, "\n"), "\n")
	rendered := make([]string, 0, len(lines))
	for _, line := range lines {
		style := diffLineStyle(line)
		rendered = append(rendered, styledRows(line, width, style)...)
	}
	return strings.Join(rendered, "\n")
}

func diffLineStyle(line string) lipgloss.Style {
	switch {
	case strings.HasPrefix(line, "diff --git "),
		strings.HasPrefix(line, "--- "),
		strings.HasPrefix(line, "+++ "):
		return chatDiffFileStyle
	case strings.HasPrefix(line, "@@ "):
		return chatDiffHunkStyle
	case strings.HasPrefix(line, "+"):
		return chatDiffAddStyle
	case strings.HasPrefix(line, "-"):
		return chatDiffDeleteStyle
	case strings.HasPrefix(line, "index "),
		strings.HasPrefix(line, "new file "),
		strings.HasPrefix(line, "deleted file "),
		strings.HasPrefix(line, "similarity index "),
		strings.HasPrefix(line, "rename from "),
		strings.HasPrefix(line, "rename to "),
		strings.HasPrefix(line, "\\ "):
		return chatDiffMetaStyle
	default:
		return chatToolStyle
	}
}

func isToolResultStatus(status agent.ToolStatus) bool {
	switch status {
	case agent.ToolStatusDone, agent.ToolStatusFailed, agent.ToolStatusDenied, agent.ToolStatusDisabled, agent.ToolStatusSkipped:
		return true
	}
	return false
}

func toolStatusLine(entry chatEntry) string {
	if entry.status == agent.ToolStatusDone {
		switch entry.detail {
		case "skill":
			name, _ := rawStringArg(entry.args, "name")
			return chatToolOutputStyle.Render("Loaded /" + tui.TerminalText(name))
		case "mcp search":
			server, _ := rawStringArg(entry.args, "server")
			text := "Searched " + tui.TerminalText(server)
			if query, ok := rawStringArg(entry.args, "query"); ok {
				text += " for " + strconv.Quote(query)
			}
			return chatToolOutputStyle.Render(text)
		case "mcp list":
			return chatToolOutputStyle.Render("Listed MCP servers")
		case "mcp add", "mcp reload", "mcp enable", "mcp disable", "mcp remove", "mcp reconnect":
			return chatToolOutputStyle.Render(entry.content)
		}
	}
	label := chatToolOutputStyle.Render(toolInvocationLabel(entry.detail, entry.args))
	style := toolStatusStyle(entry.status).Bold(true)
	switch entry.status {
	case agent.ToolStatusFailed:
		return label + " " + style.Render("failed")
	case agent.ToolStatusDenied:
		return label + " " + style.Render("denied")
	case agent.ToolStatusSkipped, agent.ToolStatusDisabled:
		return label + " " + style.Render("skipped")
	}
	return label
}

func toolGroupStatusLine(entry chatEntry) string {
	if entry.label == "" || strings.HasPrefix(entry.label, "Tool calls (") {
		return toolGroupSummary(entry.tools)
	}
	return entry.label
}

func toolGroupSummary(tools []chatEntry) string {
	if len(tools) == 0 {
		return "Used tools"
	}

	type actionCount struct {
		action string
		count  int
	}

	var counts []actionCount
	indexes := map[string]int{}
	for _, tool := range tools {
		action := toolActionForEntry(tool)
		if index, ok := indexes[action]; ok {
			counts[index].count++
			continue
		}
		indexes[action] = len(counts)
		counts = append(counts, actionCount{action: action, count: 1})
	}

	phrases := make([]string, 0, len(counts))
	for _, count := range counts {
		phrases = append(phrases, toolActionPhrase(count.action, count.count))
	}
	return joinToolActionPhrases(phrases)
}

func toolActionForEntry(tool chatEntry) string {
	switch tool.status {
	case agent.ToolStatusFailed:
		if isShellToolName(tool.detail) {
			return "failed_command"
		}
	case agent.ToolStatusDenied:
		if isShellToolName(tool.detail) {
			return "denied_command"
		}
		return "denied_tool"
	case agent.ToolStatusDisabled, agent.ToolStatusSkipped:
		if isShellToolName(tool.detail) {
			return "skipped_command"
		}
		return "skipped_tool"
	}
	switch tool.detail {
	case "bash", "powershell":
		return "command"
	case "read", "write", "edit", "list", "skill":
		return tool.detail
	case "web_search":
		return "search"
	case "web_fetch":
		return "fetch"
	default:
		return "tool"
	}
}

func toolActionPhrase(action string, count int) string {
	plural := count != 1
	switch action {
	case "failed_command":
		if plural {
			return fmt.Sprintf("Ran %d commands with errors", count)
		}
		return "Ran a command with errors"
	case "denied_command":
		if plural {
			return fmt.Sprintf("Denied %d commands", count)
		}
		return "Denied a command"
	case "denied_tool":
		if plural {
			return fmt.Sprintf("Denied %d tools", count)
		}
		return "Denied a tool"
	case "skipped_command":
		if plural {
			return fmt.Sprintf("Skipped %d commands", count)
		}
		return "Skipped a command"
	case "skipped_tool":
		if plural {
			return fmt.Sprintf("Skipped %d tools", count)
		}
		return "Skipped a tool"
	case "command":
		if plural {
			return fmt.Sprintf("Ran %d commands", count)
		}
		return "Ran 1 command"
	case "write":
		if plural {
			return fmt.Sprintf("Wrote %d files", count)
		}
		return "Wrote a file"
	case "edit":
		if plural {
			return fmt.Sprintf("Edited %d files", count)
		}
		return "Edited a file"
	case "read":
		if plural {
			return fmt.Sprintf("Read %d files", count)
		}
		return "Read a file"
	case "list":
		if plural {
			return fmt.Sprintf("Listed files %d times", count)
		}
		return "Listed files"
	case "search":
		if plural {
			return fmt.Sprintf("Searched the web %d times", count)
		}
		return "Searched the web"
	case "fetch":
		if plural {
			return fmt.Sprintf("Fetched %d URLs", count)
		}
		return "Fetched a URL"
	case "skill":
		if plural {
			return fmt.Sprintf("Loaded %d skills", count)
		}
		return "Loaded a skill"
	default:
		if plural {
			return fmt.Sprintf("Used %d tools", count)
		}
		return "Used a tool"
	}
}

func joinToolActionPhrases(phrases []string) string {
	switch len(phrases) {
	case 0:
		return "Used tools"
	case 1:
		return phrases[0]
	case 2:
		return phrases[0] + " and " + lowerInitial(phrases[1])
	default:
		for i := 1; i < len(phrases); i++ {
			phrases[i] = lowerInitial(phrases[i])
		}
		return strings.Join(phrases[:len(phrases)-1], ", ") + ", and " + phrases[len(phrases)-1]
	}
}

func lowerInitial(s string) string {
	if s == "" {
		return s
	}
	runes := []rune(s)
	runes[0] = []rune(strings.ToLower(string(runes[0])))[0]
	return string(runes)
}

func toolGroupPrefixStyle(entry chatEntry) lipgloss.Style {
	var success, other bool
	for _, tool := range entry.tools {
		if tool.status == agent.ToolStatusDone {
			success = true
		} else {
			other = true
		}
	}
	if success && other {
		return chatToolMixedStyle
	}
	return toolStatusStyle(entry.status)
}

func toolStatusStyle(status agent.ToolStatus) lipgloss.Style {
	switch status {
	case agent.ToolStatusRunning:
		return chatToolRunningStyle
	case agent.ToolStatusDone:
		return chatToolDoneStyle
	case agent.ToolStatusFailed:
		return chatErrorStyle
	case agent.ToolStatusDenied, agent.ToolStatusDisabled, agent.ToolStatusSkipped:
		return chatToolMixedStyle
	default:
		return chatMetaStyle
	}
}

func toolInvocationLabel(name string, args map[string]any) string {
	displayName := tui.TerminalText(toolDisplayName(name))
	for _, key := range []string{"query", "url", "command", "path", "name"} {
		if value, ok := rawStringArg(args, key); ok {
			if isShellToolName(name) && key == "command" {
				value = truncateRunes(value, 100)
			}
			return fmt.Sprintf("%s(%s)", displayName, strconv.Quote(value))
		}
	}
	if len(args) == 0 {
		return displayName
	}
	return fmt.Sprintf("%s(%s)", displayName, tui.TerminalText(formatDisplayArgs(args)))
}

func toolDisplayName(name string) string {
	if action, ok := strings.CutPrefix(name, "mcp "); ok {
		return "MCP · " + action
	}
	if rest, ok := strings.CutPrefix(name, "mcp__"); ok {
		if server, action, ok := strings.Cut(rest, "__"); ok {
			return server + " · " + action
		}
	}
	switch name {
	case "web_search":
		return "Web Search"
	case "web_fetch":
		return "Web Fetch"
	case "bash":
		return "Bash"
	case "powershell":
		return "PowerShell"
	case "read":
		return "Read"
	case "list":
		return "List"
	case "edit":
		return "Edit"
	case "write":
		return "Write"
	default:
		if name == "" {
			return "Tool"
		}
		return name
	}
}

// Approvals and Ctrl+O must show every argument, including whitespace inside commands.
func toolCallLines(name string, args map[string]any, status string, width int) []string {
	header := chatHeaderStyle.Render(tui.TerminalText(toolDisplayName(name)))
	if status != "" {
		header += chatMetaStyle.Render(" · " + tui.TerminalText(status))
	}
	lines := strings.Split(ansi.Hardwrap(header, width, true), "\n")
	// Put the target first, even when a large write takes several pages.
	first, prefix := "path", "path: "
	if isShellToolName(name) {
		first, prefix = "command", shellPromptPrefix(name)
	}
	value, hasFirst := rawStringArg(args, first)
	if hasFirst {
		lines = append(lines, toolArgumentRows(prefix+value, width)...)
	}
	if name == "edit" {
		if summary := editApprovalSummary(args); summary != "" {
			lines = append(lines, styledRows(summary, width, chatMetaStyle)...)
		}
	}
	for _, key := range slices.Sorted(maps.Keys(args)) {
		if hasFirst && key == first {
			continue
		}
		value := toolArgDisplayValue(args[key])
		if strings.Contains(value, "\n") {
			lines = append(lines, toolArgumentRows(key+":", width)...)
			lines = append(lines, indentLines(toolArgumentRows(value, width-2), "  ")...)
			continue
		}
		lines = append(lines, toolArgumentRows(key+": "+value, width)...)
	}
	return lines
}

func toolArgumentRows(value string, width int) []string {
	text := strings.ReplaceAll(tui.TerminalText(value), "\t", "    ")
	var rows []string
	for line := range strings.SplitSeq(text, "\n") {
		for {
			cut := chatDisplayWidthCut(line, width)
			rows = append(rows, line[:cut])
			if cut == len(line) {
				break
			}
			line = line[cut:]
		}
	}
	return rows
}

func isShellToolName(name string) bool {
	return name == "bash" || name == "powershell"
}

func formatDisplayArgs(args map[string]any) string {
	parts := make([]string, 0, len(args))
	for _, key := range slices.Sorted(maps.Keys(args)) {
		value := truncateRunes(fmt.Sprintf("%v", args[key]), 100)
		parts = append(parts, fmt.Sprintf("%s=%s", key, strconv.Quote(value)))
	}
	return strings.Join(parts, ", ")
}

func shellPromptPrefix(toolName string) string {
	if toolName == "powershell" {
		return "PS> "
	}
	return "$ "
}

func toolArgDisplayValue(value any) string {
	if value == nil {
		return "null"
	}
	if text, ok := value.(string); ok {
		return text
	}
	data, err := json.MarshalIndent(value, "", "  ")
	if err == nil {
		return string(data)
	}
	return fmt.Sprint(value)
}

func rawStringArg(args map[string]any, key string) (string, bool) {
	value, ok := args[key].(string)
	if !ok || strings.TrimSpace(value) == "" {
		return "", false
	}
	return value, true
}

func groupCompletedToolEntries(entries []chatEntry) []chatEntry {
	grouped := make([]chatEntry, 0, len(entries))
	for i := 0; i < len(entries); {
		if !isGroupableToolHistoryEntry(entries[i]) {
			grouped = append(grouped, entries[i])
			i++
			continue
		}

		var tools []chatEntry
		for i < len(entries) && isGroupableToolHistoryEntry(entries[i]) {
			if entries[i].role == "tool_group" {
				tools = append(tools, entries[i].tools...)
			} else {
				tools = append(tools, entries[i])
			}
			i++
		}
		if len(tools) == 1 {
			grouped = append(grouped, tools[0])
			continue
		}
		group := chatEntry{
			role:   "tool_group",
			label:  toolGroupSummary(tools),
			status: aggregateToolStatus(tools),
			tools:  tools,
		}
		grouped = append(grouped, newChatEntry(group))
	}
	return grouped
}

func isGroupableToolHistoryEntry(entry chatEntry) bool {
	return (entry.role == "tool" && isToolResultStatus(entry.status)) ||
		(entry.role == "tool_group" && len(entry.tools) > 0)
}

func aggregateToolStatus(tools []chatEntry) agent.ToolStatus {
	status := agent.ToolStatusDone
	for _, tool := range tools {
		switch tool.status {
		case agent.ToolStatusFailed:
			return agent.ToolStatusFailed
		case agent.ToolStatusDenied:
			status = agent.ToolStatusDenied
		case agent.ToolStatusSkipped, agent.ToolStatusDisabled:
			if status == agent.ToolStatusDone {
				status = tool.status
			}
		}
	}
	return status
}
