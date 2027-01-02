package chat

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/cmd/tui"
)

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

func toolDisplayName(name string) string {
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
		header += chatMetaStyle.Render(" (" + tui.TerminalText(status) + ")")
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

func plainOutput(output string) string {
	lines := strings.Split(strings.ReplaceAll(output, "\r\n", "\n"), "\n")
	for i, line := range lines {
		line = strings.TrimRight(ansi.Strip(line), "\r")
		lines[i] = line[strings.LastIndexByte(line, '\r')+1:]
	}
	return strings.Join(lines, "\n")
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
