package chat

import (
	"regexp"
	"strings"
	"time"

	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
)

// A step says what it did in one row, and what came of it only if that matters. The
// reader has the rest.
const (
	stepTimeAfter = time.Second
	changesShown  = 16
	failureShown  = 6
)

var intoFolder = regexp.MustCompile(`^cd ("[^"]*"|'[^']*'|[^\s;&|]+) *&& *`)

func stepBlock(e chatEntry) block {
	return block{
		step: true,
		lay: func(width, from int) []rowAt {
			var rows []rowAt
			for _, row := range stepRows(e, width) {
				rows = append(rows, rowAt{text: row, end: 1})
			}
			return between(rows, from, 1)
		},
		full: func(width int) []string { return fullStep(e, width) },
	}
}

// thoughtBlock is thinking that's done.
func thoughtBlock(text string) block {
	lines := strings.Split(strings.TrimRight(text, " \t\r\n"), "\n")
	return block{thought: true, lay: func(width, from int) (rows []rowAt) {
		for i := from; i < len(lines); i++ {
			for _, row := range wrapThought(lines[i], width) {
				rows = append(rows, rowAt{text: row.text, end: i + 1})
			}
		}
		return rows
	}}
}

func wrapThought(text string, width int) []rowAt {
	text = strings.TrimSuffix(text, "\r")
	rows := wrapRows(tui.TerminalText(text), max(12, width-1))
	for i := range rows {
		rows[i].text = hint.Render(rows[i].text)
	}
	return rows
}

// shellCommand leaves out going to the folder that Ollama is in anyway.
func shellCommand(e chatEntry) string {
	command, _ := rawStringArg(e.args, "command")
	command = strings.TrimSpace(strings.ReplaceAll(tui.TerminalText(command), "\t", "    "))
	if m := intoFolder.FindStringSubmatch(command); m != nil {
		if to := strings.Trim(m[1], `"'`); to == "." || to == e.dir || to == shortPath(e.dir) {
			command = command[len(m[0]):]
		}
	}
	return command
}

// stepLine is a step in one row: "Read notes.md", or "$ go test" for a command.
func stepLine(e chatEntry, width int, after string) string {
	what, target := toolVerb(e.detail).do, toolTarget(e.detail, e.args)
	if isShellToolName(e.detail) {
		var more bool
		what = strings.TrimSpace(shellPromptPrefix(e.detail))
		if target, _, more = strings.Cut(shellCommand(e), "\n"); more {
			target += " …"
		}
	}
	if e.took >= stepTimeAfter {
		after += gray.Render("   " + tookText(e.took))
	}
	return ansi.Truncate("  "+gray.Render(what)+" "+target, width-ansi.StringWidth(after), "…") + after
}

func stepRows(e chatEntry, width int) []string {
	note := func(text string) string { return gray.Render(ansi.Truncate("    "+text, width, "…")) }
	switch e.status {
	case agent.ToolStatusDenied:
		return []string{stepLine(e, width, ""), note("Not allowed.")}
	case agent.ToolStatusSkipped, agent.ToolStatusDisabled:
		return []string{stepLine(e, width, ""), note("Skipped.")}
	case agent.ToolStatusFailed:
		rows := []string{stepLine(e, width, "")}
		why, output, _ := strings.Cut(strings.TrimPrefix(stepOutput(e), "Error: "), "\n")
		rows = append(rows, bad.Render(ansi.Truncate("    "+why, width, "…")))
		var last []string
		for line := range strings.SplitSeq(output, "\n") {
			if strings.TrimSpace(line) != "" {
				last = append(last, note(line))
			}
		}
		if more := len(last) - failureShown; more > 1 { // The note takes a row too.
			rows, last = append(rows, "    "+moreRows(more)), last[more:]
		}
		return append(rows, last...)
	}
	changes, added, removed := stepChanges(e, width-4)
	rows := []string{stepLine(e, width, changeCount(added, removed))}
	more := len(changes) - changesShown
	if more > 1 {
		changes = changes[:changesShown]
	}
	rows = append(rows, indentLines(drawDiff(changes), "    ")...)
	if more > 1 {
		rows = append(rows, "    "+moreRows(more))
	}
	return rows
}

// fullStep is all there is to know about a step.
func fullStep(e chatEntry, width int) []string {
	changes, added, removed := stepChanges(e, width-4)
	rows := []string{stepLine(e, width, changeCount(added, removed))}
	if isShellToolName(e.detail) {
		if command, _ := rawStringArg(e.args, "command"); command != "" {
			rows = indentLines(toolArgumentRows(shellPromptPrefix(e.detail)+command, width-2), "  ")
		}
		if about := shellOptions(e.args, width-2, true); len(about) > 0 {
			if about[0] == "" {
				about = about[1:]
			}
			rows = append(append(rows, indentLines(about, "  ")...), "") // Apart from the output.
		}
	}
	rows = append(rows, indentLines(e.approval.lines(width-4), "    ")...)
	switch output := stepOutput(e); {
	case len(changes) > 0:
		return append(rows, indentLines(drawDiff(changes), "    ")...)
	case e.detail == "write" && e.status == agent.ToolStatusDone:
		content, _ := e.args["content"].(string)
		path, _ := rawStringArg(e.args, "path")
		lines := strings.Split(strings.TrimSuffix(strings.ReplaceAll(tui.TerminalText(content), "\t", "    "), "\n"), "\n")
		for _, line := range colorLines(path, lines) {
			rows = append(rows, indentLines(wrapHighlightedMarkdownCode(line, width-4), "    ")...)
		}
	case output != "":
		rows = append(rows, indentLines(styledRows(output, width-4, gray), "    ")...)
	}
	return trimBlank(rows)
}

func stepOutput(e chatEntry) string {
	return strings.Trim(strings.ReplaceAll(stripInternalToolTruncationMarkers(ansi.Strip(e.content)), "\t", "    "), "\n")
}

// stepChanges is what an edit changed.
func stepChanges(e chatEntry, width int) (rows []diffRow, added, removed int) {
	switch e.detail {
	case "edit":
		if _, diff, ok := strings.Cut(stepOutput(e), "\n"); ok && looksLikeUnifiedDiff(diff) {
			path, _ := rawStringArg(e.args, "path")
			return diffRows(path, diff, width)
		}
	case "write": // All of it is new. How much is enough.
		if content, _ := e.args["content"].(string); e.status == agent.ToolStatusDone && content != "" {
			added = strings.Count(strings.TrimSuffix(content, "\n"), "\n") + 1
		}
	}
	return nil, added, removed
}

func summaryBlock(e chatEntry) block {
	line := func(width int) string {
		return ansi.Truncate(gray.Render("Compacted conversation"+e.label+"."), width, "…")
	}
	return block{
		lay: func(width, from int) []rowAt { return between([]rowAt{{text: line(width), end: 1}}, from, 1) },
		full: func(width int) []string {
			summary := styledRows(ansi.Strip(renderAnswer(e.content, width-2, false)), width-2, gray)
			return append([]string{line(width)}, indentLines(summary, "  ")...)
		},
	}
}
