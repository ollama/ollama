package chat

import (
	"regexp"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
)

// Steps show one by one as they run and all stay when they're done, in gray, so
// the words stand out and nothing moves.
const stepTimeAfter = time.Second

// folds reports whether a step joins the ones around it. An edit shows its
// change, and a step the person refused says so.
func (e chatEntry) folds() bool {
	return e.role == "thinking" || e.role == "tool" && e.detail != "edit" &&
		(e.status == agent.ToolStatusDone || e.status == agent.ToolStatusFailed || e.status == agent.ToolStatusRunning)
}

var (
	intoFolder  = regexp.MustCompile(`^cd ("[^"]*"|'[^']*'|[^\s;&|]+) *&& *`)
	chain       = regexp.MustCompile(`&&|\|\||[;|\n]`)
	exitStatus  = regexp.MustCompile(`^exit status \d+$`)
	repeatedTag = regexp.MustCompile(`^(npm (error|ERR!)|error:|stderr:|stdout:)$`)
)

// shellStep is what a command is for, in the model's words, and the command. A
// short command speaks for itself.
func shellStep(args map[string]any, dir string) (words, command string) {
	command = toolTarget("bash", args)
	if m := intoFolder.FindStringSubmatch(command); m != nil {
		if to := strings.Trim(m[1], `"'`); to == "." || to == dir || to == shortPath(dir) {
			command = command[len(m[0]):]
		}
	}
	words, _ = rawStringArg(args, "description")
	words = strings.TrimSuffix(strings.Join(strings.Fields(tui.TerminalText(words)), " "), ".")
	if len(command) <= 48 && !chain.MatchString(command) {
		words = ""
	}
	return words, command
}

// stepLine is one step on one row, bright while it matters.
func stepLine(e chatEntry, width int, bright bool) string {
	verb, target := toolVerb(e.detail).past, toolTarget(e.detail, e.args)
	if e.status == agent.ToolStatusRunning {
		verb = toolVerb(e.detail).now
	}
	if isShellToolName(e.detail) {
		words, command := shellStep(e.args, e.dir)
		if target = command; words != "" {
			verb, target = words, ""
		}
	}
	if e.label != "" {
		verb, target = e.label, ""
	}
	after := ""
	if e.status == agent.ToolStatusFailed {
		after = " " + bad.Render("failed")
	}
	if e.took >= stepTimeAfter {
		took := tookText(e.took)
		if e.tokens > 0 {
			took += "   " + countOf(e.tokens, "token")
		}
		after += gray.Render("   " + took)
	}
	return ansi.Truncate(stepText(verb, target, bright), width-lipgloss.Width(after), "…") + after
}

func stepText(verb, target string, bright bool) string {
	switch {
	case target == "":
		return gray.Render(verb)
	case bright:
		return gray.Render(verb) + " " + target
	}
	return gray.Render(verb + " " + target)
}

// groupRows draws steps in a row, with the thinking between them if it's shown.
func groupRows(steps []chatEntry, width int, show showing, live bool) []rowAt {
	var rows []rowAt
	var group []int
	add := func(apart bool, at int, lines ...string) {
		if apart && len(rows) > 0 && len(lines) > 0 {
			rows = append(rows, emptyRow)
		}
		for _, line := range lines {
			rows = append(rows, rowAt{text: line, end: at + 1})
		}
	}
	flush := func(live bool) {
		for n, i := range group {
			switch {
			case show.output:
				add(true, i, stepRows(steps[i], width, true)...)
			case len(group) == 1 && !live:
				add(true, i, stepRows(steps[i], width, false)...)
			default:
				add(n == 0, i, stepLine(steps[i], width, live))
			}
		}
		group = nil
	}
	for i, step := range steps {
		switch {
		case step.role != "thinking":
			group = append(group, i)
		case show.thinking:
			flush(false)
			add(true, i, thoughtRows(step.content, width)...)
		}
	}
	flush(live)
	return rows
}

// failureRows is the start of what went wrong, without the parts that say nothing.
func failureRows(output string, width int) []string {
	var rows []string
	for line := range strings.SplitSeq(ansi.Strip(strings.TrimPrefix(output, "Error: ")), "\n") {
		if line = strings.TrimSpace(line); line != "" && !exitStatus.MatchString(line) && !repeatedTag.MatchString(line) {
			rows = append(rows, "  "+gray.Render(ansi.Truncate(line, width-2, "…")))
		}
	}
	return trimRows(rows, 2)
}
