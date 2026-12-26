package chat

import (
	"path"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
)

// Steps in a row are one piece of work. Up to a few keep a row each. More fold
// into a sentence, and while they run the latest ones scroll by under it.
const (
	stepRowsShown = 3
	stepTimeAfter = 3 * time.Second
	workTimeAfter = 10 * time.Second
)

// folds reports whether a step joins the ones around it. A change to a file
// stands on its own, and so does a step the person refused.
func (e chatEntry) folds() bool {
	return e.role == "tool" && e.detail != "edit" && e.detail != "write" &&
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

// stepLine is one step on one row: what it was in the terminal's own color, and
// the rest in gray.
func stepLine(e chatEntry, width int, withCommand bool) string {
	var line, command string
	verb := toolVerb(e.detail).past
	if e.status == agent.ToolStatusRunning {
		verb = toolVerb(e.detail).now
	}
	if e.label != "" {
		line = gray.Render(e.label)
	} else if isShellToolName(e.detail) {
		var words string
		if words, command = shellStep(e.args, e.dir); words != "" {
			line = words
		} else {
			line, command = gray.Render(verb)+" "+command, ""
		}
	} else {
		line = gray.Render(verb) + " " + toolTarget(e.detail, e.args)
	}
	after := ""
	if e.status == agent.ToolStatusFailed {
		after = " " + bad.Render("failed")
	}
	took := ""
	if e.took >= stepTimeAfter || e.status == agent.ToolStatusRunning && e.took >= time.Second {
		took = gray.Render("   " + tookText(e.took))
		if e.tokens > 0 {
			took += gray.Render("   " + countOf(e.tokens, "token"))
		}
	}
	room := width - lipgloss.Width(after) - lipgloss.Width(took)
	line = ansi.Truncate(line, room, "…") + after
	if left := room + lipgloss.Width(after) - lipgloss.Width(line); withCommand && command != "" && left > 12 {
		line += gray.Render("   " + ansi.Truncate(command, left-3, "…"))
	}
	return line + took
}

// workLine is a run of steps as one sentence.
func workLine(steps []chatEntry, width int) string {
	var files, skills, others []string
	commands, searches, pages, failed := 0, 0, 0, 0
	for _, e := range steps {
		if e.status == agent.ToolStatusFailed {
			failed++
		}
		target := toolTarget(e.detail, e.args)
		add := func(to *[]string, name string) {
			if !slices.Contains(*to, name) {
				*to = append(*to, name)
			}
		}
		switch {
		case isShellToolName(e.detail):
			commands++
		case e.detail == "read":
			add(&files, path.Base(strings.ReplaceAll(target, `\`, "/")))
		case e.detail == "web_search":
			searches++
		case e.detail == "web_fetch":
			pages++
		case e.detail == "skill":
			add(&skills, target)
		default:
			add(&others, tui.TerminalText(e.detail))
		}
	}
	var parts []string
	part := func(verb, what string) {
		if len(parts) == 0 {
			verb = strings.ToUpper(verb[:1]) + verb[1:]
		}
		parts = append(parts, gray.Render(verb+" ")+what)
	}
	if n := len(files); n > 0 {
		names := strings.Join(files, ", ")
		if n > stepRowsShown || lipgloss.Width(names) > width/2 {
			names = countOf(n, "file")
		}
		part("read", names)
	}
	if commands > 0 {
		part("ran", countOf(commands, "command"))
	}
	if searches == 1 {
		part("searched", "the web")
	} else if searches > 1 {
		part("searched", "the web "+formatInteger(searches)+" times")
	}
	if pages > 0 {
		part("opened", countOf(pages, "page"))
	}
	if len(skills) > 0 {
		part("loaded", strings.Join(skills, ", "))
	}
	if len(others) > 0 {
		part("used", strings.Join(others, ", "))
	}
	line := strings.Join(parts, gray.Render(", "))
	if failed > 0 {
		line += gray.Render(", ") + bad.Render(formatInteger(failed)+" failed")
	}
	first, last := steps[0], steps[len(steps)-1]
	if took := last.started.Add(last.took).Sub(first.started); !first.started.IsZero() && took >= workTimeAfter {
		line += gray.Render("   " + tookText(took))
	}
	return ansi.Truncate(line, width, "…")
}

// groupRows draws steps in a row, with the thinking between them if it's shown.
func groupRows(steps []chatEntry, width int, show showing, live bool) []string {
	var rows []string
	var group []chatEntry
	add := func(lines []string) {
		if len(rows) > 0 && len(lines) > 0 {
			rows = append(rows, "")
		}
		rows = append(rows, lines...)
	}
	flush := func(last bool) {
		switch {
		case len(group) == 0:
		case show.output:
			for _, step := range group {
				add(stepRows(step, width, true))
			}
		default:
			done := group
			if group[len(group)-1].status == agent.ToolStatusRunning {
				done = group[:len(group)-1]
			}
			var lines []string
			indent := ""
			if len(done) > stepRowsShown {
				lines, indent = append(lines, workLine(done, width)), "  "
				group = group[len(group)-stepRowsShown:]
				if !live || !last {
					group = nil
				}
			} else if len(done) == 1 {
				lines, group = stepRows(done[0], width, false), group[1:]
			}
			for _, step := range group {
				lines = append(lines, indent+stepLine(step, width-len(indent), true))
			}
			add(lines)
		}
		group = nil
	}
	for _, step := range steps {
		if step.role != "thinking" {
			if !step.folds() {
				flush(false)
			}
			group = append(group, step)
		} else if show.thinking {
			flush(false)
			add(thoughtRows(step.content, width))
		}
	}
	flush(true)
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
