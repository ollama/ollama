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

// Steps show one by one as they run, the latest few when there are many. Once
// they're done they are one gray line, so the words stand out.
const (
	stepsShown    = 3
	filesNamed    = 3
	stepTimeAfter = time.Second
	workTimeAfter = 10 * time.Second
)

// folds reports whether a step joins the ones around it. An edit shows its
// change, and a step the person refused says so.
func (e chatEntry) folds() bool {
	return e.role == "tool" && e.detail != "edit" &&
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

// workLine is a run of steps as one sentence.
func workLine(steps []chatEntry, width int) string {
	var read, wrote, skills, others []string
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
			add(&read, path.Base(strings.ReplaceAll(target, `\`, "/")))
		case e.detail == "write":
			add(&wrote, path.Base(strings.ReplaceAll(target, `\`, "/")))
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
		parts = append(parts, gray.Render(verb+" "+what))
	}
	for _, files := range []struct {
		verb  string
		names []string
	}{{"read", read}, {"wrote", wrote}} {
		names := strings.Join(files.names, ", ")
		if n := len(files.names); n > filesNamed || lipgloss.Width(names) > width/2 {
			names = countOf(n, "file")
		}
		if names != "" {
			part(files.verb, names)
		}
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
	flush := func(live bool) {
		var lines []string
		switch {
		case show.output:
			for _, step := range group {
				add(stepRows(step, width, true))
			}
		case live:
			// The one in progress goes under the ones that are done.
			if earlier := len(group) - stepsShown; earlier > 1 {
				lines, group = append(lines, workLine(group[:earlier], width)), group[earlier:]
			}
			for _, step := range group {
				lines = append(lines, stepLine(step, width, true))
			}
		case len(group) == 1:
			lines = stepRows(group[0], width, false)
		case len(group) > 1:
			lines = append(lines, workLine(group, width))
		}
		add(lines)
		group = nil
	}
	for _, step := range steps {
		switch {
		case step.role != "thinking":
			group = append(group, step)
		case show.thinking:
			flush(false)
			add(thoughtRows(step.content, width))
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
