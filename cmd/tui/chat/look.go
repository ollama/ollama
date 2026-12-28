package chat

import (
	"cmp"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
	"github.com/ollama/ollama/internal/fileedit"
	"github.com/ollama/ollama/version"
	"github.com/pmezard/go-difflib/difflib"
)

// One gray, one band, and color only where it means something.
var (
	gray   = lipgloss.NewStyle().Foreground(lipgloss.AdaptiveColor{Light: "242", Dark: "248"})
	hint   = gray.Italic(true)
	bold   = lipgloss.NewStyle().Bold(true)
	bright = lipgloss.NewStyle()
	good   = lipgloss.NewStyle().Foreground(lipgloss.Color(chatAnsiGreen))
	bad    = lipgloss.NewStyle().Foreground(lipgloss.Color(chatAnsiRed))
	asks   = lipgloss.NewStyle().Foreground(lipgloss.Color(chatAnsiYellow))

	addedBand   = lipgloss.AdaptiveColor{Light: "#e2f6e9", Dark: "#12291a"}
	removedBand = lipgloss.AdaptiveColor{Light: "#fde8e8", Dark: "#341517"}
)

func shortPath(path string) string {
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		if rest, ok := strings.CutPrefix(path, home); ok && (rest == "" || rest[0] == filepath.Separator) {
			return "~" + rest
		}
	}
	return path
}

// closeMarks ends the code or bold still being written, so its marks don't show.
// A table shows whole rows, so its columns don't move at every word.
func closeMarks(text string) string {
	last := text[strings.LastIndexByte(text, '\n')+1:]
	if words := strings.TrimSpace(last); words != "" && strings.Trim(words, "`") == "" { // A fence, once it's whole.
		return strings.TrimSuffix(text[:len(text)-len(last)], "\n")
	}
	if strings.Count(text, "```")%2 == 1 || strings.HasPrefix(strings.TrimSpace(last), "``") {
		return text
	}
	isRow := func(line string) bool { return strings.HasPrefix(strings.TrimSpace(line), "|") }
	if strings.Trim(last, "#-*` \t") == "" || isRow(last) { // Marks alone aren't a heading or a list yet.
		done := strings.TrimSuffix(text[:len(text)-len(last)], "\n")
		before, header := "", done
		if i := strings.LastIndexByte(done, '\n'); i >= 0 {
			before, header = done[:i], done[i+1:]
		}
		if isRow(header) && !isRow(before[strings.LastIndexByte(before, '\n')+1:]) {
			return before
		}
		return done
	}
	if strings.Count(last, "`")%2 == 1 {
		return strings.TrimSuffix(text, "`") + map[bool]string{false: "`"}[strings.HasSuffix(last, "`")]
	}
	if strings.Count(last, "**")%2 == 1 {
		return strings.TrimSuffix(text, "**") + map[bool]string{false: "**"}[strings.HasSuffix(last, "**")]
	}
	return text
}

// renderAnswer wraps prose at words, across the whole terminal.
func renderAnswer(text string, width int, scrollback bool) string {
	r := answerRenderer(width)
	r.scrollback = scrollback
	return r.render(text)
}

func answerRenderer(width int) markdownRenderer {
	return markdownRenderer{width: max(12, width-1), scrollback: true}
}

func hang(rows []string) []string {
	out := make([]string, len(rows))
	for i, row := range rows {
		if row != "" {
			row = strings.Repeat(" ", gutter) + row
		}
		out[i] = row
	}
	return out
}

type verb struct{ now, past, do, ask string }

var toolVerbs = map[string]verb{
	"bash":       {"Running", "Ran", "Run", "Run this command?"},
	"powershell": {"Running", "Ran", "Run", "Run this command?"},
	"read":       {"Reading", "Read", "Read", "Read this file?"},
	"edit":       {"Editing", "Edited", "Edit", "Make this change to %s?"},
	"write":      {"Writing", "Wrote", "Write", "Write %s?"},
	"web_search": {"Searching", "Searched", "Search", "Search the web?"},
	"web_fetch":  {"Opening", "Opened", "Open", "Open this page?"},
	"skill":      {"Loading", "Loaded", "Load", "Use the %s skill?"},
}

func toolTarget(name string, args map[string]any) string {
	for _, key := range []string{"command", "query", "url", "path", "name"} {
		if value, ok := rawStringArg(args, key); ok {
			return strings.Join(strings.Fields(tui.TerminalText(value)), " ")
		}
	}
	return tui.TerminalText(formatDisplayArgs(args))
}

func toolVerb(name string) verb {
	if v, ok := toolVerbs[name]; ok {
		return v
	}
	name = tui.TerminalText(name)
	return verb{"Using " + name, "Used " + name, "Use " + name, "Use " + name + "?"}
}

func changeCount(added, removed int) (count string) {
	if added > 0 {
		count += " " + good.Render(fmt.Sprintf("+%d", added))
	}
	if removed > 0 {
		count += " " + bad.Render(fmt.Sprintf("−%d", removed))
	}
	return count
}

// trimRows keeps the start of a diff or an error.
func trimRows(rows []string, limit int) []string {
	more := len(rows) - limit
	if more <= 2 { // The note takes a row too.
		return rows
	}
	note := gray.Render(fmt.Sprintf("%d more line%s", more, pluralSuffix(more))) + "   ctrl+o" + gray.Render(" to expand")
	return append(slices.Clone(rows[:limit]), note)
}

var hunkHeader = regexp.MustCompile(`^@@ -(\d+)(?:,\d+)? \+(\d+)`)

type diffLine struct {
	number     int
	mark, text string
}

// diffRows numbers a unified diff and drops its file and hunk headers.
func diffRows(path, diff string, width int) (rows []string, added, removed int) {
	var hunk []diffLine
	flush := func() {
		rows, hunk = append(rows, codeRows(path, hunk, width)...), nil
	}
	oldLine, newLine, hunks := 0, 0, 0
	for line := range strings.SplitSeq(strings.TrimRight(tui.TerminalText(diff), "\n"), "\n") {
		if m := hunkHeader.FindStringSubmatch(line); m != nil {
			fmt.Sscan(m[1], &oldLine)
			fmt.Sscan(m[2], &newLine)
			flush()
			if hunks++; hunks > 1 {
				rows = append(rows, gray.Render("     ⋯"))
			}
			continue
		}
		if hunks == 0 {
			continue
		}
		if strings.TrimSpace(line) == "" && len(rows) == 0 && len(hunk) == 0 {
			oldLine++
			newLine++
			continue
		}
		mark, text := byte(' '), ""
		if line != "" {
			mark, text = line[0], line[1:]
		}
		switch mark {
		case '+':
			hunk = append(hunk, diffLine{newLine, "+", text})
			newLine++
			added++
		case '-':
			hunk = append(hunk, diffLine{oldLine, "−", text})
			oldLine++
			removed++
		case ' ':
			hunk = append(hunk, diffLine{newLine, " ", text})
			oldLine++
			newLine++
		default:
			flush()
			rows = append(rows, gray.Render("     "+line))
		}
	}
	flush()
	return rows, added, removed
}

// codeRows draws lines that belong together. The old and the new version are
// each colored as a whole.
func codeRows(path string, lines []diffLine, width int) (rows []string) {
	colored := make([]string, len(lines))
	for _, side := range []string{"+", "−"} {
		var at []int
		var source []string
		for i, line := range lines {
			if line.mark == side || line.mark == " " {
				at, source = append(at, i), append(source, strings.ReplaceAll(tui.TerminalText(line.text), "\t", "    "))
			}
		}
		if len(source) == 0 {
			continue
		}
		for i, text := range colorLines(path, source) {
			if line := lines[at[i]]; line.mark == side || side == "+" {
				colored[at[i]] = text
			}
		}
	}
	for i, line := range lines {
		rows = append(rows, diffRow(line.number, line.mark, colored[i], width)...)
	}
	return rows
}

// diffRow wraps long lines, so an approval never hides part of a change.
func diffRow(number int, mark, text string, width int) (rows []string) {
	style, bg := bright, lipgloss.TerminalColor(lipgloss.NoColor{})
	switch mark {
	case "+":
		style, bg = good, addedBand
	case "−":
		style, bg = bad, removedBand
	}
	for i, part := range wrapHighlightedMarkdownCode(text, max(1, width-9)) {
		n, m := fmt.Sprintf("%5d", number), mark
		if i > 0 || number == 0 {
			n = "     "
		}
		if i > 0 {
			m = " "
		}
		if mark == " " {
			rows = append(rows, gray.Render(n)+"    "+part)
			continue
		}
		rows = append(rows, gray.Background(bg).Render(n+" ")+style.Background(bg).Render(m)+onColor(bg, "  "+padRenderedLine(part, width-9))+"\x1b[0m")
	}
	return rows
}

// changeRows shows an edit or a new file as the change it will make. It keeps
// every changed line, so the person approves exactly what they see.
func changeRows(call agent.ApprovalToolCall, dir string, width int) (rows []string) {
	path := callPath(call, dir)
	const limit = 256 << 10
	var file string
	if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() && info.Size() < limit {
		data, _ := os.ReadFile(path)
		file = string(data)
	}
	if call.ToolName == "write" {
		content, _ := call.Args["content"].(string)
		return previewDiff(path, file, content, width)
	}
	plan, err := fileedit.Parse(call.Args)
	if err != nil {
		return nil
	}
	if updated, _, err := plan.Apply(path, file, limit); err == nil {
		return previewDiff(path, file, updated, width)
	}

	// Without the file, show the exact fragments. A trailing newline can
	// join or split lines even when the visible text is identical.
	for i, edit := range plan.Edits {
		if i > 0 {
			rows = append(rows, gray.Render("     ⋯"))
		}
		var lines []diffLine
		for _, line := range splitLines(edit.OldText) {
			lines = append(lines, diffLine{0, "−", strings.TrimSuffix(line, "\n")})
		}
		for _, line := range splitLines(edit.NewText) {
			lines = append(lines, diffLine{0, "+", strings.TrimSuffix(line, "\n")})
		}
		rows = append(rows, codeRows(path, lines, width)...)
		rows = append(rows, newlineChange(edit.OldText, edit.NewText, width)...)
	}
	return rows
}

func previewDiff(path, before, after string, width int) []string {
	diff, err := difflib.GetUnifiedDiffString(difflib.UnifiedDiff{
		A: splitLines(before), B: splitLines(after), Context: 2,
	})
	if err != nil {
		return nil
	}
	rows, _, _ := diffRows(path, diff, width)
	if before == "" || after == "" {
		return rows // There's no last line to compare.
	}
	return append(rows, newlineChange(before, after, width)...)
}

// Unified diffs normalize the last line of each input.
func newlineChange(before, after string, width int) []string {
	had, has := strings.HasSuffix(before, "\n"), strings.HasSuffix(after, "\n")
	if had == has {
		return nil
	}
	if has {
		return styledRows("  Adds trailing newline", width, good)
	}
	return styledRows("  Removes trailing newline", width, bad)
}

func callPath(call agent.ApprovalToolCall, dir string) string {
	path, _ := rawStringArg(call.Args, "path")
	if filepath.IsAbs(path) {
		return path
	}
	return filepath.Join(dir, path)
}

func splitLines(text string) []string {
	if text == "" {
		return nil
	}
	return difflib.SplitLines(strings.TrimSuffix(tui.TerminalText(text), "\n"))
}

func approvalTitle(req agent.ApprovalRequest) string {
	if len(req.Calls) != 1 {
		return fmt.Sprintf("Allow these %d steps?", len(req.Calls))
	}
	call := req.Calls[0]
	ask := toolVerb(call.ToolName).ask
	if call.ToolName == "write" {
		ask = "Create %s?"
		if info, err := os.Stat(callPath(call, req.WorkingDir)); err == nil && !info.IsDir() {
			ask = "Replace %s?"
		}
	}
	if strings.Contains(ask, "%s") {
		ask = fmt.Sprintf(ask, approvalTarget(call))
	}
	return ask
}

func approvalTarget(call agent.ApprovalToolCall) string {
	if call.ToolName == "edit" || call.ToolName == "write" {
		if path, ok := rawStringArg(call.Args, "path"); ok {
			return strings.ReplaceAll(tui.TerminalText(path), "\t", "    ")
		}
	}
	return toolTarget(call.ToolName, call.Args)
}

func approvalBody(req agent.ApprovalRequest, width int) []string {
	var lines []string
	if req.DeniedReview != nil {
		lines = append(reviewLines(req.DeniedReview, width), "")
	}
	for i, call := range req.Calls {
		if i > 0 {
			lines = append(lines, "")
		}
		if call.ToolName == "edit" || call.ToolName == "write" {
			if rows := changeRows(call, req.WorkingDir, width); len(rows) > 0 {
				if len(req.Calls) > 1 {
					head := bold.Render(toolVerb(call.ToolName).do) + " " + approvalTarget(call)
					lines = append(lines, strings.Split(ansi.Hardwrap(head, width, true), "\n")...)
				}
				lines = append(lines, rows...)
				if all, _ := call.Args["replace_all"].(bool); all {
					lines = append(lines, asks.Render("  Changes every match in the file"))
				}
				continue
			}
		}
		if command, ok := rawStringArg(call.Args, "command"); ok && isShellToolName(call.ToolName) {
			rows := toolArgumentRows(command, width-6)
			if len(req.Calls) > 1 {
				rows[0] = bold.Render("Run") + " " + rows[0]
			}
			lines = append(lines, indentLines(rows, "  ")...)
			lines = append(lines, shellOptions(call.Args, width, true)...)
			continue
		}
		head := toolTarget(call.ToolName, call.Args)
		if len(req.Calls) > 1 {
			head = bold.Render(toolVerb(call.ToolName).do) + " " + head
		}
		// One plain argument needs no label. Show the rest as they are.
		if len(call.Args) == 1 {
			lines = append(lines, indentLines(strings.Split(ansi.Hardwrap(head, width-2, true), "\n"), "  ")...)
			if call.ToolName == "web_search" || call.ToolName == "web_fetch" {
				lines = append(lines, gray.Render("  Goes through Ollama Cloud."))
			}
			continue
		}
		lines = append(lines, indentLines(toolCallLines(call.ToolName, call.Args, "", width-2), "  ")...)
	}
	return lines
}

// shellOptions keeps the approval and expanded output in sync.
func shellOptions(args map[string]any, width int, description bool) (lines []string) {
	if says, ok := rawStringArg(args, "description"); ok && description {
		lines = append(lines, "")
		lines = append(lines, styledRows("  "+tui.TerminalText(says), width, gray)...)
	}
	for _, key := range slices.Sorted(maps.Keys(args)) {
		if key != "command" && key != "description" {
			text := fmt.Sprintf("  %s %s", tui.TerminalText(key), tui.TerminalText(toolArgDisplayValue(args[key])))
			lines = append(lines, styledRows(text, width, gray)...)
		}
	}
	return lines
}

// bottom puts the last line of the screen at the terminal's right edge.
func bottom(text string, width int) string {
	text = ansi.Truncate(text, width, "…")
	return strings.Repeat(" ", max(0, width-lipgloss.Width(text))) + text
}

// keys lists what the keys do here.
func keys(width int, pairs ...string) string {
	var out []string
	for i := 0; i+1 < len(pairs); i += 2 {
		out = append(out, pairs[i]+" "+pairs[i+1])
	}
	return bottom(gray.Render(strings.Join(out, "   ")), width)
}

// step is what's happening now, as the last row of the steps: a command, or the
// model when no words are coming.
func (m *chatModel) step() *chatEntry {
	live := &m.transcript.live
	now, word := chatEntry{role: "tool", status: agent.ToolStatusRunning}, live.word
	for _, special := range []string{"Compacting", "Verifying"} {
		if strings.HasPrefix(live.status, special) {
			word = special
		}
	}
	switch {
	case m.turn.ctx.Err() != nil:
		now.label = "Stopping"
	case m.asking != nil:
		now.label = "Waiting to ask you something"
	case strings.HasPrefix(live.status, "Retrying"):
		now.label = strings.TrimSuffix(live.status, "…")
	case live.running != nil:
		now = *live.running
		now.took = time.Since(now.started)
	case word == "":
		return nil
	default:
		now.took, now.tokens = time.Since(live.since), m.transcript.tally.shown
		now.label = word + fmt.Sprintf("%-3s", "..."[:1+now.took/(400*time.Millisecond)%3])
	}
	return &now
}

// unread estimates how much of a request the model hasn't seen: what came after
// its last reply, or all of it for a model that hasn't replied yet.
func (m *chatModel) unread(req api.ChatRequest) int {
	messages, tools := req.Messages, req.Tools
	for i, msg := range slices.Backward(messages) {
		if msg.Role == "assistant" && m.answered == m.state.Model {
			messages, tools = messages[i+1:], nil
			break
		}
	}
	return agent.NewPromptBudget(0, 0, "", tools, "").Estimate(messages)
}

// wait picks the word for a wait. The first shows at once and stays a second. One
// that would replace another has to last a second, so nothing flashes by.
func (m *chatModel) wait() {
	live, word := &m.transcript.live, "Working"
	switch {
	case live.running != nil:
		word = "" // The command shows itself.
	case live.status == "Thinking…":
		word = "Thinking"
	case !m.state.Loaded && m.answered != m.state.Model:
		word = "Loading " + tui.TerminalText(m.state.Model)
	case live.reading >= 1024: // Less is over before it's worth reading about.
		word = "Reading " + tokenEstimate(live.reading) + " tokens"
	}
	if word != live.doing {
		live.doing, live.doingSince = word, time.Now()
	}
	from := live.doingSince
	if live.word == "" || word == "Thinking" {
		from = live.since
	}
	if live.reading > 0 && live.word == "" || time.Since(from) >= time.Second {
		live.word = word
	}
}

// header opens a conversation with where Ollama will be working.
func (m *chatModel) header() block {
	dir := tui.TerminalText(shortPath(m.state.Dir))
	text := func(width int) string {
		name := bold.Render("Ollama")
		at := func(room int) string { // The end of a path says the most.
			if over := lipgloss.Width(dir) - room; over > 0 {
				return gray.Render(ansi.TruncateLeft(dir, over+1, "…"))
			}
			return gray.Render(dir)
		}
		if beside := width - carrotWidth - 3; hasGrays() && beside >= 20 {
			return besideCarrot([...]string{name, gray.Render(version.Version), at(beside)})
		}
		return name + "  " + at(width-8)
	}
	return block{gap: noRow, lay: func(width, from int) []rowAt {
		rows := fixedRows(strings.Split(text(width), "\n"))
		rows[len(rows)-1].end = len(carrot) // A narrow window has it all in one row.
		return between(rows, from, len(carrot))
	}}
}

// footer sits under the prompt: any notice, and at the other edge how much
// Ollama may do on its own, the model, and how full its context is.
func (m *chatModel) footer(width int) string {
	s := m.state
	name := tui.TerminalText(s.Model)
	for _, suffix := range []string{":cloud", "-cloud", " (cloud)"} {
		if local, ok := strings.CutSuffix(name, suffix); ok {
			name = local + " cloud"
			break
		}
	}
	effort := cmp.Or(m.pendingEffort, s.ThinkingEffort)
	if effort == "" || effort == "auto" {
		effort = s.DefaultEffort
	}
	switch effort {
	case "":
	case "true", "on":
		name += " thinking on"
	case "false", "off":
		name += " thinking off"
	default:
		name += " " + effort
	}
	full := ""
	if s.Context > 0 { // As wide at 5% as at 100%, so the model never moves.
		full = fmt.Sprintf(" %3d%%", min(100, 100*m.transcript.tokens/s.Context))
	}
	mode := ""
	if s.Permissions != nil {
		word := s.Permissions.EffectiveMode(s.Reviewer != "").String()
		if s.ReviewerPending && s.Permissions.Mode() == agent.ApprovalModeAuto {
			word = "auto"
		}
		icon, style := "⏸", gray
		switch word {
		case "auto":
			icon = "▶"
		case "full":
			icon, style = "▶▶", bad
		}
		mode = style.Render(icon + " " + word)
	}
	const gap = "   "
	name = ansi.Truncate(name, max(0, width-gutter-lipgloss.Width(mode+gap+full)), "…")
	right := []string{gap + mode, gray.Render(gap + name), gray.Render(full)}
	if name == "" {
		right = right[:1]
	}
	left := strings.Repeat(" ", gutter)
	if m.notice != "" { // It covers what it needs, and the rest stays in place.
		left = ansi.Truncate(left+gray.Render(tui.TerminalText(m.notice)), width, "…")
		for len(right) > 0 && lipgloss.Width(left+strings.Join(right, "")) > width {
			right = right[1:]
		}
	}
	line := strings.TrimPrefix(strings.Join(right, ""), gap)
	if lipgloss.Width(line) == 0 {
		return left // Terminals disagree on whether spaces at the end wrap.
	}
	return left + bottom(line, width-lipgloss.Width(left))
}
