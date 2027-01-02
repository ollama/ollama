package chat

import (
	"cmp"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
	"github.com/ollama/ollama/internal/fileedit"
	"github.com/pmezard/go-difflib/difflib"
)

// One gray, one band, and color only where it means something.
var (
	gray = lipgloss.NewStyle().Foreground(lipgloss.AdaptiveColor{Light: "242", Dark: "248"})
	hint = gray.Italic(true)
	bold = lipgloss.NewStyle().Bold(true)
	good = lipgloss.NewStyle().Foreground(lipgloss.Color(chatAnsiGreen))
	bad  = lipgloss.NewStyle().Foreground(lipgloss.Color(chatAnsiRed))
	asks = lipgloss.NewStyle().Foreground(lipgloss.Color(chatAnsiYellow))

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
	bold := findBold(last)
	if stars := len(last) - len(strings.TrimRight(last, "*")); stars == 2 || stars == 3 {
		at := len(last) - stars
		if slices.ContainsFunc(bold.all, func(m boldMark) bool {
			return m.at == at || m.end == at && stars == 2
		}) {
			return closeMarks(text[:len(text)-2]) // What comes next decides what they are.
		}
	}
	for i, n := range bold.open {
		if start := bold.all[n]; !start.quiet && last[start.at] == '*' {
			end := len(strings.TrimRight(text, " \t*"))
			if end <= len(text)-len(last)+start.at {
				break // It's all marks so far.
			}
			return text[:end] + strings.Repeat("**", len(bold.open)-i) + text[end:]
		}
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

type verb struct{ do, ask string }

var toolVerbs = map[string]verb{
	"bash":       {"Run", "Run this command?"},
	"powershell": {"Run", "Run this command?"},
	"read":       {"Read", "Read this file?"},
	"edit":       {"Edit", "Make this change to %s?"},
	"write":      {"Write", "Write %s?"},
	"web_search": {"Search", "Search the web?"},
	"web_fetch":  {"Open", "Open this page?"},
	"skill":      {"Load", "Use the %s skill?"},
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
	return verb{"Use " + name, "Use " + name + "?"}
}

func changeCount(added, removed int) (count string) {
	if added > 0 {
		count += " " + good.Render(fmt.Sprintf("+%d", added))
	}
	if removed > 0 {
		count += " " + bad.Render(fmt.Sprintf("-%d", removed))
	}
	return count
}

func moreRows(n int) string {
	return gray.Render(fmt.Sprintf("… %d more lines (Ctrl+O)", n))
}

// diffRow is a row of a change. Its mark is a plus, a minus or a space, as in a diff.
type diffRow struct {
	mark byte
	text string
}

// diffRows reads a unified diff without its headers.
func diffRows(path, diff string, width int) (rows []diffRow, added, removed int) {
	var hunk []string
	hunks := 0
	for line := range strings.SplitSeq(strings.TrimRight(tui.TerminalText(diff), "\n"), "\n") {
		if strings.HasPrefix(line, "@@ ") {
			rows, hunk = append(rows, hunkRows(path, hunk, width)...), nil
			if hunks++; hunks > 1 {
				rows = append(rows, diffRow{' ', gray.Render("…")})
			}
			continue
		}
		if hunks == 0 {
			continue
		}
		if line == "" {
			line = " "
		}
		switch line[0] {
		case '+':
			added++
		case '-':
			removed++
		}
		hunk = append(hunk, line)
	}
	return append(rows, hunkRows(path, hunk, width)...), added, removed
}

// hunkRows colors lines that belong together, the old and the new ones each as a whole.
// Lines that stay are gray. Long ones wrap, so an approval never hides part of a change.
func hunkRows(path string, lines []string, width int) (rows []diffRow) {
	texts := make([]string, len(lines))
	for _, side := range []byte("-+") {
		var at []int
		var source []string
		for i, line := range lines {
			if line[0] == side || line[0] == ' ' {
				at, source = append(at, i), append(source, strings.ReplaceAll(line[1:], "\t", "    "))
			}
		}
		for i, text := range colorLines(path, source) {
			if texts[at[i]] = text; lines[at[i]][0] == ' ' {
				texts[at[i]] = gray.Render(source[i])
			}
		}
	}
	for i, line := range lines {
		for _, part := range wrapHighlightedMarkdownCode(texts[i], max(1, width-2)) {
			rows = append(rows, diffRow{line[0], part})
		}
	}
	return rows
}

// drawDiff puts what changed on a band, as wide as the longest line of that.
func drawDiff(rows []diffRow) []string {
	wide := 0
	for _, row := range rows {
		if row.mark != ' ' {
			wide = max(wide, ansi.StringWidth(row.text))
		}
	}
	out := make([]string, len(rows))
	for i, row := range rows {
		style, bg := bad, removedBand
		if row.mark == '+' {
			style, bg = good, addedBand
		}
		switch {
		case row.mark == ' ':
			out[i] = "  " + row.text
		case hasGrays():
			out[i] = onColor(bg, style.Render(string(row.mark))+" "+padRenderedLine(row.text, wide))
		default:
			out[i] = style.Render(string(row.mark)) + " " + row.text
		}
	}
	return out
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
	var changes []diffRow
	var ends []string
	for i, edit := range plan.Edits {
		if i > 0 {
			changes = append(changes, diffRow{' ', gray.Render("…")})
		}
		var lines []string
		for _, line := range splitLines(edit.OldText) {
			lines = append(lines, "-"+strings.TrimSuffix(line, "\n"))
		}
		for _, line := range splitLines(edit.NewText) {
			lines = append(lines, "+"+strings.TrimSuffix(line, "\n"))
		}
		changes = append(changes, hunkRows(path, lines, width)...)
		ends = append(ends, newlineChange(edit.OldText, edit.NewText, width)...)
	}
	return append(drawDiff(changes), ends...)
}

func previewDiff(path, before, after string, width int) []string {
	diff, err := difflib.GetUnifiedDiffString(difflib.UnifiedDiff{
		A: splitLines(before), B: splitLines(after), Context: 2,
	})
	if err != nil {
		return nil
	}
	changes, _, _ := diffRows(path, diff, width)
	rows := drawDiff(changes)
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
	// Like the file tools, resolve the working directory before joining "..".
	if !filepath.IsLocal(path) {
		if root, err := filepath.EvalSymlinks(dir); err == nil {
			dir = root
		}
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
	if call.ToolName == "read" || call.ToolName == "edit" || call.ToolName == "write" {
		if path, ok := rawStringArg(call.Args, "path"); ok {
			return strings.ReplaceAll(tui.TerminalText(path), "\t", "    ")
		}
	}
	return toolTarget(call.ToolName, call.Args)
}

func approvalBody(req agent.ApprovalRequest, width int) []string {
	var lines []string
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
		head := approvalTarget(call)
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

// keys lists what the keys do here.
func keys(pairs ...string) string {
	var out []string
	for i := 0; i+1 < len(pairs); i += 2 {
		out = append(out, pairs[i]+" "+pairs[i+1])
	}
	return gray.Render(strings.Join(out, "   "))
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

// wait picks the word for a wait. That's Loading until the model is in memory, and then
// Thinking. Something else only shows once it has taken two seconds, so the word rarely
// changes, and its clock goes on through quick steps. After words, it takes a second without
// any, or three if they're coming but can't show yet.
func (m *chatModel) wait() {
	const thinking = "Thinking"
	live, now := &m.transcript.live, time.Now()
	word, atOnce, pause := cmp.Or(live.status, thinking), live.status == "", time.Second
	switch {
	case live.status != "":
	case live.verifying:
		word, atOnce = "Verifying", false
	case !m.state.Loaded && m.answered != m.state.Model:
		word = "Loading " + tui.TerminalText(m.state.Model)
	case live.reading >= 1024: // Less is over before it's worth reading about.
		word, atOnce = "Reading "+tokenEstimate(live.reading)+" tokens", false
	case m.transcript.unseen(""):
		word, pause = "Writing", 3*time.Second
	}
	if word != live.doing {
		live.doing, live.doingSince = word, now
	}
	switch {
	case word == live.word:
	case live.word == "" && now.Sub(live.since) < pause:
	case atOnce || now.Sub(live.doingSince) >= 2*time.Second:
		live.word = word
		if live.doingSince.After(live.since) {
			live.since = live.doingSince
		}
	}
}

// waiting is the line that says what Ollama does while no words come, for how long, and how
// much the model has written. The words take its place, so the prompt doesn't move for it.
// So does thinking, if it shows.
func (m *chatModel) waiting() string {
	live := &m.transcript.live
	switch {
	case m.turn.ctx.Err() != nil:
		return "Stopping…"
	case m.asking != nil:
		return "Waiting to ask you something…"
	}
	if m.wait(); live.word == "" {
		return ""
	}
	text := live.word + "…"
	if took := time.Since(live.since); took >= stepTimeAfter && !live.since.IsZero() {
		text += " " + tookText(took)
	}
	if n := m.transcript.tally.shown; n > 0 {
		text += "   " + countOf(n, "token")
	}
	return text
}

// footer is the one line under the prompt: how much Ollama may do on its own, the model, and
// how full its context is. A notice covers those two.
func (m *chatModel) footer(width int) string {
	var parts []string
	switch mode := m.mode(); mode {
	case "":
	case agent.ApprovalModeFull.String(): // Nothing asks first.
		parts = append(parts, bad.Render(mode))
	default:
		parts = append(parts, gray.Render(mode))
	}
	switch {
	case m.notice != "":
		parts = append(parts, gray.Render(tui.TerminalText(m.notice)))
	default:
		parts = append(parts, gray.Render(m.modelName()))
		if s := m.state; s.Context > 0 && m.transcript.tokens > 0 {
			full := min(100, 100*m.transcript.tokens/s.Context)
			style := gray
			if full >= 90 {
				style = bad
			}
			parts = append(parts, style.Render(fmt.Sprintf("%d%%", full)))
		}
	}
	line, room := "", width
	for i, part := range parts {
		if i > 0 {
			part = "   " + part
		}
		if lipgloss.Width(part) > room {
			if i == 1 && room > 8 || i == 0 && len(parts) == 1 {
				line += ansi.Truncate(part, room, "…")
			}
			break
		}
		line, room = line+part, room-lipgloss.Width(part)
	}
	return strings.TrimRight(line, " ") // Terminals disagree on whether spaces at the end wrap.
}

func (m *chatModel) mode() string {
	s := m.state
	if s.Permissions == nil {
		return ""
	}
	mode := s.Permissions.EffectiveMode(s.Reviewer != "").String()
	if s.ReviewerPending && s.Permissions.Mode() == agent.ApprovalModeAuto {
		mode = "auto"
	}
	return mode
}

// modelName is the model, if it runs in the cloud, and how much it thinks.
func (m *chatModel) modelName() string {
	name := tui.TerminalText(m.state.Model)
	for _, suffix := range []string{":cloud", "-cloud", " (cloud)"} {
		if local, ok := strings.CutSuffix(name, suffix); ok {
			name = local + " cloud"
			break
		}
	}
	effort := cmp.Or(m.pendingEffort, m.state.ThinkingEffort)
	if effort == "" || effort == "auto" {
		effort = m.state.DefaultEffort
	}
	switch effort {
	case "":
		return name
	case "true", "on":
		return name + " thinking on"
	case "false", "off":
		return name + " thinking off"
	}
	return name + " " + effort
}
