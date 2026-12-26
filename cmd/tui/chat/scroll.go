package chat

import (
	"slices"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
)

// showing is what ctrl+o and ctrl+t turn on for the whole conversation.
type showing struct{ output, thinking bool }

// A block is one printed piece of the conversation. It keeps what it was made
// from, so a toggle can redraw it in place.
type block struct {
	text  []string // fixed rows
	make  func(width int) string
	steps []chatEntry // reads and searches in a row, with the thinking between them
	step  *chatEntry

	edge    bool // starts at the left edge, not in the text column
	joins   bool // sits right under the block before it
	past    bool // above what the shell has written since
	oneStep bool // printed as a one-line step
	gone    bool // leaves the conversation when an earlier message is sent again
	printed []string
}

func (b *block) render(width int, show showing) []string {
	if b.edge {
		return b.rows(width, show)
	}
	return hang(b.rows(width-gutter, show))
}

func (b *block) rows(width int, show showing) []string {
	switch {
	case b.make != nil:
		return strings.Split(strings.Trim(b.make(width), "\n"), "\n")
	case b.step != nil:
		return stepRows(*b.step, width, show.output)
	case b.steps != nil:
		return groupRows(b.steps, width, show, false)
	}
	return b.text
}

// toggles reports whether ctrl+o or ctrl+t can change the block.
func (b *block) toggles() bool { return b.step != nil || b.steps != nil }

// height counts terminal rows, including any the terminal wrapped itself.
func (b *block) height(width int) (rows int) {
	for _, line := range b.printed {
		rows += rowHeight(line, width)
	}
	return rows
}

func rowHeight(line string, width int) int {
	return max(1, (ansi.StringWidth(line)+width-1)/max(1, width))
}

// layOut renders one block with the blank row above it. One-line steps sit
// together like a list.
func (m *transcript) layOut(i int) []string {
	b := &m.blocks[i]
	rows := b.render(m.size.width, m.show)
	b.oneStep = b.step != nil && len(rows) == 1
	b.printed = nil
	if len(rows) == 0 {
		return nil
	}
	gap := true
	for j := i - 1; j >= 0; j-- {
		if before := &m.blocks[j]; !before.past && len(before.printed) > 0 {
			gap = !b.joins && !(b.oneStep && before.oneStep)
			break
		}
	}
	if gap {
		rows = append([]string{""}, rows...)
	}
	b.printed = rows
	return b.paint(rows)
}

// continuesList reports whether the live view is a one-line step that will be
// printed right under the last one.
func (m *transcript) continuesList() bool {
	if m.live.running == nil || m.live.running.detail != "write" || len(m.live.explored) > 0 || len(m.live.lines) > 0 {
		return false
	}
	for i := m.done - 1; i >= 0; i-- {
		if b := &m.blocks[i]; !b.past && len(b.printed) > 0 {
			return b.oneStep
		}
	}
	return false
}

// steady is the blank rows that keep the prompt from moving up when steps fold
// or output closes. What comes next fills them.
func (m *transcript) steady(rows, room int) []string {
	rows += m.sent
	if !m.continuesList() {
		rows++
	}
	short := m.reach - rows
	m.reach = max(m.reach, rows)
	return make([]string, clamp(short, 0, max(0, room)))
}

func (m *transcript) add(b block) tea.Cmd {
	m.settle()
	m.blocks = append(m.blocks, b)
	return m.print()
}

// settle turns the steps folded so far into a block of their own.
func (m *transcript) settle() {
	if steps := m.live.explored; len(steps) > 0 {
		m.live.explored = nil
		m.blocks = append(m.blocks, block{steps: steps})
	}
}

// print writes finished blocks above the live view. Bubble Tea discards
// Println on the alternate screen, so they wait there.
func (m *transcript) print() tea.Cmd {
	if m.reading() || m.history != nil {
		return nil
	}
	if m.stale {
		return m.redraw()
	}
	var rows []string
	for ; m.done < len(m.blocks); m.done++ {
		if !m.blocks[m.done].past {
			rows = append(rows, m.layOut(m.done)...)
		}
	}
	if len(rows) == 0 {
		return nil
	}
	m.sent += len(rows)
	clear := ""
	if m.erase > 0 {
		clear = ansi.CursorUp(m.erase) + deleteView
		m.erase = 0
	}
	return tea.Println(clear + strings.Join(rows, "\n"))
}

// redraw replaces the blocks still on screen. Rows that already scrolled away
// belong to the terminal and stay as they were.
func (m *transcript) redraw() tea.Cmd {
	m.stale = false
	room := max(0, m.size.height-m.viewRows)
	up, from, changed := 0, m.done, false
	for from > 0 && !m.blocks[from-1].past {
		b := &m.blocks[from-1]
		height := b.height(m.size.width + 1)
		if up+height > room {
			if b.toggles() || b.make != nil && m.resized {
				up, from, changed = room, from-1, true
			}
			break
		}
		up += height
		from--
		changed = changed || b.toggles() || m.resized
	}
	m.resized, m.sent, m.reach = false, 0, 0
	if !changed {
		return m.print()
	}
	var rows []string
	m.done = from
	for ; m.done < len(m.blocks); m.done++ {
		if !m.blocks[m.done].past {
			rows = append(rows, m.layOut(m.done)...)
		}
	}
	clear := deleteView
	if up > 0 {
		clear = ansi.CursorUp(up) + clear
	}
	return tea.Println(clear + strings.Join(rows, "\n"))
}

// all renders the whole conversation for the reader.
func (m *transcript) all(width int) []string {
	var rows []string
	tight := false
	for i := range m.blocks {
		b := &m.blocks[i]
		var lines []string
		for _, line := range b.paint(b.render(width, m.show)) {
			lines = append(lines, wrapHighlightedMarkdownCode(line, width)...)
		}
		if len(lines) == 0 {
			continue
		}
		one := b.step != nil && len(lines) == 1
		if len(rows) > 0 && !b.joins && !(one && tight) {
			rows = append(rows, "")
		}
		rows, tight = append(rows, lines...), one
	}
	return rows
}

// leftScreen is for when the shell has written below the conversation, so it
// can't be redrawn in place any more.
func (m *transcript) leftScreen() {
	for i := range m.blocks[:m.done] {
		m.blocks[i].past = true
	}
}

func (m *chatModel) toggle(output bool) tea.Cmd {
	t := &m.transcript
	if output {
		t.show.output = !t.show.output
		m.notice = map[bool]string{true: "Output shown", false: "Output hidden"}[t.show.output]
	} else {
		if m.state.SuppressThinking {
			m.notice = "Thinking hidden by --hidethinking"
			return nil
		}
		t.show.thinking = !t.show.thinking
		m.state.HideThinking = !t.show.thinking
		m.notice = map[bool]string{true: "Thinking shown", false: "Thinking hidden"}[t.show.thinking]
	}
	if t.history != nil {
		m.layoutHistory()
		return nil
	}
	t.stale = true
	on := t.show.thinking
	if output {
		on = t.show.output
	}
	if last := t.last(output); on && m.turn == nil && last >= 0 && !t.onScreen(last) {
		return m.readFrom(last)
	}
	return tea.Sequence(t.print(), t.reflow(m.state, m.layout))
}

// last is the newest block a toggle has something to show for.
func (m *transcript) last(output bool) int {
	for i := len(m.blocks) - 1; i >= 0; i-- {
		b := &m.blocks[i]
		if output && b.toggles() && slices.ContainsFunc(append(b.steps, deref(b.step)...), func(e chatEntry) bool { return e.role != "thinking" }) ||
			!output && slices.ContainsFunc(b.steps, func(e chatEntry) bool { return e.role == "thinking" }) {
			return i
		}
	}
	return -1
}

func deref(entry *chatEntry) []chatEntry {
	if entry == nil {
		return nil
	}
	return []chatEntry{*entry}
}

func (m *transcript) onScreen(i int) bool {
	rows := m.viewRows
	for j := i + 1; j < m.done; j++ {
		rows += m.blocks[j].height(m.size.width + 1)
	}
	return rows < m.size.height
}

// readFrom opens the reader at a block that has scrolled off the screen.
func (m *chatModel) readFrom(i int) tea.Cmd {
	t := &m.transcript
	above := (&transcript{blocks: slices.Clone(t.blocks[:i]), show: t.show}).all(m.layout.width)
	h := &historyView{}
	t.history = h
	t.entries = groupCompletedToolEntries(t.entries)
	m.layoutHistory()
	h.scroll = clamp(len(h.lines)-len(above)-h.rows, 0, h.limit())
	return enterReader()
}

// loadedBlocks draws an entry of a loaded conversation as it looked live.
func loadedBlocks(entry chatEntry) []block {
	switch entry.role {
	case "tool", "compaction_summary":
		if entry.role == "tool" && entry.folds() {
			return []block{{steps: []chatEntry{entry}}}
		}
		return []block{{step: &entry}}
	case "tool_group":
		var blocks []block
		for _, tool := range entry.tools {
			if last := len(blocks) - 1; tool.folds() && last >= 0 && blocks[last].steps != nil {
				blocks[last].steps = append(blocks[last].steps, tool)
			} else {
				blocks = append(blocks, loadedBlocks(tool)...)
			}
		}
		return blocks
	case "user":
		return []block{{make: func(width int) string { return prompted(entry.content, width) }, edge: true}}
	case "assistant":
		return []block{{make: func(width int) string { return renderAnswer(entry.content, width, true, nil) }}}
	}
	return []block{plain(entry.content)}
}

func thoughtRows(text string, width int) []string {
	var rows []string
	for _, line := range wrapChatText(strings.TrimSpace(tui.TerminalText(text)), max(12, width-1)) {
		rows = append(rows, hint.Render(line))
	}
	return rows
}

// stepRows draws one finished step. Folded, it is one line, plus the reason if
// it failed and the change if it was an edit.
func stepRows(entry chatEntry, width int, open bool) []string {
	if entry.role == "compaction_summary" {
		rows := []string{ansi.Truncate(gray.Render("Summarized the conversation"+entry.label), width, "…")}
		if open {
			rows = append(rows, indentLines(styledRows(ansi.Strip(renderAnswer(entry.content, width-2, false, nil)), width-2, gray), "  ")...)
		}
		return rows
	}
	if entry.status == agent.ToolStatusRunning {
		return []string{stepLine(entry, width, !open)}
	}
	v, target := toolVerb(entry.detail), toolTarget(entry.detail, entry.args)
	shell, words := isShellToolName(entry.detail), ""
	if shell {
		if words, target = shellStep(entry.args, entry.dir); words != "" {
			target = words
		}
	}
	var head string
	switch entry.status {
	case agent.ToolStatusDenied:
		head = gray.Render("Didn’t "+strings.ToLower(v.do)) + " " + target
	case agent.ToolStatusSkipped, agent.ToolStatusDisabled:
		head = gray.Render("Skipped") + " " + target
	default:
		if entry.folds() {
			head = stepLine(entry, width, !open)
		} else if head = gray.Render(v.past) + " " + target; entry.status == agent.ToolStatusFailed {
			head = bad.Render("Couldn’t "+strings.ToLower(v.do)) + " " + target
		}
	}
	output := strings.Trim(strings.ReplaceAll(stripInternalToolTruncationMarkers(ansi.Strip(entry.content)), "\t", "    "), "\n")
	if entry.status == agent.ToolStatusDenied || entry.status == agent.ToolStatusSkipped || entry.status == agent.ToolStatusDisabled {
		return []string{ansi.Truncate(head, width, "…")}
	}
	if _, diff, ok := strings.Cut(output, "\n"); ok && entry.detail == "edit" && looksLikeUnifiedDiff(output) {
		path, _ := rawStringArg(entry.args, "path")
		rows, added, removed := diffRows(path, diff, width)
		if !open {
			if all := len(rows); all > 0 {
				if rows = trimRows(rows, 12); len(rows) < all {
					rows[12] = "         " + rows[12]
				}
			}
		}
		return append([]string{ansi.Truncate(head+changeCount(added, removed), width, "…")}, rows...)
	}
	rows := []string{ansi.Truncate(head, width, "…")}
	if open {
		if command, _ := rawStringArg(entry.args, "command"); shell && (words != "" || ansi.StringWidth(head) >= width) {
			rows = append(rows, indentLines(toolArgumentRows("$ "+command, width-2), "  ")...)
		}
		rows = append(rows, indentLines(entry.approval.lines(width-2), "  ")...)
		if entry.detail == "write" {
			content, _ := entry.args["content"].(string)
			path, _ := rawStringArg(entry.args, "path")
			var lines []diffLine
			for i, line := range strings.Split(strings.TrimSuffix(content, "\n"), "\n") {
				lines = append(lines, diffLine{i + 1, "+", line})
			}
			return append(rows, codeRows(path, lines, width)...)
		}
		if output != "" {
			rows = append(rows, indentLines(styledRows(output, width-2, gray), "  ")...)
		}
		return rows
	}
	if entry.status == agent.ToolStatusFailed {
		rows = append(rows, failureRows(output, width)...)
	}
	return rows
}

func countOf(n int, noun string) string { return formatInteger(n) + " " + noun + pluralSuffix(n) }
