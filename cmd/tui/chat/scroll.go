package chat

import (
	"slices"
	"strings"
	"unicode"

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

	edge    bool    // starts at the left edge, not in the text column
	joins   bool    // sits right under the block before it, or the shell
	section bool    // starts a new part of an answer, two rows down
	past    bool    // above what the shell has written since
	gone    bool    // leaves the conversation when an earlier message is sent again
	shown   showing // the settings that produced printed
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
		if text := strings.Trim(b.make(width), "\n"); text != "" {
			return strings.Split(text, "\n")
		}
		return nil
	case b.step != nil:
		return stepRows(*b.step, width, show.output)
	case b.steps != nil:
		return groupRows(b.steps, width, show, false)
	}
	return b.text
}

// above is the space between the block and the one before it.
func (b *block) above() []string {
	if b.section {
		return []string{"", ""}
	}
	return []string{""}
}

// has reports whether the block contains output (ctrl+o) or thinking (ctrl+t).
func (b *block) has(output bool) bool {
	return output && b.step != nil || slices.ContainsFunc(b.steps, func(e chatEntry) bool {
		return (e.role != "thinking") == output
	})
}

func (b *block) changed(show showing) bool {
	return b.shown.output != show.output && b.has(true) ||
		b.shown.thinking != show.thinking && b.has(false)
}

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
	b.printed, b.shown = nil, m.show
	if len(rows) == 0 {
		return nil
	}
	gap := i > 0 || !b.joins
	for j := i - 1; j >= 0; j-- {
		if before := &m.blocks[j]; !before.past && len(before.printed) > 0 {
			gap = !b.joins
			break
		}
	}
	if gap {
		rows = append(b.above(), rows...)
	}
	b.printed = rows
	return b.paint(rows)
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
	clear := ""
	if m.wipe {
		clear, m.wipe = ansi.EraseEntireScreen+ansi.CursorHomePosition, false
	}
	if m.erase > 0 {
		clear = ansi.CursorUp(m.erase) + deleteView
		m.below += m.erase
		m.erase = 0
	}
	m.printed(rows)
	return tea.Println(clear + strings.Join(rows, "\n"))
}

// room is how many printed rows are still on screen above the live view.
func (m *transcript) room() int { return max(0, m.size.height-m.below) }

func (m *transcript) drawn(view string) {
	m.view, m.viewRows = view, strings.Count(view, "\n")+1
	m.below = max(m.below, m.viewRows)
}

func (m *transcript) printed(rows []string) {
	for _, row := range rows {
		m.below -= rowHeight(row, m.size.width+1)
	}
	m.below = max(m.below, 0)
}

// narrowed counts the rows the terminal added when it wrapped the live view.
func (m *transcript) narrowed(from int) {
	for line := range strings.SplitSeq(m.view, "\n") {
		if strings.HasSuffix(line, bandEnd) {
			line = strings.Repeat(" ", from+1)
		}
		m.below += rowHeight(line, m.size.width+1) - 1
	}
}

// redraw replaces the blocks still on screen. Rows that already scrolled away
// belong to the terminal and stay as they were.
func (m *transcript) redraw() tea.Cmd {
	m.stale = false
	room := m.room()
	up, from, changed := 0, m.done, false
	var visible int // rows we can replace in a partially visible block
	var gone int    // letters of the first block to draw that are in the scrollback
	for from > 0 && !m.blocks[from-1].past {
		b := &m.blocks[from-1]
		height := b.height(m.size.width + 1)
		if up+height > room {
			if up == room || !m.resized && !b.changed(m.show) {
				break
			}
			if m.resized {
				gone = lettersAbove(b.printed, up+height-room, m.size.width+1)
			} else {
				visible = room - up
			}
			up, from, changed = room, from-1, true
			break
		}
		up += height
		from--
		changed = changed || m.resized || b.changed(m.show)
	}
	m.resized = false
	if !changed {
		return m.print()
	}
	var rows []string
	m.done = from
	for ; m.done < len(m.blocks); m.done++ {
		if b := &m.blocks[m.done]; !b.past {
			lines := m.layOut(m.done)
			if visible > 0 {
				// Only replace the suffix above the prompt. The prefix is
				// already in the terminal's scrollback.
				for i := len(lines) - 1; i >= 0; i-- {
					visible -= rowHeight(lines[i], m.size.width+1)
					if visible < 0 {
						lines = lines[i+1:]
						break
					}
				}
				visible = 0
			} else if gone > 0 {
				lines = after(lines, gone, b.edge)
				gone = 0
			}
			rows = append(rows, lines...)
		}
	}
	clear := deleteView
	if up > 0 {
		clear = ansi.CursorUp(up) + clear
		m.below += up
	}
	m.printed(rows)
	return tea.Println(clear + strings.Join(rows, "\n"))
}

func isLetter(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }

// lettersAbove counts the letters in the first rows of what was printed. Text
// keeps its letters when it wraps at another width.
func lettersAbove(printed []string, rows, width int) (letters int) {
	for _, line := range printed {
		if rows <= 0 {
			break
		}
		// The terminal cuts a line that is too long now, wherever it ends.
		text := ansi.Truncate(ansi.Strip(line), rows*width, "")
		rows -= rowHeight(line, width)
		for _, r := range text {
			if isLetter(r) {
				letters++
			}
		}
	}
	return letters
}

// after is the rows without their first letters.
func after(rows []string, letters int, whole bool) []string {
	for i, row := range rows {
		text := ansi.Strip(row)
		for at, r := range text {
			if letters == 0 && r != ' ' {
				at = strings.LastIndexByte(text[:at], ' ') + 1 // The terminal can cut a word in two.
				if at > gutter && !whole && i > 0 {
					rows[i] = strings.Repeat(" ", gutter) + ansi.TruncateLeft(row, ansi.StringWidth(text[:at]), "")
				}
				return rows[i:]
			}
			if isLetter(r) {
				letters--
			}
		}
		if letters == 0 && i == 0 {
			return rows
		}
	}
	return rows[len(rows):]
}

// all renders the whole conversation for the reader.
func (m *transcript) all(width int) []string {
	var rows []string
	for i := range m.blocks {
		b := &m.blocks[i]
		var lines []string
		for _, line := range b.paint(b.render(width, m.show)) {
			lines = append(lines, wrapHighlightedMarkdownCode(line, width)...)
		}
		if len(lines) == 0 {
			continue
		}
		if len(rows) > 0 && !b.joins {
			rows = append(rows, b.above()...)
		}
		rows = append(rows, lines...)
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
		m.confirm(map[bool]string{true: "Output shown", false: "Output hidden"}[t.show.output])
	} else {
		if m.state.SuppressThinking {
			m.confirm("Thinking hidden by --hidethinking")
			return nil
		}
		t.show.thinking = !t.show.thinking
		m.state.HideThinking = !t.show.thinking
		m.confirm(map[bool]string{true: "Thinking shown", false: "Thinking hidden"}[t.show.thinking])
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
		if m.blocks[i].has(output) {
			return i
		}
	}
	return -1
}

func (m *transcript) onScreen(i int) bool {
	if m.blocks[i].past {
		return false
	}
	rows := m.below
	for j := i + 1; j < m.done; j++ {
		rows += m.blocks[j].height(m.size.width + 1)
	}
	return rows+max(1, m.blocks[i].height(m.size.width+1)) <= m.size.height
}

// readFrom opens the reader at a block that has scrolled off the screen.
func (m *chatModel) readFrom(i int) tea.Cmd {
	t := &m.transcript
	above := (&transcript{blocks: slices.Clone(t.blocks[:i]), show: t.show}).all(m.layout.width)
	h := &historyView{}
	t.history = h
	m.layoutHistory()
	h.scroll = clamp(len(h.lines)-len(above)-h.rows, 0, h.limit())
	return enterReader()
}

// loadedBlock draws an entry of a loaded conversation as it looked live.
func loadedBlock(entry chatEntry, wordWrap bool) block {
	switch {
	case entry.folds():
		return block{steps: []chatEntry{entry}}
	case entry.role == "tool", entry.role == "compaction_summary":
		return block{step: &entry}
	case entry.role == "user":
		return block{make: func(width int) string { return prompted(entry.content, width) }, edge: true}
	case entry.role == "assistant":
		return answerBlock(entry.content, wordWrap)
	}
	return plain(entry.content)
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
		return []string{stepLine(entry, width, open)}
	}
	v, target := toolVerb(entry.detail), toolTarget(entry.detail, entry.args)
	shell := isShellToolName(entry.detail)
	command, _ := rawStringArg(entry.args, "command")
	if shell {
		words, short := shellStep(entry.args, entry.dir)
		target = short
		if words != "" {
			target = words
		} else if open && command != short {
			// A one-line approximation may be a different command.
			target, entry.label = "command", v.past+" command"
		}
	}
	var head string
	switch entry.status {
	case agent.ToolStatusDenied:
		head = stepText("Didn’t "+strings.ToLower(v.do), target, open)
	case agent.ToolStatusSkipped, agent.ToolStatusDisabled:
		head = stepText("Skipped", target, open)
	default:
		if entry.folds() {
			head = stepLine(entry, width, open)
		} else if head = stepText(v.past, target, open); entry.status == agent.ToolStatusFailed {
			head = bad.Render("Couldn’t "+strings.ToLower(v.do)) + " " + target
		}
	}
	rows := []string{ansi.Truncate(head, width, "…")}
	if open {
		if shell {
			label := ansi.Strip(rows[0])
			if command != "" && !strings.Contains(label, command) {
				rows = append(rows, indentLines(toolArgumentRows(shellPromptPrefix(entry.detail)+command, width-2), "  ")...)
			}
			description, _ := rawStringArg(entry.args, "description")
			rows = append(rows, shellOptions(entry.args, width, !strings.Contains(label, description))...)
		}
		rows = append(rows, indentLines(entry.approval.lines(width-2), "  ")...)
	}
	if entry.status == agent.ToolStatusDenied || entry.status == agent.ToolStatusSkipped || entry.status == agent.ToolStatusDisabled {
		return rows
	}
	output := strings.Trim(strings.ReplaceAll(stripInternalToolTruncationMarkers(ansi.Strip(entry.content)), "\t", "    "), "\n")
	if _, diff, ok := strings.Cut(output, "\n"); ok && entry.detail == "edit" && looksLikeUnifiedDiff(output) {
		path, _ := rawStringArg(entry.args, "path")
		changes, added, removed := diffRows(path, diff, width)
		rows[0] = ansi.Truncate(head+changeCount(added, removed), width, "…")
		if !open {
			if all := len(changes); all > 0 {
				if changes = trimRows(changes, 12); len(changes) < all {
					changes[12] = "         " + changes[12]
				}
			}
		}
		return append(rows, changes...)
	}
	if open {
		if entry.detail == "write" && entry.status == agent.ToolStatusDone {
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
