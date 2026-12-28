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

// rowAt is a row of a block, and where in the block's source it ends. If that's
// printed, so is everything up to there.
type rowAt struct {
	text string
	end  int
	open bool // More text could still change it.
}

// ahead is the end of rows that go with the one under them: empty ones, and the
// lines in a table.
const ahead = -1

func rowTexts(rows []rowAt) []string {
	texts := make([]string, len(rows))
	for i, row := range rows {
		texts[i] = row.text
	}
	return texts
}

func rowEnds(rows []rowAt) []int {
	ends := make([]int, len(rows))
	for i, row := range rows {
		ends[i] = row.end
	}
	return ends
}

// fixedRows is for rows that are the same at every width.
func fixedRows(rows []string) []rowAt {
	out := make([]rowAt, len(rows))
	for i, row := range rows {
		out[i] = rowAt{text: row, end: i + 1}
	}
	return out
}

// A block is one printed piece of the conversation. It keeps what it was made
// from, so a toggle can redraw it in place.
type block struct {
	lay   func(width, from int) []rowAt // its rows after a place in its source
	steps []chatEntry                   // reads and searches in a row, with the thinking between them
	step  *chatEntry

	edge    bool        // starts at the left edge, not in the text column
	gap     gap         // above it
	past    bool        // above what the shell has written since
	stays   bool        // above live rows that were pushed off, so it can't be drawn again either
	gone    bool        // leaves the conversation when an earlier message is sent again
	cut     bool        // its top scrolled away before the window changed size
	from    int         // where in its source that ends
	away    []string    // what that was
	part    *answerPart // of an answer
	shown   showing     // the settings that produced printed
	printed []string
	ends    []int // where in its source those rows end
	columns int   // the window it was laid out for
}

func (b *block) render(width int, show showing) []rowAt {
	if b.edge {
		return b.rows(width, show)
	}
	rows := b.rows(width-gutter, show)
	return prefixRows(rows, strings.Repeat(" ", gutter))
}

func (b *block) rows(width int, show showing) []rowAt {
	var rows []rowAt
	switch {
	case b.lay != nil:
		return b.lay(width, b.from)
	case b.step != nil:
		for _, row := range stepRows(*b.step, width, show.output) {
			rows = append(rows, rowAt{text: row, end: 1})
		}
	case b.steps != nil:
		rows = groupRows(b.steps, width, show, false)
	}
	return between(rows, b.from, len(b.steps)+1)
}

// gap is the space between a block and what's above it: one row, or more or fewer.
type gap int

const (
	oneRow gap = 0
	noRow  gap = -1 // it goes on right under it
)

func (g gap) rows() []string { return make([]string, g+1) }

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
func (b *block) height(width int) int { return height(b.printed, width) }

// fits is how many rows of the screen the last lines of the block take. A line
// that is partly in the scrollback can't be replaced: the terminal would still
// join what's written there to the rest.
func (b *block) fits(room, width int) (lines, rows int) {
	for _, line := range slices.Backward(b.printed) {
		height := rowHeight(line, width)
		if rows+height > room {
			break
		}
		lines, rows = lines+1, rows+height
	}
	return lines, rows
}

func rowHeight(line string, width int) int {
	rows, _ := rowSize(line, width)
	return rows
}

// layOut renders one block with the blank row above it. One-line steps sit
// together like a list.
func (m *transcript) layOut(i int) []string {
	b := &m.blocks[i]
	cut := b.cut
	if b.changed(m.show) { // All of it shows again, under what has scrolled away of it.
		cut, b.from = cut && b.from == 0, 0
	}
	laid := b.render(m.size.width, m.show)
	b.printed, b.ends, b.shown = nil, nil, m.show
	if b.part != nil {
		b.part.printed = b.part.end
	}
	for cut && len(laid) > 0 && laid[0].end == ahead {
		laid = laid[1:] // It's still there, or it went away with what's above it.
	}
	if b.part != nil && b.part.start > 0 {
		laid = trimEmpty(laid)
	}
	if len(laid) == 0 {
		return nil
	}
	if !cut {
		above := b.gap
		if above == noRow && i > 0 && !slices.ContainsFunc(m.blocks[:i], func(b block) bool { return !b.past && len(b.printed) > 0 }) {
			above = oneRow // What it went on from isn't there anymore.
		}
		laid = slices.Concat(slices.Repeat([]rowAt{emptyRow}, len(above.rows())), laid)
	}
	rows := rowTexts(laid)
	b.ends = rowEnds(laid)
	rows = b.paint(trimRight(rows))
	if m.wrapsBands {
		rows = solid(rows, m.size.columns)
	}
	b.printed, b.columns = rows, m.size.columns
	return rows
}

// trimRight drops the spaces rows end with. Terminals disagree on whether to wrap
// those too.
func trimRight(rows []string) []string {
	for i, row := range rows {
		rows[i] = strings.TrimRight(row, " ")
	}
	return rows
}

func (m *transcript) add(b block) {
	m.live.answer.part = nil // The rest of it gets a block of its own.
	m.settle()
	m.blocks = append(m.blocks, b)
	m.live.apart = true
}

// settle turns the steps folded so far into a block of their own.
func (m *transcript) settle() {
	if steps := m.live.explored; len(steps) > 0 {
		m.live.explored = nil
		m.blocks = append(m.blocks, block{steps: steps})
	}
}

// take returns what the screen has to do before it draws the live view.
func (m *transcript) take() []step {
	steps := m.steps
	m.steps = nil
	return steps
}

// print puts finished blocks above the live view, for the next frame. On the
// full screen they wait.
func (m *transcript) print() {
	if m.elsewhere() {
		return
	}
	if m.broken != nil {
		if m.unsure {
			return
		}
		if m.mend(); m.redrawing != nil {
			return
		}
	}
	var rows []string
	if m.done > 0 {
		rows = m.grow(m.done - 1)
	}
	if (m.faded || m.stale) && !m.half {
		if len(rows) > 0 {
			m.replace(0, rows)
		}
		m.redraw()
		return
	}
	for ; m.done < len(m.blocks); m.done++ {
		if !m.blocks[m.done].past {
			rows = append(rows, m.layOut(m.done)...)
		}
	}
	if len(rows) == 0 && !m.wipe {
		return
	}
	if m.wipe {
		m.erase = 0
	}
	m.replace(m.erase, rows)
	m.erase, m.wipe = 0, false
}

// replace prints rows over the last ones above the live view.
func (m *transcript) replace(over int, rows []string) {
	m.steps = append(m.steps, step{rows: rows, over: over, clear: m.wipe})
	if m.wipe {
		m.lost(m.size.rows)
	}
	m.moved(-over)
	for _, row := range rows {
		m.moved(rowHeight(row, m.size.columns))
	}
}

// clearScreen makes the next print start on an empty screen.
func (m *transcript) clearScreen() {
	m.lost(m.size.rows)
	m.wipe = true
}

// placed is for when the terminal said where its cursor is. What had to wait for
// that can be drawn again now.
func (m *transcript) placed(row int, onText bool) {
	if m.onText = onText; onText {
		row++
	}
	m.below, m.unsure = m.size.rows-row, false
	m.stale = m.stale || m.resized && m.broken == nil
}

// room is how many rows above the live view can be drawn again. While the window
// changes size it's none: a terminal can be ahead of what it told.
func (m *transcript) room() int {
	if m.unsure {
		return 0
	}
	return max(0, m.size.rows-m.below)
}

// redraw replaces the blocks still on screen. Rows that already scrolled away
// belong to the terminal and stay as they were.
func (m *transcript) redraw() {
	room, resized, faded := m.room(), m.resized, m.faded
	m.stale, m.faded = false, false
	if room == 0 {
		m.print() // The rest can wait for the terminal to say what's on screen.
		return
	}
	was, undo := m.above(), m.asPrinted()
	if m.resized = false; resized {
		m.live.held = false // The prompt can move up now.
	}
	up, from, changed := 0, m.done, false
	visible := 0   // rows we can replace in a partially visible block
	var gone block // and the ones we can't
	for from > 0 && !m.blocks[from-1].past && !m.blocks[from-1].stays {
		b := &m.blocks[from-1]
		lines, rows := b.fits(room-up, m.size.columns)
		whole, different := lines == len(b.printed), faded || b.changed(m.show)
		if !whole {
			cut := 0
			if resized || faded {
				cut = b.cutTop(len(b.printed)-lines, m.size.columns)
			}
			switch {
			case cut > 0:
				rows = cut
			case different && b.columns == m.size.columns:
				visible = rows
				gone.printed, gone.ends = b.printed[:len(b.printed)-lines], b.ends[:len(b.printed)-lines]
			default:
				rows = 0
			}
			if rows == 0 {
				break
			}
		}
		up += rows
		from--
		changed = changed || resized || different
		if !whole || b.cut {
			break // What's over it is the rest of it.
		}
	}
	if !changed {
		m.print()
		return
	}
	if resized && from < len(m.blocks) {
		m.unprint()
	}
	var rows []string
	m.done = from
	for ; m.done < len(m.blocks); m.done++ {
		if b := &m.blocks[m.done]; !b.past {
			lines := m.layOut(m.done)
			if visible > 0 {
				// Only replace the suffix above the prompt. The prefix is
				// already in the terminal's scrollback.
				last, _ := b.fits(visible, m.size.columns)
				first := len(lines) - last
				lines, visible = lines[first:], 0
				b.printed, b.ends = slices.Concat(gone.printed, b.printed[first:]), slices.Concat(gone.ends, b.ends[first:])
			}
			rows = append(rows, lines...)
		}
	}
	if m.replace(up, rows); up > 0 {
		left, _ := without(was, up, m.size.columns)
		m.redrawing = &redraw{was: was, left: was, over: up, plan: append(left, rows...), undo: undo}
	}
}

// cutTop is for a block whose first lines scrolled away before the window changed
// size. It goes on after them, and tells how many rows on screen that replaces. The
// rest of something that's cut in two can't be laid out again, so it stays.
func (b *block) cutTop(lines, width int) (rows int) {
	from := b.from
	for _, end := range b.ends[:lines] {
		from = max(from, end)
	}
	for lines < len(b.ends) && b.ends[lines] <= from {
		lines++
	}
	if lines == len(b.ends) {
		return 0
	}
	b.away = slices.Concat(b.away, b.printed[:lines])
	b.cut, b.from = true, from
	return height(b.printed[lines:], width)
}

// all renders the whole conversation for the reader.
func (m *transcript) all(width int) []string {
	var rows []string
	for i := range m.blocks {
		b := m.blocks[i]
		b.from = 0
		var lines []string
		for _, line := range b.paint(rowTexts(b.render(width, m.show))) {
			lines = append(lines, wrapHighlightedMarkdownCode(line, width)...)
		}
		if len(lines) == 0 {
			continue
		}
		if len(rows) > 0 {
			rows = append(rows, b.gap.rows()...)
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
	return nil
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
	if m.blocks[i].past || m.blocks[i].stays || m.unsure {
		return false
	}
	rows := m.below
	for j := i + 1; j < m.done; j++ {
		rows += m.blocks[j].height(m.size.columns)
	}
	return rows+max(1, m.blocks[i].height(m.size.columns)) <= m.size.rows
}

// readFrom opens the reader at a block that has scrolled off the screen.
func (m *chatModel) readFrom(i int) tea.Cmd {
	t := &m.transcript
	above := (&transcript{blocks: slices.Clone(t.blocks[:i]), show: t.show}).all(m.layout.width)
	h := &historyView{}
	t.history = h
	m.layoutHistory()
	h.scroll = clamp(len(h.lines)-len(above)-h.rows, 0, h.limit())
	t.enterReader()
	return nil
}

// loadedBlock draws an entry of a loaded conversation as it looked live.
func loadedBlock(entry chatEntry, wordWrap bool) block {
	switch {
	case entry.folds():
		return block{steps: []chatEntry{entry}}
	case entry.role == "tool", entry.role == "compaction_summary":
		return block{step: &entry}
	case entry.role == "user":
		return userBlock(entry.content)
	case entry.role == "assistant":
		return answerBlock(entry.content, wordWrap)
	}
	return plain(entry.content)
}

func thoughtRows(text string, width int) []string {
	return wrapThought(strings.TrimSpace(text), width)
}

func wrapThought(text string, width int) []string {
	var rows []string
	for _, line := range wrapChatText(tui.TerminalText(text), max(12, width-1)) {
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
			rows = append(rows, indentLines(styledRows(ansi.Strip(renderAnswer(entry.content, width-2, false)), width-2, gray), "  ")...)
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
