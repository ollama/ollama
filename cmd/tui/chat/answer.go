package chat

import (
	"math"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/cmd/tui"
)

// liveAnswer is an answer while it's written. What's final is printed, so an update
// costs the same however long the answer is.
type liveAnswer struct {
	all   strings.Builder
	begun bool     // there was more than empty lines
	held  string   // half of a letter or a line ending, until the rest comes
	ended bool     // no more will come
	raw   bool     // it's shown as it is
	text  string   // from the first block that isn't finished on
	lines []mdLine // of that
	more  string   // what came after that since
	flow  flow     // what's above it
	gap   gap      // above the live rows

	part    *answerPart // what's printed of that block
	printed int         // where in text that ends
	goesOn  bool        // it's the rest of a paragraph

	code  *codeText // top level code. Its lines are printed one by one.
	inner liveCode  // code inside a list
	table *markdownTable
	laid  laidOut
}

// laidOut is the last layout. It's used more than once in a frame.
type laidOut struct {
	text, width, limit, from int // what it was made for
	blocks                   []mdBlock
}

// hold is the empty rows that keep the prompt from moving up, until the person sends
// something else. An answer gets shorter when the marks around a word turn out to be bold,
// and when words come back after a wait that had a row of its own.
func (m *transcript) hold(rows, most int) []string {
	free := max(0, most-rows)
	rows += m.height + len(m.aboveLive())
	if !m.live.held {
		m.live.reached, m.live.held = rows, true
	}
	m.live.reached = max(m.live.reached, rows)
	return make([]string, min(m.live.reached-rows, free))
}

func (a *liveAnswer) add(text string) {
	a.all.WriteString(text)
	text = a.held + text
	whole := len(text)
	for n := 1; n < utf8.UTFMax && n <= len(text); n++ {
		if end := text[len(text)-n:]; utf8.RuneStart(end[0]) {
			if end == "\r" || !utf8.FullRuneInString(end) {
				whole -= n
			}
			break
		}
	}
	text, a.held = tui.TerminalText(text[:whole]), text[whole:]
	if !a.begun {
		text = strings.TrimLeft(text, "\n")
		a.begun = text != ""
	}
	a.more += text
}

// take goes on with some of what came since. It's not all of it, because every block that's
// printed takes a layout of all there is. The colors of code take longest, and that's
// printed in one go.
func (a *liveAnswer) take() bool {
	n := max(512, len(a.text))
	if a.code != nil {
		n = max(n, strings.Index(a.more+"\n```", "\n```")+1)
	}
	for n < len(a.more) && !utf8.RuneStart(a.more[n]) {
		n++
	}
	if n = min(n, len(a.more)); n == 0 && a.lines != nil {
		return false
	}
	a.text, a.more = a.text+a.more[:n], a.more[n:]
	a.read()
	return true
}

// read splits the text into lines. Only the last one changes. Each line would keep all of
// the text it was cut from, so that's a copy.
func (a *liveAnswer) read() {
	at := 0
	if n := len(a.lines); n > 0 {
		at, a.lines = a.lines[n-1].at, a.lines[:n-1]
	}
	for _, line := range mdLines(strings.Clone(a.text[at:])) {
		line.at += at
		a.lines = append(a.lines, line)
	}
	a.lines[len(a.lines)-1].half = !a.ended
}

// next goes on with the text at a place in it. Clone it, or it would keep all of the
// text it was cut from.
func (a *liveAnswer) next(at int, f flow) {
	a.text, a.flow, a.lines = strings.Clone(a.text[at:]), f, nil
	a.read()
	a.part, a.printed, a.goesOn, a.table, a.laid = nil, 0, false, nil, laidOut{}
}

// commit prints what's final.
func (m *transcript) commit(wordWrap bool) {
	a := &m.live.answer
	if a.raw = !wordWrap; a.raw && a.printed > 0 {
		a.next(a.printed, a.flow)
	}
	a.take()
	for m.commitSome() || a.take() {
	}
}

// commitSome prints what's final at the start of the text. It reports whether that was
// all of a block, and there's more.
func (m *transcript) commitSome() bool {
	switch a := &m.live.answer; {
	case a.raw:
		m.commitLines()
		return false
	case a.code != nil:
		return m.commitCode()
	}
	return m.commitBlock()
}

func (m *transcript) commitBlock() bool {
	a := &m.live.answer
	for len(a.lines) > 1 && a.lines[0].blank() {
		a.flow.blank++
		a.next(a.lines[1].at, a.flow)
	}
	if line := a.lines[0]; isFence(line.text) && !line.half {
		above := a.flow.above(mdCode, a.lines)
		a.gap = a.flow.gap(above)
		a.code = newCodeText(line.text)
		a.next(min(line.end()+1, len(a.text)), flow{any: a.flow.any, ends: above, block: true})
		return true
	}
	width := m.size.text()
	blocks := a.lay(width, m.size.height)
	if len(blocks) == 0 {
		return false
	}
	b := blocks[0]
	if b.open || len(blocks) == 1 && !a.ended {
		final := b.rows
		if open := slices.IndexFunc(final, func(row rowAt) bool { return row.open }); open >= 0 {
			final = final[:open]
		}
		m.commitRows(b, final)
		return false
	}
	m.finishBlock(b)
	return true
}

// finishBlock prints the rest of the first block and goes on with the next one.
func (m *transcript) finishBlock(b mdBlock) {
	a := &m.live.answer
	end := len(a.text)
	if b.lines < len(a.lines) {
		end = a.lines[b.lines].at
	}
	if len(b.rows) > 0 {
		m.addPart(b, a.text[:end], end)
	}
	a.next(end, b.next)
}

// keep is for when the terminal has pushed the first live rows into the scrollback,
// because they don't fit the window anymore. What they show of the answer counts as
// printed the way it is, and nothing above them can be drawn again. It returns how
// many rows to leave and any continuation of the same line still to print.
func (m *transcript) keep(shown []string, rows int) (int, []string) {
	if m.last != nil {
		return m.last.text.keep(shown, rows)
	}
	live := &m.live
	// Ignore gaps above the text and the prompt and status below it.
	pushed := clamp(rows-live.top, 0, live.tall)
	thoughts := len(live.thoughtEnd)
	ends, n := live.ends, max(0, pushed-thoughts)
	for n > 0 && n < len(ends) && ends[n] == ends[n-1] {
		n++
	}
	var kept block
	var rest []string
	if end := slices.Max(append(ends[:n:n], 0)); end > live.answer.printed {
		m.printTo(end)
		// The rest of the same line belongs here too, even if only
		// its start fit in the preview.
		if through := thoughts + n; through > live.tall {
			rest = live.lines[live.tall:through]
		}
		rows = max(rows, live.top+min(thoughts+n, live.tall))
	} else if n := min(pushed, thoughts); n > 0 {
		above := m.aboveThought()
		kept = thoughtBlock(m.takeThought(live.thoughtEnd[n-1]))
		kept.gap = above
	}
	live.answer.part, live.thought, live.apart = nil, nil, true
	live.tall, live.thoughtEnd, live.ends = 0, nil, nil
	kept.away = slices.Concat(shown[:min(rows, len(shown))], rest)
	m.blocks = slices.Insert(m.blocks, m.done, kept)
	m.done++
	for i := range m.blocks[:m.done] {
		m.blocks[i].stays = true
	}
	return rows, rest
}

// printTo counts the answer as printed up to a place in its text.
func (m *transcript) printTo(end int) {
	a, before := &m.live.answer, len(m.blocks)
	m.think()
	if a.raw {
		m.addToAnswer(fixed(strings.Split(a.text[:end], "\n")))
		a.next(end, a.flow)
	} else {
		width := m.size.text()
		blocks := a.lay(width, m.size.height)
		for len(blocks) > 1 && a.lines[blocks[0].lines].at < end {
			end -= a.lines[blocks[0].lines].at
			m.finishBlock(blocks[0])
			blocks = a.lay(width, m.size.height)
		}
		m.addPart(blocks[0], a.text, end)
	}
	for _, b := range m.blocks[max(0, m.done-1):] {
		if b.part != nil {
			b.part.printed = b.part.end
		}
	}
	added := m.blocks[before:] // They come before what isn't on the screen yet.
	m.blocks = slices.Concat(m.blocks[:m.done], added, m.blocks[m.done:before])
	m.done += len(added)
}

// lay lays out all there is, with what's printed left out.
func (a *liveAnswer) lay(width, limit int) []mdBlock {
	if l := a.laid; l.blocks != nil && l.text == len(a.text) && l.width == width && l.limit == limit && l.from == a.printed {
		return l.blocks
	}
	r := answerRenderer(width)
	r.live, r.growing = &a.inner, !a.ended
	if lines := a.lines; a.goesOn && len(lines) == 1 {
		r.settled = lines[0].end()
	} else {
		r.settled = settled(lines)
	}
	a.laid = laidOut{text: len(a.text), width: width, limit: limit, from: a.printed, blocks: a.layOut(r, a.lines, limit)}
	return a.laid.blocks
}

func (a *liveAnswer) layOut(r markdownRenderer, lines []mdLine, limit int) (blocks []mdBlock) {
	r.from = a.printed
	for f := a.flow; len(lines) > 0; {
		if lines[0].blank() {
			f.blank++
			lines = lines[1:]
			continue
		}
		var b mdBlock
		switch first := len(blocks) == 0; {
		case first && a.goesOn:
			b = mdBlock{rows: r.wrap(lines[0], r.width), open: lines[0].half, lines: 1, next: flow{any: true}}
		case first && f.kindOf(lines) == mdTable && !lines[1].half:
			b = a.layTable(r, lines, limit)
		default:
			b = r.block(lines, f)
		}
		if len(blocks) == 0 {
			b.rows = between(b.rows, a.printed, math.MaxInt)
		}
		blocks = append(blocks, b)
		f, lines = b.next, lines[b.lines:]
	}
	return blocks
}

// layTable keeps the table, so only new rows are laid out. Half of a row shows under
// it, so the columns don't move at every word.
func (a *liveAnswer) layTable(r markdownRenderer, lines []mdLine, limit int) mdBlock {
	if a.table == nil {
		a.table = &markdownTable{}
	}
	n := a.table.lines
	for ; n < len(lines) && !lines[n].half && strings.Contains(lines[n].text, "|"); n++ {
		a.table.add(r.cut(lines[n], true))
	}
	if a.table.grows {
		limit = math.MaxInt
	}
	b := mdBlock{kind: mdTable, rows: a.table.draw(r.width, r.from, limit), above: a.flow.above(mdTable, lines), lines: n, next: flow{any: true, block: true}}
	b.open = r.growing && (n == len(lines) || lines[n].half)
	for i := range b.rows {
		b.rows[i].open = b.open && !a.table.grows
	}
	return b
}

// commitCode prints whole lines of code, and reports whether the block ended.
func (m *transcript) commitCode() bool {
	a := &m.live.answer
	code, from, n, to := a.code, len(a.code.lines), 0, 0
	for ; n < len(a.lines) && !a.lines[n].half && a.code != nil; n++ {
		if line := a.lines[n]; endsCode(line.text, code.fence) {
			a.code = nil
		} else if !line.blank() {
			to = n + 1 // Empty lines wait for what follows them.
		}
	}
	for _, line := range a.lines[:to] {
		code.add(line.text)
	}
	f := a.flow
	if to > 0 {
		m.addCode(code, from)
		f = flow{any: true, block: true}
	}
	if a.code == nil {
		if f.ends += n - 1 - to; len(code.lines) == 0 && n == 1 {
			f.ends++ // A block with nothing in it has an empty row.
		}
		to = n
	}
	if to == len(a.lines) {
		a.next(len(a.text), f)
		return false
	}
	if to > 0 {
		a.next(a.lines[to].at, f)
	}
	return a.code == nil
}

func (m *transcript) addCode(code *codeText, from int) {
	a, to := &m.live.answer, len(code.lines)
	for from < to && !a.flow.any && strings.TrimSpace(code.lines[from]) == "" {
		from++ // An answer doesn't start with empty rows.
	}
	if code.color() {
		m.faded = true
	}
	m.addToAnswer(block{lay: func(_, after int) []rowAt {
		return prefixRows(code.rows(max(from, after), to), strings.Repeat(" ", codeIndent))
	}, gap: a.gap})
	a.gap = noRow
}

// commitLines prints whole lines of an answer that isn't formatted.
func (m *transcript) commitLines() {
	a := &m.live.answer
	n := len(a.lines)
	for n > 0 && (a.lines[n-1].half || a.lines[n-1].blank()) {
		n--
	}
	if n == 0 {
		return
	}
	var rows []string
	for _, line := range a.lines[:n] {
		rows = append(rows, line.text)
		switch {
		case a.code == nil && isFence(line.text): // It can be formatted again before the code ends.
			a.code = newCodeText(line.text)
		case a.code != nil && endsCode(line.text, a.code.fence):
			a.code = nil
		}
	}
	a.flow = flow{any: true, block: a.flow.block}
	b := fixed(rows)
	b.gap = a.gap
	m.addToAnswer(b)
	a.gap = noRow
	if n < len(a.lines) {
		a.next(a.lines[n].at, a.flow)
	}
}

// addToAnswer keeps a gap after anything that isn't part of the answer.
func (m *transcript) addToAnswer(b block) {
	if m.live.apart {
		b.gap = oneRow
	}
	m.blocks = append(m.blocks, b)
	m.live.thought, m.live.apart = nil, false
}

// end prints the rest of the answer.
func (m *transcript) end(wordWrap bool) {
	a := &m.live.answer
	a.more += tui.TerminalText(a.held)
	m.commit(wordWrap)
	a.ended, a.laid = true, laidOut{}
	a.read()
	m.commit(wordWrap)
}

// rows are the live rows below what's already printed.
func (a *liveAnswer) rows(width, limit int) (rows []rowAt) {
	add := func(row string, end int) {
		for _, part := range strings.Split(ansi.Hardwrap(row, width, true), "\n") {
			rows = append(rows, rowAt{text: part, end: min(end, len(a.text))})
		}
	}
	switch {
	case a.raw:
		add(untab(a.text), len(a.text))
		return rows
	case a.code != nil:
		return nil // commitCode prints each line when it's complete.
	}
	for i, b := range a.look(width, limit) {
		if i > 0 {
			rows = append(rows, slices.Repeat([]rowAt{emptyRow}, b.above)...)
		} else if a.gap = a.flow.gap(b.above); a.part != nil {
			if a.gap = noRow; a.printed == a.part.start { // Nothing of it is printed anymore.
				a.gap = a.part.gap
			}
		} else if a.printed > 0 {
			a.gap, b.rows = noRow, trimEmpty(b.rows)
		}
		for _, row := range firstRows(b.rows, limit) {
			add(row.text, row.end)
		}
	}
	if len(rows) == 0 {
		if a.flow.any || a.part != nil {
			a.gap = noRow // Where the next words start.
		}
	}
	return rows
}

// untab fills in the columns that tabs skip once a line is printed.
func untab(text string) string {
	lines := strings.Split(text, "\n")
	for i, line := range lines {
		var b strings.Builder
		column := 0
		for j, part := range strings.Split(line, "\t") {
			if j > 0 {
				b.WriteString(strings.Repeat(" ", 8-column%8))
				column += 8 - column%8
			}
			b.WriteString(part)
			column += ansi.StringWidth(part)
		}
		lines[i] = b.String()
	}
	return strings.Join(lines, "\n")
}

// look lays out the answer with its last line tidied up.
func (a *liveAnswer) look(width, limit int) []mdBlock {
	blocks, r := a.lay(width, limit), answerRenderer(width)
	n := 0 // lines of a table. Marks only matter under it.
	if a.table != nil {
		n = a.table.lines
	}
	if n == len(a.lines) {
		return blocks
	}
	at := a.lines[n].at
	text := closeMarks(a.text[at:])
	if text == a.text[at:] && !slices.ContainsFunc(blocks, func(b mdBlock) bool {
		return slices.ContainsFunc(b.rows, func(row rowAt) bool { return ansi.StringWidth(row.text) > r.width })
	}) {
		return blocks
	}
	r.live, r.scrollback = &a.inner, false
	lines := slices.Clone(a.lines[:n])
	for _, line := range mdLines(text) {
		line.at += at
		line.half = line.at == a.lines[len(a.lines)-1].at && !a.ended
		lines = append(lines, line)
	}
	return a.layOut(r, lines, limit)
}

// isFence reports whether a line starts a block of code.
func isFence(line string) bool { return strings.HasPrefix(strings.TrimSpace(line), "```") }

// endsCode reports whether a line ends the block of code that another line started. Code
// can have a block of its own in it, so it takes as many marks, and nothing after them.
func endsCode(line, fence string) bool {
	line, fence = strings.TrimSpace(line), strings.TrimSpace(fence)
	marks := len(fence) - len(strings.TrimLeft(fence, "`"))
	return len(line) >= marks && strings.Trim(line, "`") == ""
}

// addThinking goes on with a thought, or starts one.
func (m *transcript) addThinking(text string) {
	if m.live.thinking.Len() == 0 && !m.afterThought() {
		text = strings.TrimLeft(text, " \t\r\n")
	}
	m.live.thinking.WriteString(text)
}

// commitThoughts prints the lines that are complete. Empty ones wait for what follows them, and
// hidden ones for the end of an answer they came in the middle of.
func (m *transcript) commitThoughts() {
	text := m.live.thinking.String()
	done := strings.TrimRight(text[:strings.LastIndexByte(text, '\n')+1], " \t\r\n")
	if done != "" && (m.thinking || !m.live.answer.begun) {
		m.addThought(done)
		_, rest, _ := strings.Cut(text[len(done):], "\n")
		m.live.thinking.Reset()
		m.live.thinking.WriteString(rest)
	}
	if !m.thinking || m.live.thinking.Len() < m.size.text() || !utf8.ValidString(m.live.thinking.String()) {
		return
	}
	// As with an answer, leave the last complete row with the one still
	// being written. A thought can run for pages without a newline.
	if rows := m.liveThought(m.size.text()); len(rows) > 2 {
		if m.live.thought == nil { // All of the line goes there, so it wraps as one in another window size.
			p := &answerPart{thought: true, gap: m.aboveThought()}
			m.add(block{thought: true, lay: p.lay, part: p, gap: p.gap})
			m.live.thought = p
		}
		m.live.thought.goOn(m.takeThought(rows[len(rows)-3].end))
	}
}

// takeThought takes exactly the source covered by the wrapped rows, and the space after it.
// More text may have arrived since those rows were drawn.
func (m *transcript) takeThought(end int) string {
	_, line := blankLines(m.live.thinking.String())
	line = tui.TerminalText(line)
	next := nextRow(line, min(end, len(line)))
	m.live.thinking.Reset()
	m.live.thinking.WriteString(line[next:])
	return line[:next]
}

// liveThought is the line of thinking that's still being written.
func (m *transcript) liveThought(width int) []rowAt {
	_, line := blankLines(strings.TrimRight(m.live.thinking.String(), " \t\r\n"))
	if line == "" {
		return nil
	}
	return wrapThought(line, width)
}

// think prints the rest of the thinking once it's done.
func (m *transcript) think() {
	if text := m.live.thinking.String(); strings.TrimSpace(text) != "" {
		m.addThought(text)
	}
	m.live.thinking.Reset()
	m.live.thought = nil
}

func (m *transcript) addThought(text string) {
	if p := m.live.thought; p != nil { // The first line is the rest of that one.
		line, rest, _ := strings.Cut(text, "\n")
		p.goOn(tui.TerminalText(line))
		m.live.thought = nil
		m.live.thinking.Reset()
		m.live.thinking.WriteString(rest)
		if text = rest; strings.TrimSpace(text) == "" {
			return
		}
	}
	_, lines := blankLines(text)
	b := thoughtBlock(lines)
	if b.gap = m.aboveThought(); m.thinking {
		m.add(b)
	} else {
		m.blocks = append(m.blocks, b)
	}
}

func (m *transcript) afterThought() bool {
	n := len(m.blocks)
	return n > 0 && m.blocks[n-1].thought
}

// aboveThought is the space above the thinking that isn't printed yet.
func (m *transcript) aboveThought() gap {
	if p := m.live.thought; p != nil && p.end == 0 { // Nothing of it is printed anymore.
		return p.gap
	}
	if !m.afterThought() {
		return oneRow
	}
	blank, _ := blankLines(m.live.thinking.String())
	return gap(blank - 1)
}

// blankLines counts the empty lines at the start, and returns the others.
func blankLines(text string) (n int, rest string) {
	for {
		line, after, whole := strings.Cut(text, "\n")
		if !whole || strings.TrimSpace(line) != "" {
			return n, text
		}
		n, text = n+1, after
	}
}

func trimBlank(rows []string) []string {
	for len(rows) > 0 && strings.TrimSpace(rows[len(rows)-1]) == "" {
		rows = rows[:len(rows)-1]
	}
	return rows
}
