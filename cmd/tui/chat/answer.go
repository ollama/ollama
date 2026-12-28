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

// above is the space between what's printed and the live rows.
func (r *liveResponse) above() []string {
	if r.apart || r.thinking.all.Len() > 0 {
		return oneRow.rows()
	}
	return r.answer.gap.rows()
}

// hold is the empty rows that keep the prompt where it is when an answer gets
// shorter, as it does when the marks around a word turn out to be bold.
func (m *transcript) hold(rows, most int) []string {
	if m.live.answer.all.Len() == 0 {
		return nil
	}
	free := max(0, most-rows)
	rows += m.height + len(m.live.above())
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
		a.code = &codeText{language: markdownCodeFenceLanguage(strings.TrimSpace(line.text))}
		a.next(min(line.end()+1, len(a.text)), flow{any: a.flow.any, ends: above, block: true})
		return true
	}
	width := m.size.width - gutter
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
// many rows that is: the rows of a long word, or of a row in a table, go together.
func (m *transcript) keep(shown []string, rows int) int {
	live, ends := &m.live, m.live.ends
	if top := live.tall - len(ends); len(ends) > 0 && live.tall > 0 && rows > top {
		n := min(rows-top, len(ends))
		for n < len(ends) && ends[n] == ends[n-1] {
			n++
		}
		if end := slices.Max(ends[:n]); end > live.answer.printed {
			m.printTo(end)
			rows = max(rows, top+n)
		}
	}
	live.answer.part, live.apart = nil, true
	live.tall, live.ends = 0, nil
	m.blocks = slices.Insert(m.blocks, m.done, block{away: slices.Clone(shown[:min(rows, len(shown))])})
	m.done++
	for i := range m.blocks[:m.done] {
		m.blocks[i].stays = true
	}
	return rows
}

// printTo counts the answer as printed up to a place in its text.
func (m *transcript) printTo(end int) {
	a, before := &m.live.answer, len(m.blocks)
	m.think()
	switch {
	case a.raw:
		m.addToAnswer(fixed(strings.Split(a.text[:end], "\n")))
		a.next(end, a.flow)
	case a.code != nil:
		from := len(a.code.lines)
		for _, line := range mdLines(a.text[:end]) {
			a.code.add(line.text)
		}
		m.addCode(a.code, from)
		a.next(end, flow{any: true, block: true})
	default:
		width := m.size.width - gutter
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
	b := mdBlock{kind: mdTable, rows: a.table.draw(r.width, limit), above: a.flow.above(mdTable, lines), lines: n, next: flow{any: true, block: true}}
	b.open = r.growing && (n == len(lines) || lines[n].half)
	for i := range b.rows {
		b.rows[i].open = b.open
	}
	return b
}

// commitCode prints whole lines of code, and reports whether the block ended.
func (m *transcript) commitCode() bool {
	a := &m.live.answer
	code, from, n, to := a.code, len(a.code.lines), 0, 0
	for ; n < len(a.lines) && !a.lines[n].half && a.code != nil; n++ {
		if line := a.lines[n]; isFence(line.text) {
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
		return prefixRows(code.rows(max(from, after), to), strings.Repeat(" ", gutter))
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
	}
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
	m.settle()
	m.blocks = append(m.blocks, b)
	m.live.apart = false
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

// rows are the live ones: the answer the way it looks if this is all of it, after
// what's printed.
func (a *liveAnswer) rows(width, limit int) (rows []rowAt) {
	add := func(row string, end int) {
		for _, part := range strings.Split(ansi.Hardwrap(row, width, true), "\n") {
			rows = append(rows, rowAt{text: part, end: min(end, len(a.text))})
		}
	}
	switch {
	case a.code != nil:
		return a.codeRows(width)
	case a.raw:
		add(untab(a.text), len(a.text))
		return rows
	}
	for i, b := range a.look(width, limit) {
		if i > 0 {
			rows = append(rows, slices.Repeat([]rowAt{emptyRow}, b.above)...)
		} else if a.gap = a.flow.gap(b.above); a.part != nil {
			if a.gap = noRow; a.printed == a.part.start { // Nothing of it is printed anymore.
				a.gap = a.part.gap
			}
		} else if a.printed > 0 {
			b.rows = trimEmpty(b.rows)
		}
		for _, row := range b.rows[max(0, len(b.rows)-limit):] {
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
		column := gutter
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

func (a *liveAnswer) codeRows(width int) (rows []rowAt) {
	for _, line := range a.lines {
		text := line.text
		if words := strings.TrimSpace(text); isFence(text) || words != "" && strings.HasPrefix("```", words) {
			break // It will end the code.
		}
		for _, row := range hang(wrapHighlightedMarkdownCode(a.code.last(text), max(1, width-1-gutter))) {
			rows = append(rows, rowAt{text: row, end: line.end()})
		}
	}
	return rows
}

// isFence reports whether a line starts or ends a block of code.
func isFence(line string) bool { return strings.HasPrefix(strings.TrimSpace(line), "```") }

// liveThoughts lays out thinking as it's written, each finished line once.
type liveThoughts struct {
	all   strings.Builder
	rows  []string
	read  int
	width int
}

func (t *liveThoughts) lines(width, limit int) []string {
	if width != t.width {
		t.rows, t.read, t.width = nil, 0, width
	}
	text := t.all.String()
	for {
		line, _, whole := strings.Cut(text[t.read:], "\n")
		line = strings.TrimSuffix(line, "\r")
		if !whole {
			return trimBlank(slices.Concat(t.rows[max(0, len(t.rows)-limit):], wrapThought(line, width)))
		}
		if strings.TrimSpace(line) != "" || len(t.rows) > 0 {
			t.rows = append(t.rows, wrapThought(line, width)...)
		}
		t.read += len(line) + 1
	}
}

func trimBlank(rows []string) []string {
	for len(rows) > 0 && strings.TrimSpace(rows[len(rows)-1]) == "" {
		rows = rows[:len(rows)-1]
	}
	return rows
}
