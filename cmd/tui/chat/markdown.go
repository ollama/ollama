package chat

import (
	"math"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/mattn/go-runewidth"
	"github.com/muesli/termenv"
)

type markdownCodeBlockCacheKey struct {
	language  string
	source    string
	formatter string
	style     string
}

type markdownRenderer struct {
	width      int
	scrollback bool // Long words and lines of code stay whole, so they copy in one piece.
	live       *liveCode
	from, to   int // places in the source where a row ended when it was printed

	// While the source is still being written, rows tell if more text could change
	// them. No line before settled can turn into something else.
	growing bool
	settled int
}

// mdLine is a line of the source, or what's left of it inside a list or a quote.
type mdLine struct {
	text string
	at   int  // where it starts in the source
	half bool // The rest of it is still to come.
}

func mdLines(source string) (lines []mdLine) {
	for at := 0; ; {
		line, _, more := strings.Cut(source[at:], "\n")
		lines = append(lines, mdLine{text: strings.TrimRight(line, "\r"), at: at})
		if !more {
			return lines
		}
		at += len(line) + 1
	}
}

func (l mdLine) end() int { return l.at + len(l.text) }

func (l mdLine) blank() bool { return strings.TrimSpace(l.text) == "" }

// skip is the line without its first bytes.
func (l mdLine) skip(n int) mdLine { return mdLine{l.text[n:], l.at + n, l.half} }

// trim is the line without the spaces around it.
func (l mdLine) trim() mdLine {
	l = l.skip(len(l.text) - len(strings.TrimLeftFunc(l.text, unicode.IsSpace)))
	l.text = strings.TrimRightFunc(l.text, unicode.IsSpace)
	return l
}

// headerStart is how far into a line the first bar of a table's header can be. With
// no limit, a line of text could turn into a table until it ends.
const headerStart = 100

func canBeHeader(line string) bool {
	bar := strings.IndexByte(strings.TrimLeft(line, " \t"), '|')
	return bar >= 0 && bar < headerStart && !isFence(line)
}

// clear reports whether the rest of a line can't turn it into something else. Marks
// and numbers can start many things, so it takes a letter too.
func (l mdLine) clear() bool {
	text := strings.TrimLeft(l.text, " \t")
	return !l.half || len(text) >= headerStart && text[0] != '|' && strings.Trim(text, "#-*+_>|:`.) \t0123456789") != ""
}

// settled is the place up to which no line can turn into something else.
func settled(lines []mdLine) int {
	n := len(lines)
	at := lines[n-1].end()
	if !lines[n-1].clear() {
		n--
		at = lines[n].at
	}
	if n > 0 && canBeHeader(lines[n-1].text) { // The next line can make it a table.
		at = lines[n-1].at
	}
	return at
}

// ends reports whether nothing settled follows the first lines.
func (r markdownRenderer) ends(lines []mdLine, n int) bool {
	return r.growing && (n == len(lines) || lines[n].at >= r.settled)
}

var emptyRow = rowAt{end: ahead}

func blankRow(row rowAt) bool { return strings.TrimSpace(row.text) == "" }

func prefixRows(rows []rowAt, prefix string) []rowAt {
	for i := range rows {
		if rows[i].text != "" {
			rows[i].text = prefix + rows[i].text
		}
	}
	return rows
}

// flow is what a block has to know about what's above it.
type flow struct {
	any     bool // there's something
	ends    int  // how many empty rows it ended with. They aren't there yet.
	blank   int  // empty lines since
	block   bool // it was code or a table
	rule    bool // the model drew a line
	heading bool
	list    int  // the indent of the list it was in, plus one
	item    int  // the indent of the item above it
	loose   bool // the item took the empty lines under it
}

func (r markdownRenderer) render(markdown string) string {
	return strings.Join(rowTexts(r.lay(mdLines(strings.TrimRight(markdown, "\n")))), "\n")
}

// lay lays out all of lines, with the space between blocks.
func (r markdownRenderer) lay(lines []mdLine) (rows []rowAt) {
	var f flow
	for len(lines) > 0 {
		if lines[0].blank() {
			f.blank++
			lines = lines[1:]
			continue
		}
		b := r.block(lines, f)
		rows = append(append(rows, slices.Repeat([]rowAt{emptyRow}, b.above)...), b.rows...)
		f, lines = b.next, lines[b.lines:]
	}
	return append(rows, slices.Repeat([]rowAt{emptyRow}, f.ends)...)
}

type mdKind int

const (
	mdText mdKind = iota // one line
	mdHeading
	mdRule
	mdItem // of a list, with what belongs to it
	mdQuote
	mdTable
	mdCode
)

type mdBlock struct {
	kind  mdKind
	rows  []rowAt
	open  bool // More text could still change it.
	above int  // empty rows between it and what's above
	lines int  // how many it has
	next  flow
}

// kindOf says what the block that starts here is.
func (f flow) kindOf(lines []mdLine) mdKind {
	line := lines[0].text
	item, isItem := markdownListItemMatch(line)
	_, isHeading := markdownHeading(strings.TrimSpace(line))
	switch {
	case isItem && f.goesOn(item):
		return mdItem
	case isFence(line):
		return mdCode
	case isMarkdownTable(lines):
		return mdTable
	case markdownThematicBreak(line):
		return mdRule
	case markdownBlockquoteStart(line):
		return mdQuote
	case isItem:
		return mdItem
	case isHeading:
		return mdHeading
	}
	return mdText
}

// goesOn reports whether an item belongs to the list above it.
func (f flow) goesOn(item markdownListMarker) bool { return f.list > 0 && item.indent >= f.list-1 }

// block lays out the block that starts with the first line, which isn't empty.
func (r markdownRenderer) block(lines []mdLine, f flow) mdBlock {
	line := lines[0]
	b := mdBlock{kind: f.kindOf(lines), lines: 1, next: flow{any: true}}
	all := false // More text could change every row.
	switch b.kind {
	case mdCode:
		for b.lines < len(lines) && !isFence(lines[b.lines].text) {
			b.lines++
		}
		code, language := slices.Clone(lines[1:b.lines]), markdownCodeFenceLanguage(strings.TrimSpace(line.text))
		for i, line := range code {
			code[i] = r.cut(line, false)
		}
		if all = b.lines == len(lines); all {
			b.rows = r.narrow().openBlock(code, language)
		} else {
			b.lines++
			b.rows = r.narrow().codeBlock(code, language)
		}
		prefixRows(b.rows, strings.Repeat(" ", codeIndent))
		b.next.block = true
	case mdTable:
		var table markdownTable
		for b.lines = 0; b.lines < len(lines) && strings.Contains(lines[b.lines].text, "|"); b.lines++ {
			table.add(r.cut(lines[b.lines], true))
		}
		b.rows = table.draw(r.width, 0, math.MaxInt)
		all = r.ends(lines, b.lines) || b.lines < len(lines) && lines[b.lines].half // Its bar can still come.
		b.next.block = true
	case mdRule: // The space says it without a line.
		b.next = f
		b.next.rule, b.next.list = true, 0
		return b
	case mdQuote:
		b.rows, b.lines = r.blockquote(lines)
	case mdItem:
		item, _ := markdownListItemMatch(line.text)
		b.rows, b.lines = r.listItem(lines)
		b.next.list, b.next.item, b.next.loose = item.indent+1, item.indent, lines[b.lines-1].blank()
		if f.goesOn(item) {
			b.next.list = f.list
		}
	case mdHeading:
		text := line.trim()
		text = text.skip(strings.IndexByte(text.text, ' ')).trim()
		runes, open := parseInline(text.text, text.at, markdownStrong)
		for i := range runes {
			runes[i].style &^= markdownCode // A heading is one color.
		}
		b.rows = r.wrapRunes(runes, text.end(), r.changes(text, open), r.width)
		b.next.heading = true
	default:
		if strings.HasPrefix(line.text, "    ") || strings.HasPrefix(line.text, "\t") {
			b.rows, all = r.codeBlock([]mdLine{r.cut(line, false)}, ""), line.half
		} else {
			b.rows = r.wrap(line, r.width)
		}
	}
	all = r.growing && (all || line.end() > r.settled)
	b.open = all
	for i := range b.rows {
		b.rows[i].open = b.rows[i].open || all
		b.open = b.open || b.rows[i].open
	}
	b.above = f.above(b.kind, lines)
	for len(b.rows) > 0 && blankRow(b.rows[len(b.rows)-1]) {
		b.rows = b.rows[:len(b.rows)-1]
		b.next.ends++
	}
	if len(b.rows) == 0 {
		b.next.ends, b.above = b.next.ends+b.above, 0
	}
	return b
}

// above is how many empty rows go over the block that starts with the first line.
func (f flow) above(kind mdKind, lines []mdLine) int {
	apart := f.block || kind == mdCode || kind == mdTable || kind == mdHeading
	blank := min(f.blank, 2)
	if f.loose {
		blank = max(blank, 1)
	}
	if item, _ := markdownListItemMatch(lines[0].text); kind == mdItem && f.goesOn(item) {
		if blank = f.blank; item.indent != f.item {
			blank = 0
		}
	} else if kind == mdItem {
		apart = true
	}
	if f.list > 0 { // A list has one empty row at most, wherever the empty lines are.
		if blank = min(blank, 1); f.ends > 0 {
			blank = 0
		}
	}
	switch rows := f.ends + blank; {
	case f.rule || kind == mdHeading && !f.heading: // It starts a new part.
		if !f.any {
			return 0
		}
		return 2
	case f.any && rows == 0 && apart:
		return 1
	default:
		return rows
	}
}

// gap is that for a block that's printed.
func (f flow) gap(above int) gap {
	if !f.any {
		return oneRow
	}
	return gap(above - 1)
}

func markdownGap(rows []rowAt) []rowAt {
	if n := len(rows); n > 0 && !blankRow(rows[n-1]) {
		return append(rows, emptyRow)
	}
	return rows
}

func markdownHeading(line string) (string, bool) {
	if !strings.HasPrefix(line, "#") {
		return "", false
	}
	level := 0
	for level < len(line) && line[level] == '#' {
		level++
	}
	if level == 0 || level > 6 || level >= len(line) || line[level] != ' ' {
		return "", false
	}
	return strings.TrimSpace(line[level:]), true
}

// Styles combine, so bold text can hold code.
type markdownInlineStyle uint8

const (
	markdownStrong markdownInlineStyle = 1 << iota
	markdownEmphasis
	markdownCode
	markdownLink
	markdownImage
)

type markdownInlineRune struct {
	r     rune
	style markdownInlineStyle
	at    int // where it is in the source
}

// Parse emphasis before wrapping so delimiters can span visual lines.
func (r markdownRenderer) wrap(line mdLine, width int) []rowAt {
	if end := line.end(); !line.half && 0 < end && end <= r.from {
		return printedRow(end)
	}
	runes, open := parseInline(line.text, line.at, 0)
	return r.wrapRunes(runes, line.end(), r.changes(line, open), width)
}

// printedRow stands for all rows up to a place that's printed. They're left out in the end,
// so wrapping and coloring them would be for nothing. Like them, it isn't empty.
func printedRow(end int) []rowAt { return []rowAt{{text: "…", end: end}} }

// changes is the place in a line from which more text could change it. open is the
// first mark that isn't closed.
func (r markdownRenderer) changes(line mdLine, open int) int {
	at := math.MaxInt
	if line.half {
		if at = line.end(); open >= 0 {
			at = open
		}
	}
	if r.growing && line.end() > r.settled {
		at = min(at, r.settled)
	}
	return at
}

// wrapRunes breaks text that ends at a place in the source into rows. A row is open
// if a letter that decided where it ends could change.
func (r markdownRenderer) wrapRunes(runes []markdownInlineRune, end, changes, width int) (rows []rowAt) {
	sure := len(runes) + 2
	if changes < math.MaxInt {
		sure = runeAt(runes, changes)
	}
	before := 0
	wrap := func(runes []markdownInlineRune, end int) {
		wrapRanges(runes, width, r.scrollback, func(start, stop, seen int) {
			row := rowAt{text: renderMarkdownRunes(runes[start:stop]), end: end, open: before+seen >= sure}
			if stop < len(runes) {
				last := runes[stop-1]
				row.end = last.at + utf8.RuneLen(last.r)
			}
			rows = append(rows, row)
		})
	}
	for _, place := range []int{r.from, r.to} {
		if n := runeAt(runes, place); n > 0 && place <= end {
			if place == r.from {
				rows = printedRow(place)
				rows[0].open = n >= sure
			} else {
				wrap(runes[:n], place)
			}
			if n < len(runes) && runes[n].r == ' ' { // as at the end of any row
				n++
			}
			runes, before = runes[n:], before+n
		}
	}
	if len(runes) > 0 || before == 0 {
		wrap(runes, end)
	}
	return rows
}

// runeAt finds the first letter from a place in the source on.
func runeAt(runes []markdownInlineRune, place int) int {
	n, _ := slices.BinarySearchFunc(runes, place, func(r markdownInlineRune, place int) int { return r.at - place })
	return n
}

func wrapInlineRunes(runes []markdownInlineRune, width int, scrollback bool) []string {
	var lines []string
	wrapRanges(runes, width, scrollback, func(start, end, _ int) {
		lines = append(lines, renderMarkdownRunes(runes[start:end]))
	})
	return lines
}

// Report the original rune offsets so cursor movement and rendering use the
// same breaks. Only the separating space is dropped. Long tokens stay whole
// in scrollback so the terminal wraps them without adding newlines on copy.
// Emit also gets how many runes it took to know where the row ends.
func wrapRanges(runes []markdownInlineRune, width int, scrollback bool, emit func(start, end, seen int)) {
	text := markdownText(runes)
	start, columns := 0, 0
	end, next, nextColumn := -1, 0, 0 // the last place to break: what's left out is a space
	wide := false                     // the letter before
	for i := 0; len(text) > 0; {
		cluster, rest, cells := text[:1], text[1:], 1
		if text[0] < ' ' || text[0] > '~' || rest != "" && rest[0] > '~' { // Only plain letters are always one cell.
			cluster, rest, cells, _ = ansi.FirstGraphemeCluster(text, -1)
		}
		if cluster == "\t" {
			cells = 4
		}
		if i > start && runes[i].style&markdownCode == 0 && runes[i-1].r != ' ' {
			if cluster == " " && rest != "" {
				end, next, nextColumn = i, i+1, columns+cells
			} else if cluster != " " && (wide || isWide(cluster, cells)) && !strings.ContainsAny(cluster, noRowStart) {
				end, next, nextColumn = i, i, columns
			}
		}
		size := utf8.RuneCountInString(cluster)
		if columns += cells; columns > width {
			if end > start {
				emit(start, end, i+size)
				start, columns = next, columns-nextColumn
			} else if !scrollback && i > start {
				emit(start, i, i+size)
				start, columns = i, cells
			}
		}
		wide = isWide(cluster, cells)
		i += size
		text = rest
	}
	emit(start, len(runes), len(runes)+1)
}

// isWide is for Chinese, Japanese and the like, which have no spaces between words.
func isWide(cluster string, cells int) bool { return cells == 2 && cluster != "\t" }

// noRowStart is what belongs to the word before it.
const noRowStart = ",.;:!?)]}，。、；：！？）」』】》〉…"

func parseMarkdownInline(line string, style markdownInlineStyle) []markdownInlineRune {
	runes, _ := parseInline(line, 0, style)
	return runes
}

// parseInline also returns the offset of the first mark that more text could still
// close, which would change everything after it, or -1.
func parseInline(line string, at int, style markdownInlineStyle) (out []markdownInlineRune, open int) {
	bold := findBold(line)
	bold.start = at
	out, open = parseMarked(line, at, style, bold)
	if n := bold.undecided; n >= 0 && (open < 0 || at+n < open) {
		open = at + n
	}
	return out, open
}

func parseMarked(line string, at int, style markdownInlineStyle, bold boldMarks) (out []markdownInlineRune, open int) {
	out, open = make([]markdownInlineRune, 0, utf8.RuneCountInString(line)), -1
	undecided := func(yes bool) {
		if yes && open < 0 {
			open = at
		}
	}
	add := func(text string, at int, style markdownInlineStyle) {
		for i, r := range text {
			out = append(out, markdownInlineRune{r: r, style: style, at: at + i})
		}
	}
	nested := func(text string, at int, style markdownInlineStyle) {
		inner, _ := parseMarked(text, at, style, bold)
		out = append(out, inner...)
	}
	take := func(rest string) { line, at = rest, at+len(line)-len(rest) }
	for len(line) > 0 {
		if strings.HasPrefix(line, "![") {
			text, rest, ok, more := markdownLinkLike(line, "![")
			if ok {
				add(text, at+2, style|markdownImage)
				take(rest)
				continue
			}
			undecided(more)
		}
		if strings.HasPrefix(line, "[") {
			text, rest, ok, more := markdownLinkLike(line, "[")
			if ok {
				add(text, at+1, style|markdownLink)
				take(rest)
				continue
			}
			undecided(more)
		}
		if strings.HasPrefix(line, "`") {
			if end := strings.Index(line[1:], "`"); end >= 0 {
				add(line[1:end+1], at+1, style|markdownCode)
				take(line[end+2:])
				continue
			}
			undecided(true)
		}
		if strings.HasPrefix(line, "**") || strings.HasPrefix(line, "__") {
			if end := bold.end(at); end > 0 && end+2 <= len(line) {
				nested(line[2:end], at+2, style|markdownStrong)
				take(line[end+2:])
				continue
			}
		}
		if line[0] == '*' || line[0] == '_' {
			inner, rest, ok, more := markdownEmphasisParts(out, line)
			undecided(more)
			if ok {
				nested(inner, at+1, style|markdownEmphasis)
				take(rest)
				continue
			}
		}

		r, size := utf8.DecodeRuneInString(line)
		out = append(out, markdownInlineRune{r: r, style: style, at: at})
		take(line[size:])
	}
	return out, open
}

// markdownEmphasisParts is strict about what surrounds the marks, so globs,
// pointers and snake_case stay as they are. It also reports whether more text could
// change the answer.
func markdownEmphasisParts(out []markdownInlineRune, line string) (inner, rest string, ok, more bool) {
	if len(out) > 0 && !unicode.IsSpace(out[len(out)-1].r) && !strings.ContainsRune("([{\"'“‘—", out[len(out)-1].r) {
		return "", "", false, false
	}
	end := strings.IndexByte(line[1:], line[0])
	if end <= 0 {
		return "", "", false, end < 0 && !strings.HasPrefix(line[1:], " ")
	}
	inner, rest = line[1:end+1], line[end+2:]
	first, _ := utf8.DecodeRuneInString(inner)
	last, _ := utf8.DecodeLastRuneInString(inner)
	next, _ := utf8.DecodeRuneInString(rest)
	ok = !unicode.IsSpace(first) && !unicode.IsSpace(last) &&
		(rest == "" || !unicode.IsLetter(next) && !unicode.IsDigit(next) && next != rune(line[0]))
	return inner, rest, ok, ok && rest == ""
}

// markdownLinkLike also reports whether more text could complete it.
func markdownLinkLike(line, open string) (text, rest string, ok, more bool) {
	close, ok := markdownMatchBracket(line, len(open), '[', ']')
	if !ok || close+1 >= len(line) {
		return "", line, false, true
	}
	if line[close+1] != '(' {
		return "", line, false, false
	}
	end, ok := markdownMatchBracket(line, close+2, '(', ')')
	if !ok {
		return "", line, false, true
	}
	return line[len(open):close], line[end+1:], true, false
}

func markdownMatchBracket(line string, start int, open, close byte) (int, bool) {
	depth := 1
	i := start
	for i < len(line) {
		switch line[i] {
		case '\\':
			i += 2
			continue
		case open:
			depth++
		case close:
			depth--
			if depth == 0 {
				return i, true
			}
		}
		i++
	}
	return 0, false
}

// boldMark is where bold text can start.
type boldMark struct {
	at, end  int // where its marks are, and the ones that close it or -1
	marks    string
	brackets int  // how many brackets were open there
	limit    int  // what isn't closed by then isn't bold
	between  bool // as in (a)**2, with no space on either side
	quiet    bool // keeps its marks until it's closed
}

type boldMarks struct {
	start     int // of the line in the source
	all       []boldMark
	open      []int  // the ones more text can still close
	brackets  []rune // the ones open so far
	undecided int    // the first place more text could change, or -1
}

// boldReach is how far bold text can go on after marks that raise a doubt about it.
// The rows from there on can't be printed before it's clear.
const boldReach = 400

// findBold pairs all the marks of a line in one pass. Marks in code, links and math aren't
// for bold text, and neither are those in brackets that close first, as in f(**a).
func findBold(line string) (b boldMarks) {
	b.undecided = -1
	if !strings.Contains(line, "**") && !strings.Contains(line, "__") {
		return b
	}
	previous, url, links := ' ', false, strings.Contains(line, "](")
	for i := 0; i < len(line); {
		r, size := utf8.DecodeRuneInString(line[i:])
		if r == '[' && links {
			if _, rest, ok, _ := markdownLinkLike(line[i:], "["); ok {
				i, previous, url = len(line)-len(rest), ')', false
				continue
			}
		}
		switch {
		case r == '`':
			if n := strings.IndexByte(line[i+1:], '`'); n >= 0 {
				size = n + 2
			} else if len(b.open) > 0 { // The rest can still turn out to be code.
				b.change(b.all[b.open[0]].at)
			}
		case r == '*' && strings.HasPrefix(line[i:], "**"), r == '_' && strings.HasPrefix(line[i:], "__"):
			size = b.add(line, i, previous, url)
		case unicode.In(r, unicode.Ps):
			b.brackets = append(b.brackets, r)
		case unicode.In(r, unicode.Pe):
			b.closeBracket(r, line[i+size:])
		case r == ':' && strings.HasPrefix(line[i:], "://"):
			url = true
		}
		if unicode.IsSpace(r) || r > '~' && unicode.IsPunct(r) {
			url = false
		}
		previous = r
		i += size
	}
	b.expire(len(line))
	if len(b.open) > 0 {
		b.change(b.all[b.open[0]].at)
	}
	return b
}

// closeBracket gives up on the marks in a pair of brackets, unless they're closed right
// after it, as in (**a)**.
func (b *boldMarks) closeBracket(r rune, rest string) {
	n := len(b.brackets) - 1
	if n < 0 || r-b.brackets[n] != 1 && r-b.brackets[n] != 2 { // That's how far apart pairs are.
		return
	}
	b.brackets = b.brackets[:n]
	for i := len(b.open) - 1; i >= 0 && b.all[b.open[i]].brackets > n; i-- {
		if marks := b.all[b.open[i]].marks; strings.HasPrefix(rest, marks) || strings.HasPrefix(marks, rest) {
			return
		}
		b.open = b.open[:i]
	}
}

func (b *boldMarks) change(at int) {
	if b.undecided < 0 || at < b.undecided {
		b.undecided = at
	}
}

// expire gives up on the marks that had to be closed before a place.
func (b *boldMarks) expire(at int) {
	for len(b.open) > 0 && b.all[b.open[0]].limit < at {
		b.open = b.open[1:]
	}
}

// add closes bold text with the marks at a place, or starts some. It returns how many it used.
func (b *boldMarks) add(line string, at int, previous rune, url bool) int {
	b.expire(at)
	marks := line[at : at+2]
	next, _ := utf8.DecodeRuneInString(line[at+2:])
	count := 2
	for count < 4 && at+count < len(line) && line[at+count] == marks[0] {
		count++
	}
	last := count < 4 && at+count == len(line) // What comes next can change all of it.
	if last {
		b.change(at)
	}
	wide := func(r rune) bool {
		return marks == "**" && r > '~' && isWide(string(r), ansi.StringWidth(string(r)))
	}
	word := func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }
	closed := strings.ContainsRune(")]},`", previous)
	between := (word(previous) || closed) && word(next) && !wide(next)

	n := len(b.open) - 1
	for n >= 0 && b.all[b.open[n]].marks != marks {
		n--
	}
	if n >= 0 && !unicode.IsSpace(previous) && !(word(next) && unicode.In(previous, unicode.Ps, unicode.Pi)) {
		if start := &b.all[b.open[n]]; at > start.at+2 && !(between && start.between) {
			if last {
				b.change(start.at)
			}
			b.open, b.brackets = b.open[:n], b.brackets[:min(len(b.brackets), start.brackets)]
			// The outer pair closes last, in ***both*** and in **bold *both***.
			after, _ := utf8.DecodeRuneInString(line[at+count:])
			if start.end = at; count > 2 && line[start.at+2] == marks[0] || count == 3 && !word(after) {
				start.end++
				return 3
			}
			return 2
		}
	}

	limit := math.MaxInt
	if between || len(b.open) > 0 {
		limit = at + boldReach
	}
	for _, n := range b.open {
		b.all[n].limit = min(b.all[n].limit, limit)
	}
	// Words of Chinese and the like have no spaces around them, so there bold can start
	// in the middle of a line.
	edge := at == 0 || unicode.IsSpace(previous) || unicode.IsPunct(previous) || closed
	if unicode.IsSpace(next) || url || !edge && !wide(previous) && !wide(next) {
		return 1
	}
	b.open = append(b.open, len(b.all))
	b.all = append(b.all, boldMark{
		at: at, end: -1, marks: marks, brackets: len(b.brackets), limit: limit,
		between: between, quiet: between && (closed || unicode.IsDigit(next)),
	})
	return 2
}

// end is how far from a place in the source the marks are that close the ones there, or -1.
func (b boldMarks) end(at int) int {
	at -= b.start
	n, ok := slices.BinarySearchFunc(b.all, at, func(m boldMark, at int) int { return m.at - at })
	if !ok || b.all[n].end < 0 {
		return -1
	}
	return b.all[n].end - at
}

func appendMarkdownRunes(out []markdownInlineRune, text string, style markdownInlineStyle) []markdownInlineRune {
	for _, r := range text {
		out = append(out, markdownInlineRune{r: r, style: style})
	}
	return out
}

func markdownText(runes []markdownInlineRune) string {
	var b strings.Builder
	b.Grow(len(runes))
	for _, item := range runes {
		b.WriteRune(item.r)
	}
	return b.String()
}

func trimMarkdownSpace(runes []markdownInlineRune) []markdownInlineRune {
	start, end := 0, len(runes)
	for start < end && unicode.IsSpace(runes[start].r) {
		start++
	}
	for end > start && unicode.IsSpace(runes[end-1].r) {
		end--
	}
	return runes[start:end]
}

func renderMarkdownRunes(runes []markdownInlineRune) string {
	var b strings.Builder
	for start := 0; start < len(runes); {
		end := start + 1
		for end < len(runes) && runes[end].style == runes[start].style {
			end++
		}
		b.WriteString(markdownStyle(runes[start].style).Render(markdownText(runes[start:end])))
		start = end
	}
	return b.String()
}

func markdownStyle(on markdownInlineStyle) lipgloss.Style {
	style := lipgloss.NewStyle()
	switch {
	case on&markdownCode != 0:
		style = chatInlineCodeStyle
	case on&markdownLink != 0:
		style = chatLinkStyle
	case on&markdownImage != 0:
		style = chatImageStyle
	}
	if on&markdownStrong != 0 {
		style = style.Bold(true)
	}
	if on&markdownEmphasis != 0 {
		style = style.Italic(true)
	}
	return style
}

func markdownThematicBreak(line string) bool {
	line = strings.TrimSpace(line)
	if len(line) < 3 {
		return false
	}
	var ch byte
	switch line[0] {
	case '-', '*', '_':
		ch = line[0]
	default:
		return false
	}
	count := 0
	for i := range len(line) {
		switch line[i] {
		case ch:
			count++
		case ' ', '\t':
			continue
		default:
			return false
		}
	}
	return count >= 3
}

func markdownBlockquoteStart(line string) bool {
	return strings.HasPrefix(strings.TrimSpace(line), ">")
}

func (r markdownRenderer) blockquote(lines []mdLine) (rows []rowAt, used int) {
	var inner []mdLine
	for used < len(lines) && markdownBlockquoteStart(lines[used].text) {
		body := lines[used].trim().skip(1)
		if strings.HasPrefix(body.text, " ") {
			body = body.skip(1)
		}
		inner = append(inner, body)
		used++
	}
	end := inner[used-1].end()
	if r.growing = r.ends(lines, used); r.growing {
		r.settled = settled(inner)
	}
	for len(inner) > 0 && inner[len(inner)-1].text == "" {
		inner = inner[:len(inner)-1]
	}
	r.width -= 2
	if rows = r.lay(inner); len(rows) == 0 {
		rows = []rowAt{{}}
	}
	for i := len(rows) - 1; i >= 0 && rows[i].end <= 0; i-- { // They're there even with nothing under them.
		rows[i].end, rows[i].open = end, r.growing
	}
	bar := chatBlockquoteStyle.Render("▎") + " "
	for i := range rows {
		rows[i].text = bar + rows[i].text
	}
	return rows, used
}

type markdownListMarker struct {
	indent  int
	ordered bool
	number  string
	marker  string
	content string
}

// Require a space or line ending after the marker so decimals stay plain text.
func markdownListItemMatch(line string) (markdownListMarker, bool) {
	indent := 0
	for indent < len(line) && line[indent] == ' ' {
		indent++
	}
	rest := line[indent:]
	if rest == "" {
		return markdownListMarker{}, false
	}
	var m markdownListMarker
	m.indent = indent
	switch rest[0] {
	case '-', '*', '+':
		if len(rest) == 1 || (rest[1] != ' ' && rest[1] != '\t') {
			return markdownListMarker{}, false
		}
		m.marker = string(rest[0])
		m.content = strings.TrimLeft(rest[1:], " \t")
		return m, true
	default:
		i := 0
		for i < len(rest) && rest[i] >= '0' && rest[i] <= '9' {
			i++
		}
		if i == 0 || i >= len(rest) {
			return markdownListMarker{}, false
		}
		if rest[i] != '.' && rest[i] != ')' {
			return markdownListMarker{}, false
		}
		if i+1 < len(rest) && rest[i+1] != ' ' && rest[i+1] != '\t' {
			return markdownListMarker{}, false
		}
		m.ordered = true
		m.number = rest[:i]
		m.marker = rest[:i+1]
		m.content = strings.TrimLeft(rest[i+1:], " \t")
		return m, true
	}
}

func (r markdownRenderer) list(lines []mdLine) (rows []rowAt, used int) {
	first, ok := markdownListItemMatch(lines[0].text)
	if !ok {
		return nil, 0
	}
	blank := false
	for used < len(lines) {
		item, ok := markdownListItemMatch(lines[used].text)
		var more []rowAt
		var n int
		switch {
		case lines[used].blank():
			blank = true
			used++
			continue
		case !ok || item.indent < first.indent:
			return rows, used
		case item.indent > first.indent:
			more, n = r.list(lines[used:])
		default:
			if blank {
				rows = markdownGap(rows)
			}
			more, n = r.listItem(lines[used:])
		}
		rows, used, blank = append(rows, more...), used+n, false
	}
	return rows, used
}

func (item markdownListMarker) prefix() string {
	return strings.Repeat(" ", item.indent) + markdownListBullet(item) + " "
}

func (r markdownRenderer) listItem(lines []mdLine) (rows []rowAt, used int) {
	item, _ := markdownListItemMatch(lines[0].text)
	inside := item.indent + len(item.marker) + 1
	pad := strings.Repeat(" ", inside)
	rows = r.wrap(lines[0].skip(len(lines[0].text)-len(item.content)), max(1, r.width-inside))
	for i := range rows {
		rows[i].text = pad + rows[i].text
	}
	rows[0].text = item.prefix() + rows[0].text[len(pad):]

	for used = 1; used < len(lines); {
		next := used
		for next < len(lines) && lines[next].blank() {
			next++
		}
		if next == len(lines) || indentOf(lines[next].text) < inside {
			break
		}
		more, n := r.listBlock(lines[next:], inside)
		if _, nested := markdownListItemMatch(lines[next].text); n > 0 {
			rows = markdownGap(rows)
		} else if nested {
			more, n = r.list(lines[next:])
		} else {
			if next > used {
				rows = markdownGap(rows)
			}
			more, n = r.continuationParagraph(lines[next:], inside)
		}
		rows, used = append(rows, more...), next+n
	}
	return rows, used
}

// listBlock renders code or a table that belongs to a list item, and the empty row
// after it.
func (r markdownRenderer) listBlock(lines []mdLine, inside int) ([]rowAt, int) {
	indent, kind := indentOf(lines[0].text), flow{}.kindOf(lines)
	if indent < inside || kind != mdCode && kind != mdTable {
		return nil, 0
	}
	var inner []mdLine
	for i, line := range lines { // They can be indented less.
		inner = append(inner, line.skip(min(indent, indentOf(line.text))))
		if i > 0 && (kind == mdCode && isFence(line.text) || kind == mdTable && !strings.Contains(line.text, "|")) {
			break
		}
	}
	r.width -= inside
	b := r.block(inner, flow{})
	rows := append(b.rows, slices.Repeat([]rowAt{{end: ahead, open: b.open}}, b.next.ends+1)...)
	return prefixRows(rows, strings.Repeat(" ", inside)), b.lines
}

// continuationParagraph joins the lines of a paragraph in a list item.
func (r markdownRenderer) continuationParagraph(lines []mdLine, inside int) ([]rowAt, int) {
	var text strings.Builder
	var starts, moved []int // where each line starts in text, and how far that is from the source
	used := 0
	for ; used < len(lines) && !lines[used].blank() && indentOf(lines[used].text) >= inside; used++ {
		if _, item := markdownListItemMatch(lines[used].text); item {
			break
		}
		if used > 0 {
			text.WriteByte(' ')
		}
		line := lines[used].skip(inside)
		starts, moved = append(starts, text.Len()), append(moved, line.at-text.Len())
		text.WriteString(line.text)
	}
	if end := lines[used-1].end(); 0 < end && end <= r.from {
		return prefixRows(printedRow(end), strings.Repeat(" ", inside)), used
	}
	source := func(at int) int {
		line, found := slices.BinarySearch(starts, at)
		if !found {
			line--
		}
		return at + moved[line]
	}
	runes, open := parseInline(text.String(), 0, 0)
	for i := range runes {
		runes[i].at = source(runes[i].at)
	}
	if open >= 0 {
		open = source(open)
	}
	last := lines[used-1]
	last.half = r.ends(lines, used) // Another line can go on with it.
	rows := r.wrapRunes(runes, last.end(), r.changes(last, open), max(1, r.width-inside))
	return prefixRows(rows, strings.Repeat(" ", inside)), used
}

func markdownListBullet(item markdownListMarker) string {
	if item.ordered {
		return item.number + "."
	}
	depth := item.indent / 2
	switch depth % 3 {
	case 1:
		return "◦"
	case 2:
		return "▪"
	default:
		return "•"
	}
}

func indentOf(line string) int {
	n := 0
	for n < len(line) && line[n] == ' ' {
		n++
	}
	return n
}

const wholeLines = 1 << 20

// codeIndent sets a block of code apart from the text around it.
const codeIndent = 4

// narrow leaves room for that.
func (r markdownRenderer) narrow() markdownRenderer {
	r.width = max(1, r.width-codeIndent)
	return r
}

func (r markdownRenderer) codeBlock(source []mdLine, language string) []rowAt {
	code := codeLines(source)
	return r.codeRows(source, highlightMarkdownCodeBlock(language, strings.Join(code, "\n"), r.live))
}

// openBlock draws complete lines of code inside a list or quote.
func (r markdownRenderer) openBlock(source []mdLine, language string) []rowAt {
	if n := len(source); n > 0 && source[n-1].half {
		source = source[:n-1]
	}
	if r.live == nil || len(source) == 0 {
		return r.codeBlock(source, language)
	}
	return r.codeRows(source, strings.Join(r.live.color(language, codeLines(source)), "\n"))
}

func codeLines(source []mdLine) []string {
	lines := make([]string, len(source))
	for i, line := range source {
		lines[i] = strings.ReplaceAll(line.text, "\t", "    ")
	}
	return lines
}

// cut leaves out what's printed of a line already, or isn't yet. Lines of code and rows
// of a table are only split if the terminal pushed half of one into the scrollback. The
// rest of a row keeps its columns.
func (r markdownRenderer) cut(line mdLine, inTable bool) mdLine {
	if n := r.to - line.at; n > 0 && n < len(line.text) {
		line.text = line.text[:n]
	}
	if n := r.from - line.at; n > 0 && n < len(line.text) {
		bars := 0
		if inTable {
			bars = strings.Count(line.text[:n], "|")
		}
		line.text, line.at = strings.Repeat("|", bars)+line.text[n:], line.at+n-bars
	}
	return line
}

func (r markdownRenderer) codeRows(source []mdLine, colored string) (rows []rowAt) {
	for i, line := range wrapHighlightedMarkdownCode(colored, wholeLines) {
		end := 0
		if i < len(source) {
			end = source[i].end()
		}
		parts := []string{line}
		if !r.scrollback {
			parts = wrapHighlightedMarkdownCode(line, max(1, r.width))
		}
		for _, part := range parts {
			rows = append(rows, rowAt{text: part, end: end})
		}
	}
	return rows
}

func markdownCodeFenceLanguage(fence string) string {
	info := strings.TrimSpace(strings.TrimPrefix(fence, "```"))
	if info == "" {
		return ""
	}
	return strings.Fields(info)[0]
}

func highlightMarkdownCodeBlock(language, source string, live *liveCode) string {
	if language == "" || source == "" || lipgloss.ColorProfile() == termenv.Ascii {
		return source
	}

	key := markdownCodeBlockCacheKey{
		language:  language,
		source:    source,
		formatter: markdownCodeFormatter(),
		style:     markdownCodeStyle(),
	}
	if live != nil {
		if highlighted, ok := live.blocks[key]; ok {
			return highlighted
		}
	}

	highlighted, ok := colorCode(language, source)
	if !ok {
		return source
	}
	if live != nil {
		if live.blocks == nil {
			live.blocks = make(map[markdownCodeBlockCacheKey]string)
		}
		live.blocks[key] = highlighted
	}
	return highlighted
}

func wrapHighlightedMarkdownCode(highlighted string, width int) []string {
	lines := strings.Split(ansi.Hardwrap(highlighted, width, true), "\n")
	activeStyle := ""
	for i, line := range lines {
		lines[i] = activeStyle + line
		activeStyle = markdownCodeANSIStyle(activeStyle, line)
		if activeStyle != "" && i < len(lines)-1 {
			lines[i] += "\x1b[0m"
		}
	}
	return lines
}

func markdownCodeANSIStyle(activeStyle, line string) string {
	for {
		start := strings.Index(line, "\x1b[")
		if start < 0 {
			return activeStyle
		}
		line = line[start+2:]
		end := strings.IndexByte(line, 'm')
		if end < 0 {
			return activeStyle
		}
		sequence := line[:end]
		if markdownCodeANSIReset(sequence) {
			activeStyle = ""
		} else {
			activeStyle += "\x1b[" + sequence + "m"
		}
		line = line[end+1:]
	}
}

func markdownCodeANSIReset(sequence string) bool {
	if sequence == "" {
		return true
	}
	for _, parameter := range strings.Split(sequence, ";") {
		if parameter == "0" {
			return true
		}
	}
	return false
}

func markdownCodeFormatter() string {
	switch lipgloss.ColorProfile() {
	case termenv.TrueColor:
		return "terminal16m"
	case termenv.ANSI256:
		return "terminal256"
	default:
		return "terminal16"
	}
}

func markdownCodeStyle() string {
	if lipgloss.HasDarkBackground() {
		return "ollama-dark"
	}
	return "ollama-light"
}

// A cell is the lines its <br> tags split it into.
type markdownCell [][]markdownInlineRune

var markdownBreak = regexp.MustCompile(`(?i)<br\s*/?>`)

func newMarkdownCell(text string, style markdownInlineStyle) (cell markdownCell) {
	text = strings.ReplaceAll(text, "\ufe0f", "") // Terminals disagree on how wide it makes a symbol.
	for _, line := range markdownBreak.Split(text, -1) {
		cell = append(cell, parseMarkdownInline(strings.TrimSpace(line), style))
	}
	return cell
}

// widths are the cell's longest line and its longest word.
func (cell markdownCell) widths() (line, word int) {
	for _, runes := range cell {
		row, run := 0, 0
		for _, item := range runes {
			w := runewidth.RuneWidth(item.r)
			row += w
			if run += w; unicode.IsSpace(item.r) {
				run = 0
			}
			word = max(word, run)
		}
		line = max(line, row)
	}
	return line, word
}

func (cell markdownCell) wrap(width int) (rows []string) {
	for _, runes := range cell {
		rows = append(rows, wrapInlineRunes(runes, width, false)...)
	}
	return rows
}

func isMarkdownTable(lines []mdLine) bool {
	return len(lines) > 1 && canBeHeader(lines[0].text) && isMarkdownTableSeparator(lines[1].text)
}

// markdownTable is a grid with cells that wrap. A table too wide for that becomes a
// list, one row after another. It keeps what it has drawn: a new row only draws
// the others again if it changes the columns.
type markdownTable struct {
	lines          int
	ends           []int // of the rows in the source
	rows           [][]markdownCell
	natural, words []int
	aligns         []string
	bare           bool // the header is empty
	grows          bool // Its rows are printed as they come.

	width  int
	widths []int
	dark   bool
	list   bool
	done   int // how many rows are in drawn
	drawn  []rowAt
}

func (t *markdownTable) add(source mdLine) {
	line := source.text
	t.lines++
	if t.lines == 2 {
		t.aligns = parseMarkdownTableRow(line)
		return
	}
	t.ends = append(t.ends, source.end())
	style := markdownInlineStyle(0)
	if t.lines == 1 {
		style, t.bare = markdownStrong, strings.Trim(line, "| \t") == ""
	}
	var row []markdownCell
	for i, text := range parseMarkdownTableRow(line) {
		row = append(row, newMarkdownCell(text, style))
		if i == len(t.natural) {
			t.natural, t.words = append(t.natural, 1), append(t.words, 1)
		}
		line, word := row[i].widths()
		t.natural[i], t.words[i] = max(t.natural[i], line), max(t.words[i], word)
	}
	t.rows = append(t.rows, row)
}

// grow is for a table that doesn't fit the window. The columns are set once more, with some
// room to spare, and its rows are final from then on.
func (t *markdownTable) grow() { t.grows, t.width = true, 0 }

// columns are as wide as they have to be. Once rows are printed they stay as they are, until a
// word doesn't fit or a cell gets very tall.
func (t *markdownTable) columns(width int) []int {
	available := width - 3*len(t.natural) - 1
	widths := markdownTableWidths(t.natural, t.words, available)
	if widths == nil {
		words := slices.Clone(t.words)
		for i := range words {
			words[i] = min(words[i], 12) // Break long words before giving up on the grid.
		}
		widths = markdownTableWidths(t.natural, words, available)
	}
	if !t.grows || widths == nil {
		return widths
	}
	fits := width == t.width && len(widths) == len(t.widths)
	for i, w := range widths {
		fits = fits && (w <= t.widths[i] || min(t.words[i], 12) <= t.widths[i] && t.natural[i] <= 6*t.widths[i])
		available -= w
	}
	if fits {
		return t.widths
	}
	for i, w := range widths {
		widths[i] += min(available/len(widths), max(4, w/2))
	}
	return widths
}

// draw returns the first rows after what's already printed.
func (t *markdownTable) draw(width, from, limit int) []rowAt {
	dark := lipgloss.HasDarkBackground()
	if widths := t.columns(width); width != t.width || dark != t.dark || !slices.Equal(widths, t.widths) {
		t.width, t.widths, t.dark, t.list, t.done = width, widths, dark, widths == nil, 0
		t.drawn = []rowAt{{text: t.rule("┌", "┬", "┐"), end: ahead}}
	}
	for ; t.done < len(t.rows) && !t.list; t.done++ {
		if !t.drawRow(t.rows[t.done], t.ends[t.done], t.done == 0) {
			t.list, t.done = true, 0
			break
		}
	}
	if t.list && len(t.rows) == 1 {
		return tableRowAt(markdownTableList(t.rows, width), t.ends[0])
	}
	if t.list && t.done == 0 {
		t.done, t.drawn = 1, nil
	}
	for ; t.done < len(t.rows); t.done++ {
		if t.done > 1 {
			t.drawn = append(t.drawn, emptyRow)
		}
		t.drawn = append(t.drawn, tableRowAt(markdownTableList([][]markdownCell{t.rows[0], t.rows[t.done]}, width), t.ends[t.done])...)
	}
	rows := t.drawn
	if from > 0 {
		rows = between(rows, from, math.MaxInt)
	}
	drawn := slices.Clone(firstRows(rows, limit))
	if !t.list && len(drawn) == len(rows) {
		drawn = append(drawn, rowAt{text: t.rule("└", "┴", "┘"), end: t.ends[len(t.ends)-1]})
	}
	return drawn
}

func (t *markdownTable) rule(left, middle, right string) string {
	parts := make([]string, len(t.widths))
	for i, w := range t.widths {
		parts[i] = strings.Repeat("─", w+2)
	}
	return chatTableBorderStyle.Render(left + strings.Join(parts, middle) + right)
}

// drawRow reports false for a row so tall that a list reads better.
func (t *markdownTable) drawRow(row []markdownCell, end int, header bool) bool {
	height := 1
	var cells [][]string
	for c := range min(len(row), len(t.widths)) {
		text := row[c].wrap(t.widths[c])
		if len(text) > 6 && t.widths[c] < 24 {
			return false
		}
		cells, height = append(cells, text), max(height, len(text))
	}
	if header && t.bare {
		return true
	}
	if len(t.drawn) > 1 {
		t.drawn = append(t.drawn, rowAt{text: t.rule("├", "┼", "┤"), end: ahead})
	}
	bar := chatTableBorderStyle.Render("│")
	for y := range height {
		line := bar
		for c, w := range t.widths {
			text, align := "", ""
			if c < len(cells) && y < len(cells[c]) {
				text = cells[c][y]
			}
			if c < len(t.aligns) {
				align = t.aligns[c]
			}
			line += " " + alignMarkdownCell(text, align, w) + " " + bar
		}
		t.drawn = append(t.drawn, rowAt{text: line, end: end})
	}
	return true
}

func tableRowAt(texts []string, end int) []rowAt {
	rows := make([]rowAt, len(texts))
	for i, text := range texts {
		rows[i] = rowAt{text: text, end: end}
	}
	return rows
}

func alignMarkdownCell(text, align string, width int) string {
	space := max(0, width-lipgloss.Width(text))
	left := 0
	if strings.HasSuffix(align, ":") {
		left = space
		if strings.HasPrefix(align, ":") {
			left = space / 2
		}
	}
	return strings.Repeat(" ", left) + text + strings.Repeat(" ", space-left)
}

// markdownTableWidths narrows the widest columns until the table fits. It
// returns nil if that takes a column below its least width.
func markdownTableWidths(natural, least []int, available int) []int {
	widths, total := slices.Clone(natural), 0
	for i, w := range widths {
		widths[i] = max(least[i], min(w, available)) // No column can be wider than the table.
		total += widths[i]
	}
	for ; total > available; total-- {
		widest := -1
		for i, w := range widths {
			if w > least[i] && (widest < 0 || w > widths[widest]) {
				widest = i
			}
		}
		if widest < 0 {
			return nil
		}
		widths[widest]--
	}
	return widths
}

func markdownTableList(rows [][]markdownCell, width int) (rendered []string) {
	oneLine := func(cell markdownCell) (runes []markdownInlineRune) {
		for _, line := range cell {
			runes = append(append(runes, line...), markdownInlineRune{r: ' '})
		}
		return trimMarkdownSpace(runes)
	}
	if len(rows) == 1 {
		for _, header := range rows[0] {
			if label := oneLine(header); len(label) > 0 {
				rendered = append(rendered, wrapInlineRunes(label, width, false)...)
			}
		}
		return rendered
	}
	for i, row := range rows[1:] {
		if i > 0 {
			rendered = append(rendered, "")
		}
		for c, cell := range row {
			var label []markdownInlineRune
			if c < len(rows[0]) {
				label = oneLine(rows[0][c])
			}
			if len(label) > 0 {
				label = appendMarkdownRunes(label, ": ", markdownStrong)
			}
			rendered = append(rendered, wrapInlineRunes(append(label, oneLine(cell)...), width, false)...)
		}
	}
	return rendered
}

func isMarkdownTableSeparator(line string) bool {
	if !strings.Contains(line, "|") {
		return false
	}
	for _, cell := range parseMarkdownTableRow(line) {
		cell = strings.TrimSuffix(strings.TrimPrefix(cell, ":"), ":")
		if cell == "" || strings.Trim(cell, "-") != "" {
			return false
		}
	}
	return true
}

// parseMarkdownTableRow keeps a | that is escaped or inside code.
func parseMarkdownTableRow(line string) (cells []string) {
	line = strings.TrimPrefix(strings.TrimSpace(line), "|")
	start, code := 0, false
	add := func(end int) {
		cells = append(cells, strings.ReplaceAll(strings.TrimSpace(line[start:end]), `\|`, "|"))
		start = end + 1
	}
	for i := 0; i < len(line); i++ {
		switch line[i] {
		case '\\':
			if i+1 < len(line) && line[i+1] == '|' {
				i++
			}
		case '`':
			code = !code && strings.Contains(line[i+1:], "`")
		case '|':
			if !code {
				add(i)
			}
		}
	}
	if start < len(line) {
		add(len(line))
	}
	return cells
}
