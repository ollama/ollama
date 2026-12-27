package chat

import (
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
}

func (r markdownRenderer) render(markdown string) string {
	r.width = max(r.width, 1)
	source := strings.Split(strings.TrimRight(markdown, "\n"), "\n")
	var rendered []string
	inCodeBlock := false
	codeLanguage := ""
	var codeLines []string
	afterBlock, afterRule, afterHeading := false, false, false
	for i := 0; i < len(source); i++ {
		line := strings.TrimRight(source[i], "\r")
		trimmed := strings.TrimSpace(line)
		if afterBlock && trimmed != "" {
			rendered = markdownGap(rendered)
		}
		afterBlock = false
		if trimmed != "" && !inCodeBlock && !markdownThematicBreak(trimmed) {
			_, heading := markdownHeading(trimmed)
			if afterRule || heading && !afterHeading {
				rendered = markdownSection(rendered)
			}
			afterRule, afterHeading = false, heading
		}

		if strings.HasPrefix(trimmed, "```") {
			if inCodeBlock {
				rendered = append(rendered, hang(r.narrow().codeBlock(codeLines, codeLanguage))...)
				codeLines = nil
				inCodeBlock = false
				codeLanguage = ""
				afterBlock = true
			} else {
				inCodeBlock = true
				rendered = markdownGap(rendered)
				codeLanguage = markdownCodeFenceLanguage(trimmed)
			}
			continue
		}
		if inCodeBlock {
			codeLines = append(codeLines, line)
			continue
		}

		if table, consumed := renderMarkdownTable(source[i:], r.width); consumed > 0 {
			rendered = append(markdownGap(rendered), table...)
			i += consumed - 1
			afterBlock = true
			continue
		}

		if markdownThematicBreak(trimmed) {
			afterRule = true
			continue
		}
		if markdownBlockquoteStart(line) {
			if quoted, consumed := r.blockquote(source[i:]); consumed > 0 {
				rendered = append(rendered, quoted...)
				i += consumed - 1
				continue
			}
		}
		if _, ok := markdownListItemMatch(line); ok {
			if listed, consumed := r.list(source[i:]); consumed > 0 {
				rendered = append(markdownGap(rendered), listed...)
				i += consumed - 1
				if last := listed[len(listed)-1]; strings.TrimSpace(source[i]) == "" && strings.TrimSpace(last) != "" {
					rendered = append(rendered, "")
				}
				continue
			}
		}

		if heading, ok := markdownHeading(trimmed); ok {
			head := parseMarkdownInline(heading, markdownStrong)
			for i := range head {
				head[i].style &^= markdownCode // A heading is one color.
			}
			rendered = append(markdownGap(rendered), wrapInlineRunes(head, r.width, r.scrollback)...)
			continue
		}

		if trimmed == "" {
			rendered = append(rendered, "")
			continue
		}
		if strings.HasPrefix(line, "    ") || strings.HasPrefix(line, "\t") {
			rendered = append(rendered, r.codeBlock([]string{line}, "")...)
			continue
		}
		rendered = append(rendered, r.wrap(line, r.width)...)
	}
	if inCodeBlock {
		rendered = append(rendered, hang(r.narrow().openBlock(codeLines, codeLanguage))...)
	}
	return strings.Join(rendered, "\n")
}

func markdownGap(rows []string) []string {
	if n := len(rows); n > 0 && strings.TrimSpace(rows[n-1]) != "" {
		return append(rows, "")
	}
	return rows
}

// markdownSection leaves two blank rows before a heading, or where the model
// drew a line. The space says it without one.
func markdownSection(rows []string) []string {
	for len(rows) > 0 && strings.TrimSpace(rows[len(rows)-1]) == "" {
		rows = rows[:len(rows)-1]
	}
	if len(rows) == 0 {
		return rows
	}
	return append(rows, "", "")
}

// startsSection reports whether text opens with a heading or a line.
func startsSection(text string) bool {
	line, _, _ := strings.Cut(strings.TrimSpace(text), "\n")
	_, heading := markdownHeading(line)
	return heading || markdownThematicBreak(line)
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
}

// Parse emphasis before wrapping so delimiters can span visual lines.
func (r markdownRenderer) wrap(line string, width int) []string {
	return wrapInlineRunes(parseMarkdownInline(line, 0), width, r.scrollback)
}

func wrapInlineRunes(runes []markdownInlineRune, width int, scrollback bool) []string {
	var lines []string
	wrapRanges(runes, width, scrollback, func(start, end int) {
		lines = append(lines, renderMarkdownRunes(runes[start:end]))
	})
	return lines
}

// Report the original rune offsets so cursor movement and rendering use the
// same breaks. Only the separating space is dropped. Long tokens stay whole
// in scrollback so the terminal wraps them without adding newlines on copy.
func wrapRanges(runes []markdownInlineRune, width int, scrollback bool, emit func(start, end int)) {
	text := markdownText(runes)
	start, columns := 0, 0
	space, spaceColumn := -1, 0
	for i := 0; len(text) > 0; {
		cluster, rest, cells, _ := ansi.FirstGraphemeCluster(text, -1)
		if cluster == "\t" {
			cells = 4
		}
		columns += cells
		if cluster == " " && runes[i].style&markdownCode == 0 && i > start && runes[i-1].r != ' ' && rest != "" {
			space, spaceColumn = i, columns
		}
		if columns > width {
			switch {
			case space >= start:
				emit(start, space)
				start, columns = space+1, columns-spaceColumn
			case !scrollback && i > start:
				emit(start, i)
				start, columns = i, cells
			}
		}
		i += utf8.RuneCountInString(cluster)
		text = rest
	}
	emit(start, len(runes))
}

func parseMarkdownInline(line string, style markdownInlineStyle) []markdownInlineRune {
	var out []markdownInlineRune
	for len(line) > 0 {
		if strings.HasPrefix(line, "![") {
			if text, rest, ok := markdownImageParts(line); ok {
				out = appendMarkdownRunes(out, text, style|markdownImage)
				line = rest
				continue
			}
		}
		if strings.HasPrefix(line, "[") {
			if text, rest, ok := markdownLinkParts(line); ok {
				out = appendMarkdownRunes(out, text, style|markdownLink)
				line = rest
				continue
			}
		}
		if strings.HasPrefix(line, "`") {
			if end := strings.Index(line[1:], "`"); end >= 0 {
				out = appendMarkdownRunes(out, line[1:end+1], style|markdownCode)
				line = line[end+2:]
				continue
			}
		}
		if (strings.HasPrefix(line, "**") || strings.HasPrefix(line, "__")) && canOpenMarkdownStrong(out) {
			delimiter := line[:2]
			if end := strings.Index(line[2:], delimiter); end >= 0 {
				if strings.HasPrefix(line[end+4:], delimiter[:1]) {
					end++ // ***both***: the outer pair closes last.
				}
				out = append(out, parseMarkdownInline(line[2:end+2], style|markdownStrong)...)
				line = line[end+4:]
				continue
			}
		}
		if inner, rest, ok := markdownEmphasisParts(out, line); ok {
			out = append(out, parseMarkdownInline(inner, style|markdownEmphasis)...)
			line = rest
			continue
		}

		r, size := utf8.DecodeRuneInString(line)
		out = append(out, markdownInlineRune{r: r, style: style})
		line = line[size:]
	}
	return out
}

// markdownEmphasisParts is strict about what surrounds the marks, so globs,
// pointers and snake_case stay as they are.
func markdownEmphasisParts(out []markdownInlineRune, line string) (inner, rest string, ok bool) {
	if line[0] != '*' && line[0] != '_' {
		return "", "", false
	}
	if len(out) > 0 && !unicode.IsSpace(out[len(out)-1].r) && !strings.ContainsRune("([{\"'“‘—", out[len(out)-1].r) {
		return "", "", false
	}
	end := strings.IndexByte(line[1:], line[0])
	if end <= 0 {
		return "", "", false
	}
	inner, rest = line[1:end+1], line[end+2:]
	first, _ := utf8.DecodeRuneInString(inner)
	last, _ := utf8.DecodeLastRuneInString(inner)
	next, _ := utf8.DecodeRuneInString(rest)
	ok = !unicode.IsSpace(first) && !unicode.IsSpace(last) &&
		(rest == "" || !unicode.IsLetter(next) && !unicode.IsDigit(next) && next != rune(line[0]))
	return inner, rest, ok
}

func markdownLinkParts(line string) (string, string, bool) {
	return markdownLinkLike(line, "[")
}

func markdownImageParts(line string) (string, string, bool) {
	return markdownLinkLike(line, "![")
}

func markdownLinkLike(line, open string) (string, string, bool) {
	if !strings.HasPrefix(line, open) {
		return "", line, false
	}
	close, ok := markdownMatchBracket(line, len(open), '[', ']')
	if !ok || close+1 >= len(line) || line[close+1] != '(' {
		return "", line, false
	}
	end, ok := markdownMatchBracket(line, close+2, '(', ')')
	if !ok {
		return "", line, false
	}
	return line[len(open):close], line[end+1:], true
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

// Keep delimiter-like text in bare URLs and identifiers literal.
func canOpenMarkdownStrong(out []markdownInlineRune) bool {
	if len(out) == 0 {
		return true
	}
	previous := out[len(out)-1].r
	return (unicode.IsSpace(previous) || unicode.IsPunct(previous)) && !markdownStrongInURL(out)
}

func markdownStrongInURL(out []markdownInlineRune) bool {
	start := len(out)
	for start > 0 && !unicode.IsSpace(out[start-1].r) {
		start--
	}

	var token strings.Builder
	for _, item := range out[start:] {
		token.WriteRune(item.r)
	}
	return strings.Contains(token.String(), "://")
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

func (r markdownRenderer) blockquote(lines []string) ([]string, int) {
	var inner []string
	consumed := 0
	for consumed < len(lines) {
		trimmed := strings.TrimSpace(lines[consumed])
		if !strings.HasPrefix(trimmed, ">") {
			break
		}
		body := strings.TrimPrefix(trimmed, ">")
		body = strings.TrimPrefix(body, " ")
		inner = append(inner, body)
		consumed++
	}
	if len(inner) == 0 {
		return nil, 0
	}
	r.width -= 2
	rendered := r.render(strings.Join(inner, "\n"))
	prefix := chatBlockquoteStyle.Render("▎") + " "
	out := make([]string, 0, len(rendered))
	for _, line := range strings.Split(rendered, "\n") {
		out = append(out, prefix+line)
	}
	return out, consumed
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

func (r markdownRenderer) list(lines []string) ([]string, int) {
	first, ok := markdownListItemMatch(lines[0])
	if !ok {
		return nil, 0
	}
	baseIndent := first.indent
	var rendered []string
	consumed := 0
	pendingBlank := false
	for consumed < len(lines) {
		line := lines[consumed]
		item, isItem := markdownListItemMatch(line)
		if isItem {
			if item.indent < baseIndent {
				break
			}
			if item.indent > baseIndent {
				sub, subConsumed := r.list(lines[consumed:])
				if subConsumed > 0 {
					rendered = append(rendered, sub...)
					consumed += subConsumed
					pendingBlank = false
					continue
				}
			}
			if pendingBlank {
				rendered = markdownGap(rendered)
				pendingBlank = false
			}
			itemLines, itemConsumed := r.listItem(lines[consumed:])
			rendered = append(rendered, itemLines...)
			consumed += itemConsumed
			continue
		}
		if strings.TrimSpace(line) == "" {
			pendingBlank = true
			consumed++
			continue
		}
		break
	}
	return rendered, consumed
}

func (item markdownListMarker) prefix() string {
	return strings.Repeat(" ", item.indent) + markdownListBullet(item) + " "
}

func (r markdownRenderer) listItem(lines []string) ([]string, int) {
	item, _ := markdownListItemMatch(lines[0])
	contentIndent := item.indent + len(item.marker) + 1
	textWidth := max(1, r.width-contentIndent)

	var rendered []string
	first := r.wrap(item.content, textWidth)
	if len(first) == 0 {
		first = []string{""}
	}
	rendered = append(rendered, item.prefix()+first[0])
	contIndent := strings.Repeat(" ", contentIndent)
	for _, l := range first[1:] {
		rendered = append(rendered, contIndent+l)
	}

	consumed := 1
	for consumed < len(lines) {
		line := lines[consumed]
		if held, heldConsumed := r.listBlock(lines[consumed:], contentIndent); heldConsumed > 0 {
			rendered = append(append(markdownGap(rendered), held...), "")
			consumed += heldConsumed
			continue
		}
		if strings.TrimSpace(line) == "" {
			next := consumed + 1
			for next < len(lines) && strings.TrimSpace(lines[next]) == "" {
				next++
			}
			if next >= len(lines) {
				break
			}
			nextLine := lines[next]
			nextItem, isNextItem := markdownListItemMatch(nextLine)
			if isNextItem && nextItem.indent >= contentIndent {
				consumed = next
				sub, subConsumed := r.list(lines[consumed:])
				rendered = append(rendered, sub...)
				consumed += subConsumed
				continue
			}
			if !isNextItem && indentOf(nextLine) >= contentIndent {
				consumed = next
				if _, held := r.listBlock(lines[consumed:], contentIndent); held > 0 {
					continue
				}
				para, paraConsumed := r.continuationParagraph(lines[consumed:], contentIndent)
				if paraConsumed > 0 {
					rendered = append(markdownGap(rendered), para...)
					consumed += paraConsumed
					continue
				}
				break
			}
			break
		}
		nested, isNested := markdownListItemMatch(line)
		if isNested && nested.indent >= contentIndent {
			sub, subConsumed := r.list(lines[consumed:])
			rendered = append(rendered, sub...)
			consumed += subConsumed
			continue
		}
		if !isNested && indentOf(line) >= contentIndent {
			para, paraConsumed := r.continuationParagraph(lines[consumed:], contentIndent)
			if paraConsumed > 0 {
				rendered = append(rendered, para...)
				consumed += paraConsumed
				continue
			}
		}
		break
	}
	return rendered, consumed
}

// listBlock renders code or a table that belongs to a list item.
func (r markdownRenderer) listBlock(lines []string, contentIndent int) ([]string, int) {
	indent := indentOf(lines[0])
	if indent < contentIndent {
		return nil, 0
	}
	var consumed int
	if strings.HasPrefix(lines[0][indent:], "```") {
		for consumed = 1; consumed < len(lines); consumed++ {
			if strings.HasPrefix(strings.TrimSpace(lines[consumed]), "```") {
				consumed++
				break
			}
		}
	} else if _, consumed = renderMarkdownTable(lines, r.width); consumed == 0 {
		return nil, 0
	}
	inner := make([]string, consumed)
	for i, line := range lines[:consumed] {
		inner[i] = line[min(indent, indentOf(line)):]
	}
	r.width -= contentIndent
	rows := strings.Split(r.render(strings.Join(inner, "\n")), "\n")
	return indentLines(rows, strings.Repeat(" ", contentIndent)), consumed
}

func (r markdownRenderer) continuationParagraph(lines []string, contentIndent int) ([]string, int) {
	var para []string
	consumed := 0
	pad := strings.Repeat(" ", contentIndent)
	textWidth := max(1, r.width-contentIndent)
	for consumed < len(lines) {
		line := lines[consumed]
		if strings.TrimSpace(line) == "" {
			break
		}
		if _, isItem := markdownListItemMatch(line); isItem {
			break
		}
		if indentOf(line) < contentIndent {
			break
		}
		stripped := strings.TrimPrefix(line, pad)
		if len(stripped) == len(line) {
			stripped = strings.TrimLeft(line, " \t")
		}
		para = append(para, stripped)
		consumed++
	}
	if len(para) == 0 {
		return nil, 0
	}
	wrapped := r.wrap(strings.Join(para, " "), textWidth)
	out := make([]string, len(wrapped))
	for i, l := range wrapped {
		out[i] = pad + l
	}
	return out, consumed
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

// narrow leaves room to set a block of code apart from the text around it.
func (r markdownRenderer) narrow() markdownRenderer {
	r.width = max(1, r.width-gutter)
	return r
}

func (r markdownRenderer) codeBlock(source []string, language string) []string {
	code := strings.ReplaceAll(strings.Join(source, "\n"), "\t", "    ")
	highlighted := highlightMarkdownCodeBlock(language, code, r.live)
	if r.scrollback {
		return wrapHighlightedMarkdownCode(highlighted, wholeLines)
	}
	return wrapHighlightedMarkdownCode(highlighted, max(1, r.width))
}

// openBlock draws code that's still being written.
func (r markdownRenderer) openBlock(source []string, language string) []string {
	if r.live == nil || len(source) == 0 {
		return r.codeBlock(source, language)
	}
	lines := strings.Split(strings.ReplaceAll(strings.Join(source, "\n"), "\t", "    "), "\n")
	done, last := lines[:len(lines)-1], lines[len(lines)-1]
	writing, _ := colorCode(language, last)
	rows := append(slices.Clone(r.live.color(language, done)), writing)
	return wrapHighlightedMarkdownCode(strings.Join(rows, "\n"), max(1, r.width))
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

// renderMarkdownTable draws a grid with cells that wrap. A table too wide for
// that becomes a list, one row after another.
func renderMarkdownTable(lines []string, width int) ([]string, int) {
	if len(lines) < 2 || !strings.Contains(lines[0], "|") || !isMarkdownTableSeparator(lines[1]) {
		return nil, 0
	}
	var rows [][]markdownCell
	var natural, words []int
	consumed := 0
	for ; consumed < len(lines) && strings.Contains(lines[consumed], "|"); consumed++ {
		if consumed == 1 {
			continue
		}
		var row []markdownCell
		style := markdownInlineStyle(0)
		if consumed == 0 {
			style = markdownStrong
		}
		for i, text := range parseMarkdownTableRow(lines[consumed]) {
			row = append(row, newMarkdownCell(text, style))
			if i == len(natural) {
				natural, words = append(natural, 1), append(words, 1)
			}
			line, word := row[i].widths()
			natural[i], words[i] = max(natural[i], line), max(words[i], word)
		}
		rows = append(rows, row)
	}

	columns := len(natural)
	available := width - 3*columns - 1
	widths := markdownTableWidths(natural, words, available)
	if widths == nil {
		for i := range words {
			words[i] = min(words[i], 12) // Break long words before giving up on the grid.
		}
		widths = markdownTableWidths(natural, words, available)
	}
	wrapped := make([][][]string, len(rows))
	tall := false
	for i, row := range rows {
		for c := range min(len(row), len(widths)) {
			text := row[c].wrap(widths[c])
			tall = tall || len(text) > 6 && widths[c] < 24
			wrapped[i] = append(wrapped[i], text)
		}
	}
	if widths == nil || tall {
		return markdownTableList(rows, width), consumed
	}

	aligns := parseMarkdownTableRow(lines[1])
	rule := func(left, middle, right string) string {
		parts := make([]string, columns)
		for i, w := range widths {
			parts[i] = strings.Repeat("─", w+2)
		}
		return chatTableBorderStyle.Render(left + strings.Join(parts, middle) + right)
	}
	bar := chatTableBorderStyle.Render("│")
	rendered := []string{rule("┌", "┬", "┐")}
	if strings.Trim(lines[0], "| \t") == "" {
		wrapped = wrapped[1:]
	}
	for i, row := range wrapped {
		if i > 0 {
			rendered = append(rendered, rule("├", "┼", "┤"))
		}
		height := 1
		for _, cell := range row {
			height = max(height, len(cell))
		}
		for y := range height {
			line := bar
			for c, w := range widths {
				text, align := "", ""
				if c < len(row) && y < len(row[c]) {
					text = row[c][y]
				}
				if c < len(aligns) {
					align = aligns[c]
				}
				line += " " + alignMarkdownCell(text, align, w) + " " + bar
			}
			rendered = append(rendered, line)
		}
	}
	return append(rendered, rule("└", "┴", "┘")), consumed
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
