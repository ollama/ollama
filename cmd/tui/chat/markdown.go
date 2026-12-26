package chat

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/alecthomas/chroma/v2"
	"github.com/alecthomas/chroma/v2/lexers"
	"github.com/alecthomas/chroma/v2/quick"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

func renderMarkdownForView(markdown string, width int) string {
	return renderMarkdownForViewWithCodeCache(markdown, width, nil)
}

type markdownCodeBlockCacheKey struct {
	language  string
	source    string
	formatter string
	style     string
}

func renderMarkdownForViewWithCodeCache(markdown string, width int, codeCache *map[markdownCodeBlockCacheKey]string) string {
	return markdownRenderer{width: width, codeCache: codeCache}.render(markdown)
}

type markdownRenderer struct {
	width      int
	scrollback bool
	codeCache  *map[markdownCodeBlockCacheKey]string
}

func (r markdownRenderer) render(markdown string) string {
	r.width = max(r.width, 1)
	source := strings.Split(strings.TrimRight(markdown, "\n"), "\n")
	var rendered []string
	inCodeBlock := false
	codeLanguage := ""
	var codeLines []string
	for i := 0; i < len(source); i++ {
		line := strings.TrimRight(source[i], "\r")
		trimmed := strings.TrimSpace(line)

		if strings.HasPrefix(trimmed, "```") {
			if inCodeBlock {
				rendered = append(rendered, r.codeBlock(codeLines, codeLanguage)...)
				codeLines = nil
				inCodeBlock = false
				codeLanguage = ""
			} else {
				inCodeBlock = true
				codeLanguage = markdownCodeFenceLanguage(trimmed)
			}
			rendered = append(rendered, chatMetaStyle.Render(line))
			continue
		}
		if inCodeBlock {
			codeLines = append(codeLines, line)
			continue
		}

		if table, consumed := renderMarkdownTable(source[i:], r.width); consumed > 0 {
			rendered = append(rendered, table...)
			i += consumed - 1
			continue
		}

		if markdownThematicBreak(trimmed) {
			rendered = append(rendered, chatMetaStyle.Render(strings.Repeat("─", r.width)))
			continue
		}
		if markdownBlockquoteStart(line) {
			if quoted, consumed := r.blockquote(source[i:]); consumed > 0 {
				rendered = append(rendered, quoted...)
				i += consumed - 1
				continue
			}
		}
		if item, ok := markdownListItemMatch(line); ok {
			if r.scrollback {
				prefix := item.prefix()
				body := wrapInlineRunes(parseMarkdownInline(item.content), max(1, r.width-ansi.StringWidth(prefix)), true)
				body[0] = prefix + body[0]
				rendered = append(rendered, body...)
				continue
			}
			if listed, consumed := renderMarkdownList(source[i:], r.width); consumed > 0 {
				rendered = append(rendered, listed...)
				i += consumed - 1
				continue
			}
		}

		if heading, ok := markdownHeading(trimmed); ok {
			head := wrapInlineRunes(parseMarkdownInline(heading), r.width, r.scrollback)
			rendered = append(rendered, styleLines(head, chatHeaderStyle)...)
			continue
		}

		if trimmed == "" {
			rendered = append(rendered, "")
			continue
		}
		if strings.HasPrefix(line, "    ") || strings.HasPrefix(line, "\t") {
			if !r.scrollback {
				line = ansi.Hardwrap(line, r.width, true)
			}
			rendered = append(rendered, line)
			continue
		}
		rendered = append(rendered, wrapInlineRunes(parseMarkdownInline(line), r.width, r.scrollback)...)
	}
	if inCodeBlock {
		// Avoid re-lexing the growing block on every streamed delta.
		rendered = append(rendered, r.codeBlock(codeLines, "")...)
	}
	return strings.Join(rendered, "\n")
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

type markdownInlineStyle uint8

const (
	markdownPlain markdownInlineStyle = iota
	markdownStrong
	markdownCode
	markdownLink
	markdownImage
)

type markdownInlineRune struct {
	r     rune
	style markdownInlineStyle
}

// Parse emphasis before wrapping so delimiters can span visual lines.
func wrapMarkdownInline(line string, width int) []string {
	return wrapInlineRunes(parseMarkdownInline(line), width, false)
}

// Replace only the separating space. Leave long tokens intact in scrollback
// so the terminal can wrap them without adding newlines to copied text.
func wrapInlineRunes(runes []markdownInlineRune, width int, scrollback bool) []string {
	var lines []string
	text := markdownText(runes)
	start, columns := 0, 0
	space, spaceColumn := -1, 0
	for i := 0; len(text) > 0; {
		cluster, rest, cells, _ := ansi.FirstGraphemeCluster(text, -1)
		if cluster == "\t" {
			cells = 4
		}
		columns += cells
		if cluster == " " && runes[i].style != markdownCode && i > start && runes[i-1].r != ' ' && rest != "" {
			space, spaceColumn = i, columns
		}
		if columns > width {
			switch {
			case space >= start:
				lines = append(lines, renderMarkdownRunes(runes[start:space]))
				start, columns = space+1, columns-spaceColumn
			case !scrollback && i > start:
				lines = append(lines, renderMarkdownRunes(runes[start:i]))
				start, columns = i, cells
			}
		}
		i += utf8.RuneCountInString(cluster)
		text = rest
	}
	return append(lines, renderMarkdownRunes(runes[start:]))
}

func parseMarkdownInline(line string) []markdownInlineRune {
	var out []markdownInlineRune
	for len(line) > 0 {
		if strings.HasPrefix(line, "![") {
			if text, rest, ok := markdownImageParts(line); ok {
				out = appendMarkdownRunes(out, text, markdownImage)
				line = rest
				continue
			}
		}
		if strings.HasPrefix(line, "[") {
			if text, rest, ok := markdownLinkParts(line); ok {
				out = appendMarkdownRunes(out, text, markdownLink)
				line = rest
				continue
			}
		}
		if strings.HasPrefix(line, "`") {
			if end := strings.Index(line[1:], "`"); end >= 0 {
				out = appendMarkdownRunes(out, line[1:end+1], markdownCode)
				line = line[end+2:]
				continue
			}
		}
		if (strings.HasPrefix(line, "**") || strings.HasPrefix(line, "__")) && canOpenMarkdownStrong(out) {
			delimiter := line[:2]
			if end := strings.Index(line[2:], delimiter); end >= 0 {
				out = appendMarkdownRunes(out, line[2:end+2], markdownStrong)
				line = line[end+4:]
				continue
			}
		}

		r, size := utf8.DecodeRuneInString(line)
		out = append(out, markdownInlineRune{r: r, style: markdownPlain})
		line = line[size:]
	}
	return out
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

func renderMarkdownRunes(runes []markdownInlineRune) string {
	var b strings.Builder
	for start := 0; start < len(runes); {
		end := start + 1
		for end < len(runes) && runes[end].style == runes[start].style {
			end++
		}
		text := markdownText(runes[start:end])
		switch runes[start].style {
		case markdownStrong:
			b.WriteString(chatStrongStyle.Render(text))
		case markdownCode:
			b.WriteString(chatInlineCodeStyle.Render(text))
		case markdownLink:
			b.WriteString(chatLinkStyle.Render(text))
		case markdownImage:
			b.WriteString(chatImageStyle.Render(text))
		default:
			b.WriteString(text)
		}
		start = end
	}
	return b.String()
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

func renderMarkdownList(lines []string, width int) ([]string, int) {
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
				sub, subConsumed := renderMarkdownList(lines[consumed:], width)
				if subConsumed > 0 {
					rendered = append(rendered, sub...)
					consumed += subConsumed
					pendingBlank = false
					continue
				}
			}
			if pendingBlank {
				rendered = append(rendered, "")
				pendingBlank = false
			}
			itemLines, itemConsumed := renderMarkdownListItem(lines[consumed:], width)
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

func renderMarkdownListItem(lines []string, width int) ([]string, int) {
	item, _ := markdownListItemMatch(lines[0])
	contentIndent := item.indent + len(item.marker) + 1
	textWidth := max(1, width-contentIndent)

	var rendered []string
	first := wrapMarkdownInline(item.content, textWidth)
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
				sub, subConsumed := renderMarkdownList(lines[consumed:], width)
				rendered = append(rendered, sub...)
				consumed += subConsumed
				continue
			}
			if !isNextItem && indentOf(nextLine) >= contentIndent {
				consumed++
				para, paraConsumed := markdownContinuationParagraph(lines[consumed:], contentIndent, width)
				if paraConsumed > 0 {
					rendered = append(rendered, "")
					rendered = append(rendered, para...)
					consumed += paraConsumed
					continue
				}
				break
			}
			break
		}
		nested, isNested := markdownListItemMatch(line)
		if isNested && nested.indent >= contentIndent {
			sub, subConsumed := renderMarkdownList(lines[consumed:], width)
			rendered = append(rendered, sub...)
			consumed += subConsumed
			continue
		}
		if !isNested && indentOf(line) >= contentIndent {
			para, paraConsumed := markdownContinuationParagraph(lines[consumed:], contentIndent, width)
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

func markdownContinuationParagraph(lines []string, contentIndent, width int) ([]string, int) {
	var para []string
	consumed := 0
	pad := strings.Repeat(" ", contentIndent)
	textWidth := max(1, width-contentIndent)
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
	wrapped := wrapMarkdownInline(strings.Join(para, " "), textWidth)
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

func (r markdownRenderer) codeBlock(source []string, language string) []string {
	if len(source) == 0 {
		return nil
	}
	code := highlightMarkdownCodeBlock(language, strings.Join(source, "\n"), r.codeCache)
	if r.scrollback {
		return []string{code}
	}
	return wrapHighlightedMarkdownCode(strings.ReplaceAll(code, "\t", "    "), r.width)
}

func markdownCodeFenceLanguage(fence string) string {
	info := strings.TrimSpace(strings.TrimPrefix(fence, "```"))
	if info == "" {
		return ""
	}
	return strings.Fields(info)[0]
}

func highlightMarkdownCodeBlock(language, source string, codeCache *map[markdownCodeBlockCacheKey]string) string {
	if language == "" || source == "" || lipgloss.ColorProfile() == termenv.Ascii {
		return source
	}

	key := markdownCodeBlockCacheKey{
		language:  language,
		source:    source,
		formatter: markdownCodeFormatter(),
		style:     markdownCodeStyle(),
	}
	if codeCache != nil {
		if highlighted, ok := (*codeCache)[key]; ok {
			return highlighted
		}
	}

	var rendered strings.Builder
	if lexer := lexers.Get(language); lexer != nil && lexer.Config().Name == "Bash" {
		if err := highlightShell(&rendered, lexer, source); err != nil {
			return source
		}
	} else if err := quick.Highlight(&rendered, source, language, key.formatter, key.style); err != nil {
		return source
	}
	highlighted := rendered.String()
	if !strings.HasSuffix(source, "\n") {
		highlighted = strings.TrimSuffix(highlighted, "\n")
	}
	if codeCache != nil {
		if *codeCache == nil {
			*codeCache = make(map[markdownCodeBlockCacheKey]string)
		}
		(*codeCache)[key] = highlighted
	}
	return highlighted
}

// Bash emits words, whitespace and flags as separate Text tokens. The quick
// formatter coalesces them, losing the boundaries we need for coloring.
func highlightShell(out *strings.Builder, lexer chroma.Lexer, source string) error {
	next, err := lexer.Tokenise(nil, source)
	if err != nil {
		return err
	}
	for token := next(); token != chroma.EOF; token = next() {
		value := token.Value
		var style lipgloss.Style
		switch {
		case token.Type == chroma.NameBuiltin,
			token.Type == chroma.Text && !strings.HasPrefix(value, "-") && strings.Trim(value, " \t\n<>$") != "":
			style = chatShellWordStyle
		case token.Type.InSubCategory(chroma.LiteralString):
			style = chatShellStringStyle
		case token.Type == chroma.NameVariable || token.Type == chroma.Keyword:
			style = chatInlineCodeStyle
		case token.Type.InCategory(chroma.Comment):
			style = chatMetaStyle
		default:
			out.WriteString(value)
			continue
		}
		// Rendering a multiline token as a single box would pad shorter lines.
		lines := styleLines(strings.Split(value, "\n"), style.TabWidth(lipgloss.NoTabConversion))
		out.WriteString(strings.Join(lines, "\n"))
	}
	return nil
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
		return "github-dark"
	}
	return "github"
}

func renderMarkdownTable(lines []string, width int) ([]string, int) {
	if len(lines) < 2 || !looksLikeMarkdownTableRow(lines[0]) || !isMarkdownTableSeparator(lines[1]) {
		return nil, 0
	}

	var rows [][]string
	consumed := 0
	for consumed < len(lines) && looksLikeMarkdownTableRow(lines[consumed]) {
		if consumed == 1 && isMarkdownTableSeparator(lines[consumed]) {
			consumed++
			continue
		}
		rows = append(rows, parseMarkdownTableRow(lines[consumed]))
		consumed++
	}
	if len(rows) == 0 {
		return nil, 0
	}

	columnCount := 0
	for _, row := range rows {
		columnCount = max(columnCount, len(row))
	}
	naturalWidths := make([]int, columnCount)
	for _, row := range rows {
		for i := range columnCount {
			cell := ""
			if i < len(row) {
				cell = row[i]
			}
			naturalWidths[i] = max(naturalWidths[i], markdownInlineWidth(cell))
		}
	}
	widths := markdownTableColumnWidths(naturalWidths, width)

	var rendered []string
	for rowIndex, row := range rows {
		wrappedCells := make([][]string, columnCount)
		rowHeight := 1
		for i := range columnCount {
			cell := ""
			if i < len(row) {
				cell = row[i]
			}
			wrappedCells[i] = wrapMarkdownTableCell(cell, widths[i])
			rowHeight = max(rowHeight, len(wrappedCells[i]))
		}
		for lineIndex := range rowHeight {
			cells := make([]string, columnCount)
			for i := range columnCount {
				cellLine := ""
				if lineIndex < len(wrappedCells[i]) {
					cellLine = wrappedCells[i][lineIndex]
				}
				cells[i] = padPlainLine(cellLine, widths[i])
			}
			line := strings.Join(cells, chatTableBorderStyle.Render(" | "))
			if rowIndex == 0 {
				line = chatHeaderStyle.Render(stripANSIForWidth(line))
			}
			rendered = append(rendered, line)
		}
	}
	return rendered, consumed
}

func markdownTableColumnWidths(naturalWidths []int, width int) []int {
	if len(naturalWidths) == 0 {
		return nil
	}
	separatorWidth := max(0, len(naturalWidths)-1) * lipglossWidth(" | ")
	available := max(1, width-separatorWidth)
	widths := make([]int, len(naturalWidths))
	minWidths := make([]int, len(naturalWidths))
	for i, natural := range naturalWidths {
		widths[i] = max(1, natural)
		minWidth := min(widths[i], 12)
		if i == 0 {
			minWidth = min(widths[i], 4)
		}
		minWidths[i] = max(1, minWidth)
	}

	for sumInts(widths) > available {
		index := widestShrinkableColumn(widths, minWidths)
		if index < 0 {
			break
		}
		widths[index]--
	}
	for sumInts(widths) > available {
		index := widestColumn(widths)
		if index < 0 || widths[index] <= 1 {
			break
		}
		widths[index]--
	}
	return widths
}

func widestShrinkableColumn(widths, minWidths []int) int {
	index := -1
	for i, width := range widths {
		if width <= minWidths[i] {
			continue
		}
		if index < 0 || width > widths[index] {
			index = i
		}
	}
	return index
}

func widestColumn(widths []int) int {
	index := -1
	for i, width := range widths {
		if index < 0 || width > widths[index] {
			index = i
		}
	}
	return index
}

func sumInts(values []int) int {
	sum := 0
	for _, value := range values {
		sum += value
	}
	return sum
}

func wrapMarkdownTableCell(cell string, width int) []string {
	lines := wrapInlineRunes(parseMarkdownInline(cell), max(1, width), false)
	if len(lines) == 0 {
		return []string{""}
	}
	return lines
}

func markdownInlineWidth(cell string) int {
	return ansi.StringWidth(markdownText(parseMarkdownInline(cell)))
}

func looksLikeMarkdownTableRow(line string) bool {
	line = strings.TrimSpace(line)
	return strings.Contains(line, "|") && strings.Count(line, "|") >= 1
}

func isMarkdownTableSeparator(line string) bool {
	cells := parseMarkdownTableRow(line)
	if len(cells) == 0 {
		return false
	}
	for _, cell := range cells {
		cell = strings.TrimSpace(cell)
		cell = strings.TrimPrefix(cell, ":")
		cell = strings.TrimSuffix(cell, ":")
		if cell == "" || strings.Trim(cell, "-") != "" {
			return false
		}
	}
	return true
}

func parseMarkdownTableRow(line string) []string {
	line = strings.TrimSpace(line)
	line = strings.TrimPrefix(line, "|")
	line = strings.TrimSuffix(line, "|")
	raw := strings.Split(line, "|")
	cells := make([]string, 0, len(raw))
	for _, cell := range raw {
		cells = append(cells, strings.TrimSpace(cell))
	}
	return cells
}

func padPlainLine(line string, width int) string {
	if extra := width - lipglossWidth(line); extra > 0 {
		return line + strings.Repeat(" ", extra)
	}
	return line
}

func stripANSIForWidth(line string) string {
	return stripChatANSI(line)
}

func lipglossWidth(line string) int {
	return lipgloss.Width(line)
}
