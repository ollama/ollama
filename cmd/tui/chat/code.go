package chat

import (
	"slices"
	"strings"

	"github.com/alecthomas/chroma/v2"
	"github.com/alecthomas/chroma/v2/formatters"
	"github.com/alecthomas/chroma/v2/lexers"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/cmd/tui"
)

var (
	darkCode  = codeStyle(true, "ollama-dark")
	lightCode = codeStyle(false, "ollama-light")

	// Diffs are drawn again on every resize and toggle, and in every frame of a
	// question.
	codeCache = make(map[[2]string][]string)
)

// Names stay plain. Blue is for code in a sentence.
func codeStyle(dark bool, name string) *chroma.Style {
	c := []string{"#6532e0", "#077f3a", "#ad5200", "#626262", "#d11f2a"}
	if dark {
		c = []string{"#b39dff", "#4fdd8f", "#ffb565", "#989898", "#ff8085"}
	}
	return chroma.MustNewStyle(name, chroma.StyleEntries{
		chroma.Keyword: c[0], chroma.LiteralString: c[1], chroma.LiteralNumber: c[2],
		chroma.Comment: "italic " + c[3], chroma.Punctuation: "",
		chroma.GenericInserted: c[1], chroma.GenericDeleted: c[4],
	})
}

// colorCode colors source by its language, or by the name of the file it's from.
// It only ever adds color: the text on screen is what will be written or run.
func colorCode(language, source string) (string, bool) {
	if language == "" || source == "" || lipgloss.ColorProfile() == termenv.Ascii {
		return source, false
	}
	lexer := lexers.Get(language)
	if lexer == nil {
		return source, false
	}
	tokens, err := chroma.Tokenise(chroma.Coalesce(lexer), nil, source)
	if err != nil {
		return source, false
	}
	style := lightCode
	if lipgloss.HasDarkBackground() {
		style = darkCode
	}
	var out strings.Builder
	if err := formatters.Get(markdownCodeFormatter()).Format(&out, style, chroma.Literator(tokens...)); err != nil {
		return source, false
	}
	colored := strings.TrimSuffix(out.String(), "\n")
	if ansi.Strip(colored) != strings.TrimSuffix(source, "\n") {
		return source, false
	}
	return colored, true
}

// colorLines colors whole lines of a file, so a comment or a string that spans
// some of them keeps its color.
func colorLines(path string, lines []string) []string {
	if len(lines) == 0 { // Joined, that's the same as one empty line.
		return nil
	}
	source := strings.Join(lines, "\n") + "\n"
	key := [2]string{path, source}
	if colored, ok := codeCache[key]; ok {
		return colored
	}
	out := colorRows(path[strings.LastIndexAny(path, `/\`)+1:], lines)
	if len(codeCache) >= 256 {
		clear(codeCache)
	}
	codeCache[key] = out
	return out
}

// colorRows colors lines of code, or returns them as they are.
func colorRows(language string, lines []string) []string {
	if colored, ok := colorCode(language, strings.Join(lines, "\n")+"\n"); ok {
		if rows := wrapHighlightedMarkdownCode(colored, wholeLines); len(rows) == len(lines) {
			return rows
		}
	}
	return lines
}

// codeText is code that's still being written. Each line is colored when it ends.
type codeText struct {
	fence, language, style string // fence is the line it started with
	lines, colored         []string
}

func newCodeText(fence string) *codeText {
	return &codeText{fence: strings.Clone(fence), language: markdownCodeFenceLanguage(strings.TrimSpace(fence))}
}

func (c *codeText) add(line string) {
	c.lines = append(c.lines, strings.ReplaceAll(tui.TerminalText(strings.TrimRight(line, "\r")), "\t", "    "))
}

// color colors the new lines. It reports whether that changed older ones: only
// the end of a comment tells that the lines before it are part of it.
func (c *codeText) color() (changed bool) {
	const lookBack = 200 // enough to know what a new line is part of
	if style := markdownCodeStyle(); style != c.style {
		c.style, c.colored = style, nil
	}
	old := len(c.colored)
	if old == len(c.lines) {
		return false
	}
	start := max(0, old-lookBack)
	rows := colorRows(c.language, c.lines[start:])
	for i := old - 1; i >= start; i-- {
		if row := rows[i-start]; row != c.colored[i] {
			c.colored[i], changed = strings.Clone(row), true
		} else if strings.TrimSpace(row) != "" {
			break
		}
	}
	for _, row := range rows[old-start:] { // Each would keep all the others.
		c.colored = append(c.colored, strings.Clone(row))
	}
	return changed
}

// rows are lines of the code. Their places are line numbers.
func (c *codeText) rows(from, to int) (rows []rowAt) {
	c.color()
	for i := from; i < to; i++ {
		rows = append(rows, rowAt{text: c.colored[i], end: i + 1})
	}
	return rows
}

// liveCode keeps the colors of code inside a part of an answer that is laid out
// again in every frame, such as a list item.
type liveCode struct {
	blocks map[markdownCodeBlockCacheKey]string // finished
	open   codeText
}

func (c *liveCode) color(language string, lines []string) []string {
	if n := len(c.open.lines); language != c.open.language || len(lines) < n || !slices.Equal(c.open.lines, lines[:n]) {
		c.open = codeText{language: language}
	}
	c.open.lines = lines
	c.open.color()
	return c.open.colored
}
