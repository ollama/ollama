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
)

var (
	darkCode  = codeStyle(true, "ollama-dark")
	lightCode = codeStyle(false, "ollama-light")

	// Diffs are drawn again on every resize and toggle, and in every frame of a
	// question.
	codeCache = make(map[[2]string][]string)
)

func codeStyle(dark bool, name string) *chroma.Style {
	c := []string{"#6532e0", "#077f3a", "#ad5200", "#1a5ce0", "#626262", "#d11f2a"}
	if dark {
		c = []string{"#b39dff", "#4fdd8f", "#ffb565", "#7aa9ff", "#989898", "#ff8085"}
	}
	return chroma.MustNewStyle(name, chroma.StyleEntries{
		chroma.Keyword: c[0], chroma.LiteralString: c[1], chroma.LiteralNumber: c[2],
		chroma.NameFunction: c[3], chroma.NameBuiltin: c[3], chroma.NameTag: c[3],
		chroma.Comment: "italic " + c[4], chroma.Punctuation: "",
		chroma.GenericInserted: c[1], chroma.GenericDeleted: c[5],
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
	for i := range tokens[:max(0, len(tokens)-1)] {
		// Many languages don't tell a call from any other name.
		if t := &tokens[i]; (t.Type == chroma.Name || t.Type == chroma.NameOther) && strings.HasPrefix(tokens[i+1].Value, "(") {
			t.Type = chroma.NameFunction
		}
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
	source := strings.Join(lines, "\n") + "\n"
	key := [2]string{path, source}
	if colored, ok := codeCache[key]; ok {
		return colored
	}
	out := lines
	if colored, ok := colorCode(path[strings.LastIndexAny(path, `/\`)+1:], source); ok {
		if rows := wrapHighlightedMarkdownCode(colored, wholeLines); len(rows) == len(lines) {
			out = rows
		}
	}
	if len(codeCache) >= 256 {
		clear(codeCache)
	}
	codeCache[key] = out
	return out
}

// liveCode is the colored code of an answer as it's written.
type liveCode struct {
	blocks              map[markdownCodeBlockCacheKey]string // finished
	language, style     string
	source, coloredRows []string // whole lines of the one in progress
}

// color colors each line once, when it ends. It looks back far enough to know
// what a line is part of, but not over a whole long file each time.
func (c *liveCode) color(language string, lines []string) []string {
	const lookBack = 200
	style := markdownCodeStyle()
	if language != c.language || style != c.style || len(lines) < len(c.source) || !slices.Equal(c.source, lines[:len(c.source)]) {
		*c = liveCode{blocks: c.blocks, language: language, style: style}
	}
	if from := len(c.source); from < len(lines) {
		start := max(0, from-lookBack)
		rows := lines[start:]
		if colored, ok := colorCode(language, strings.Join(rows, "\n")+"\n"); ok {
			if split := wrapHighlightedMarkdownCode(colored, wholeLines); len(split) == len(rows) {
				rows = split
			}
		}
		c.source, c.coloredRows = slices.Clone(lines), append(c.coloredRows, rows[from-start:]...)
	}
	return c.coloredRows
}
