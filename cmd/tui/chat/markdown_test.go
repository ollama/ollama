package chat

import (
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"
)

func renderMarkdownForView(text string, width int) string {
	return markdownRenderer{width: width}.render(text)
}

func TestMarkdownCodeColors(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	defer lipgloss.SetHasDarkBackground(lipgloss.HasDarkBackground())
	const source = "Run `go test` here.\n```sh\ngo test -run \"TestChat\" ./cmd && echo 'done'\n```\nNext"
	seen := map[string]bool{}
	for _, profile := range []termenv.Profile{termenv.TrueColor, termenv.ANSI256, termenv.Ascii} {
		lipgloss.SetColorProfile(profile)
		for _, dark := range []bool{false, true} {
			lipgloss.SetHasDarkBackground(dark)
			got := renderMarkdownForView(source, 80)
			if text := stripChatANSI(got); text != "Run go test here.\n\n    go test -run \"TestChat\" ./cmd && echo 'done'\n\nNext" {
				t.Errorf("%v dark=%v changed the text: %q", profile, dark, text)
			}
			if colored := got != stripChatANSI(got); colored == (profile == termenv.Ascii) || colored && seen[got] {
				t.Errorf("%v dark=%v: %q", profile, dark, got)
			}
			seen[got] = true
		}
	}
}

func TestShellScrollbackPreservesWhitespace(t *testing.T) {
	defer lipgloss.SetColorProfile(lipgloss.ColorProfile())
	lipgloss.SetColorProfile(termenv.TrueColor)
	const source = "```bash\n\tprintf 'first line\nx'\t# keep\ttabs\n\n```"
	got := (markdownRenderer{width: 15, scrollback: true}).render(source)
	if stripChatANSI(got) != "        printf 'first line\n    x'    # keep    tabs" {
		t.Fatalf("shell highlighting changed the copied command: %q", got)
	}
}

func TestRenderMarkdownKeepsLastWordWhenLineFits(t *testing.T) {
	const line = "Oak trees have deeply furrowed bark."
	if got := stripChatANSI(renderMarkdownForView(line, len(line))); got != line {
		t.Fatalf("unexpected wrap: %q", got)
	}
}

func TestProseWordWrap(t *testing.T) {
	for _, tc := range []struct {
		text, want string
	}{
		{"1234567890 next", "1234567890\nnext"},
		{"  indented   text", "  indented\n  text"},
		{"👩🏽‍💻 界界 **abc** next", "👩🏽‍💻 界界\nabc next"},
		{"abcde👩🏽‍💻界e\u0301f", "abcde👩🏽‍💻界\ne\u0301f"},
		{"# This heading", "This\nheading"},
	} {
		got := stripChatANSI(renderMarkdownForView(tc.text, 10))
		if got != tc.want {
			t.Errorf("%q wrapped to %q, want %q", tc.text, got, tc.want)
		}
	}
}

func TestScrollbackPreservesUnbrokenTokensAndInlineCode(t *testing.T) {
	const url = "https://example.com/very-long-path"
	const command = "go test -count=1 ./cmd/tui/chat"
	src := "See " + url + " and run `" + command + "`\n    " + command
	want := "See\n" + url + "\nand run\n" + command + "\n    " + command
	if got := stripChatANSI((markdownRenderer{width: 20, scrollback: true}).render(src)); got != want {
		t.Fatalf("scrollback = %q, want %q", got, want)
	}
}

func TestBoldMarks(t *testing.T) {
	inColor(t)
	for _, tc := range []struct{ text, want string }{
		{"**bold** and __bold__", "<bold> and <bold>"},
		{"**Note:**text", "<Note:>text"},
		{"**some **nested** text** here", "<some nested text> here"},

		// math and code
		{"sqrt(x ** 2 + y ** 2)", "sqrt(x ** 2 + y ** 2)"},
		{"2**10 and 3**2", "2**10 and 3**2"},
		{"sin(x)**2 + cos(x)**2 = 1", "sin(x)**2 + cos(x)**2 = 1"},
		{"長さ**2 + 幅**2", "長さ**2 + 幅**2"},
		{"**x ** 2 = 4** or not", "<x ** 2 = 4> or not"},
		{"f(**kwargs) calls g(**kwargs)", "f(**kwargs) calls g(**kwargs)"},
		{"f(*args, **kwargs) or g(*args, **kwargs)", "f(*args, **kwargs) or g(*args, **kwargs)"},
		{"{**defaults, **overrides} is a **new** dict", "{**defaults, **overrides} is a <new> dict"},
		{"char **argv, char **envp", "char **argv, char **envp"},
		{"f(**a) and g(**b). A **word** (or **two**)", "f(**a) and g(**b). A <word> (or <two>)"},
		{"Save (-**75%)**. (**Cmd+[** or **Cmd+]** on macOS)", "Save (-<75%)>. (<Cmd+[> or <Cmd+]> on macOS)"},
		{"**some **nested**** text", "<some nested> text"},
		{"**/*.ts and **/*.js", "**/*.ts and **/*.js"},
		{"a **** b", "a **** b"},

		// words without spaces between them
		{"这是**重要**的内容", "这是<重要>的内容"},
		{"使用API**接口**调用，共**3**个", "使用API<接口>调用，共<3>个"},
		{"他说**“你好”**然后离开", "他说<“你好”>然后离开"},
		{"看https://ollama.com，然后**运行**它", "看https://ollama.com，然后<运行>它"},
		{"https://example.com/路径**v1**/文件", "https://example.com/路径**v1**/文件"},
		{"これは**重要**です。", "これは<重要>です。"},
		{"한국어로**굵게**쓰기", "한국어로<굵게>쓰기"},
		{"中__文__字", "中__文__字"},
	} {
		want := regexp.MustCompile("<(.*?)>").ReplaceAllStringFunc(tc.want, func(text string) string {
			return bold.Render(strings.Trim(text, "<>"))
		})
		if got := renderAnswer(tc.text, 80, true); got != want {
			t.Errorf("%q: got %q, want %q", tc.text, got, want)
		}
	}
	for text, want := range map[string]string{
		"***both***": "both",
		// Code comes first, so marks in it don't count.
		"**`**kwargs`**: the **`a ** b` rest**": "**kwargs: the a ** b rest",
	} {
		if got := stripChatANSI(renderAnswer(text, 80, true)); got != want {
			t.Errorf("%q: got %q, want %q", text, got, want)
		}
	}
	// The address of a link doesn't go on after it.
	if got := stripChatANSI(renderAnswer("See [this](https://example.com)**.** Or", 80, true)); got != "See this. Or" {
		t.Errorf("after a link: %q", got)
	}
}

// Marks that aren't for bold text don't get others at the end of what's written so far.
func TestBoldMarksWhileStreaming(t *testing.T) {
	for text, want := range map[string]string{
		"Use `**kwargs` to pass": "Use **kwargs to pass",
		"x ** 2 + y":             "x ** 2 + y",
		"2**10 is 1024":          "2**10 is 1024",
		"some **bold words** of": "some bold words of",
		"see **this (one)** too": "see this (one) too",
		"这是**重要**的内容":            "这是重要的内容",
		"長さ**2 + 幅**2":           "長さ**2 + 幅**2",
		"f(x)**2 + g(x)**2":      "f(x)**2 + g(x)**2",
		"**bold **nested** text": "bold nested text",
	} {
		m := answering(t, 80, 24, true)
		stream(m, text, 1, func(sofar string) {
			if strings.HasSuffix(sofar, "*") {
				return // It can't know yet.
			}
			if got := strings.TrimRight(m.transcript.shown(), " "); !strings.HasPrefix(want, got) {
				t.Errorf("%q shows %q", sofar, got)
			}
		})
	}
}

// It's clear soon enough that marks in code aren't for bold text, so they don't hold back
// the rows of a long line until it ends.
func TestMarksInCodeDoNotHoldRows(t *testing.T) {
	for _, text := range []string{
		"f(**a) and g(**b).", "char **argv, char **envp.", "**/*.ts and **/*.js.", "長さ**2", "sin(x)**2",
	} {
		m := answering(t, 80, 24, true)
		stream(m, text+strings.Repeat(" some more words", 200), 16, func(string) { m.transcript.print() })
		printed := strings.TrimSpace(strings.Join(m.transcript.there(false), "\n"))
		if rows := strings.Count(printed, "\n"); !strings.HasPrefix(printed, text) || rows < 30 {
			t.Errorf("%q: %d rows are printed, from %.40q", text, rows, printed)
		}
	}
}

// A line is read once for all of its marks, not for each of them.
func TestManyBoldMarksStayCheap(t *testing.T) {
	for _, text := range []string{"f(**x) ", "char **x, ", "**a ", "a,**b", "長さ**2 ", "**a **b** "} {
		line, start := strings.Repeat(text, 50_000), time.Now()
		parseMarkdownInline(line, 0)
		if took := time.Since(start); took > 3*time.Second { // It takes milliseconds.
			t.Errorf("%q: %v", text, took)
		}
	}
}

func TestRenderMarkdownLinkStyling(t *testing.T) {
	rendered := renderMarkdownForView("See [the docs](https://example.com/docs) for more.", 80)
	plain := stripChatANSI(rendered)
	if !strings.Contains(plain, "the docs") {
		t.Fatalf("link text missing: %q", plain)
	}
	if strings.Contains(plain, "https://example.com/docs") {
		t.Fatalf("link target should not render inline: %q", plain)
	}
	if strings.Contains(plain, "[") || strings.Contains(plain, "]") {
		t.Fatalf("link delimiters should not render: %q", plain)
	}
	if !strings.Contains(rendered, chatLinkStyle.Render("the docs")) {
		t.Fatalf("link text should use link style: %q", rendered)
	}
}

func TestRenderMarkdownLinkWithInlineCodeInText(t *testing.T) {
	rendered := renderMarkdownForView("Run [use `make` to build](https://example.com) now.", 80)
	plain := stripChatANSI(rendered)
	// Link text is rendered verbatim (inline code inside link text is plain).
	if !strings.Contains(plain, "use `make` to build") {
		t.Fatalf("link text content lost: %q", plain)
	}
	if !strings.Contains(rendered, chatLinkStyle.Render("use `make` to build")) {
		t.Fatalf("link text should be styled: %q", rendered)
	}
}

func TestRenderMarkdownImageRendersAlt(t *testing.T) {
	rendered := renderMarkdownForView("Diagram: ![architecture](./diagram.png) end.", 80)
	plain := stripChatANSI(rendered)
	if !strings.Contains(plain, "architecture") {
		t.Fatalf("image alt text missing: %q", plain)
	}
	if strings.Contains(plain, "diagram.png") {
		t.Fatalf("image src should not render: %q", plain)
	}
	if !strings.Contains(rendered, chatImageStyle.Render("architecture")) {
		t.Fatalf("image alt should use image style: %q", rendered)
	}
}

func TestRenderMarkdownUnorderedList(t *testing.T) {
	markdown := strings.Join([]string{
		"- first item",
		"- second item with **bold**",
		"- third `code` item",
	}, "\n")
	rendered := renderMarkdownForView(markdown, 80)
	plain := stripChatANSI(rendered)
	for _, want := range []string{"first item", "second item with bold", "third code item"} {
		if !strings.Contains(plain, want) {
			t.Fatalf("list item missing %q:\n%s", want, plain)
		}
	}
	if strings.Contains(plain, "- ") {
		t.Fatalf("list markers should not render as dashes: %s", plain)
	}
	if !strings.Contains(rendered, "•") {
		t.Fatalf("list should render bullets: %q", rendered)
	}
	if !strings.Contains(rendered, bold.Render("bold")) {
		t.Fatalf("inline bold in list should be styled: %q", rendered)
	}
	if !strings.Contains(rendered, chatInlineCodeStyle.Render("code")) {
		t.Fatalf("inline code in list should be styled: %q", rendered)
	}
}

func TestRenderMarkdownOrderedList(t *testing.T) {
	markdown := strings.Join([]string{
		"1. first",
		"2. second",
		"10. tenth",
	}, "\n")
	rendered := renderMarkdownForView(markdown, 80)
	plain := stripChatANSI(rendered)
	for _, want := range []string{"1. first", "2. second", "10. tenth"} {
		if !strings.Contains(plain, want) {
			t.Fatalf("ordered item missing %q:\n%s", want, plain)
		}
	}
}

func TestRenderMarkdownListWrapsLongItems(t *testing.T) {
	item := "- " + strings.Repeat("word ", 30)
	rendered := renderMarkdownForView(item, 40)
	for _, line := range strings.Split(rendered, "\n") {
		if got := lipgloss.Width(line); got > 40 {
			t.Fatalf("list line width = %d, want <= 40: %q", got, stripChatANSI(line))
		}
	}
	if !strings.Contains(rendered, "•") {
		t.Fatalf("wrapped list should still show a bullet: %q", rendered)
	}
}

func TestRenderMarkdownNestedList(t *testing.T) {
	markdown := strings.Join([]string{
		"- top",
		"  - nested one",
		"  - nested two",
		"- top again",
	}, "\n")
	rendered := renderMarkdownForView(markdown, 80)
	plain := stripChatANSI(rendered)
	for _, want := range []string{"top", "nested one", "nested two", "top again"} {
		if !strings.Contains(plain, want) {
			t.Fatalf("nested list item missing %q:\n%s", want, plain)
		}
	}
	if !strings.Contains(rendered, "•") || !strings.Contains(rendered, "◦") {
		t.Fatalf("nested list should cycle bullet glyphs: %q", rendered)
	}
}

func TestRenderMarkdownListWithContinuation(t *testing.T) {
	markdown := strings.Join([]string{
		"- item with a",
		"  continuation line",
		"- next item",
	}, "\n")
	rendered := renderMarkdownForView(markdown, 80)
	plain := stripChatANSI(rendered)
	if !strings.Contains(plain, "item with a") || !strings.Contains(plain, "continuation line") || !strings.Contains(plain, "next item") {
		t.Fatalf("list continuation lost:\n%s", plain)
	}
}

func TestRenderMarkdownNotListForDecimal(t *testing.T) {
	rendered := renderMarkdownForView("The value is 1.5 GHz and 3.14.", 80)
	plain := stripChatANSI(rendered)
	if strings.Contains(plain, "•") {
		t.Fatalf("decimal should not render as a list: %q", plain)
	}
	if !strings.Contains(plain, "1.5 GHz") || !strings.Contains(plain, "3.14") {
		t.Fatalf("prose lost: %q", plain)
	}
}

func TestRenderMarkdownBlockquote(t *testing.T) {
	markdown := strings.Join([]string{
		"> a quoted line",
		"> with **emphasis**",
	}, "\n")
	rendered := renderMarkdownForView(markdown, 80)
	plain := stripChatANSI(rendered)
	if !strings.Contains(plain, "a quoted line") || !strings.Contains(plain, "with emphasis") {
		t.Fatalf("blockquote content lost:\n%s", plain)
	}
	if !strings.Contains(plain, ">") && !strings.Contains(plain, "▎") {
		t.Fatalf("blockquote should render a marker: %q", rendered)
	}
	if strings.Contains(plain, "> a quoted line") {
		t.Fatalf("raw quote marker should be stripped: %q", plain)
	}
	if !strings.Contains(rendered, bold.Render("emphasis")) {
		t.Fatalf("blockquote inline style lost: %q", rendered)
	}
}

func TestRenderMarkdownNestedBlockquote(t *testing.T) {
	markdown := strings.Join([]string{
		"> outer",
		"> > inner",
	}, "\n")
	plain := stripChatANSI(renderMarkdownForView(markdown, 80))
	if !strings.Contains(plain, "outer") || !strings.Contains(plain, "inner") {
		t.Fatalf("nested blockquote content lost:\n%s", plain)
	}
}

func TestRenderMarkdownBlockquoteWithList(t *testing.T) {
	markdown := strings.Join([]string{
		"> - one",
		"> - two",
	}, "\n")
	plain := stripChatANSI(renderMarkdownForView(markdown, 80))
	if !strings.Contains(plain, "one") || !strings.Contains(plain, "two") {
		t.Fatalf("list inside blockquote lost:\n%s", plain)
	}
}

func TestRenderMarkdownThematicBreak(t *testing.T) {
	for _, hr := range []string{"---", "***", "___", "- - -", "* * *"} {
		markdown := "above\n" + hr + "\nbelow"
		plain := stripChatANSI(renderMarkdownForView(markdown, 40))
		if plain != "above\n\n\nbelow" {
			t.Fatalf("thematic break %q isn't two blank rows: %q", hr, plain)
		}
	}
}

func TestRenderMarkdownThematicBreakNotSetextOrDecimal(t *testing.T) {
	plain := stripChatANSI(renderMarkdownForView("1.5", 80))
	if strings.Contains(plain, "•") {
		t.Fatalf("1.5 rendered as list: %q", plain)
	}
}

func TestRenderMarkdownLinkRoundTripVisibleWidth(t *testing.T) {
	rendered := renderMarkdownForView("Click [here](https://example.com/a/very/long/path/that/should/not/show) please.", 120)
	for _, line := range strings.Split(rendered, "\n") {
		if got := lipgloss.Width(line); got > 120 {
			t.Fatalf("link line width = %d, want <= 120: %q", got, stripChatANSI(line))
		}
	}
}

func TestCodeIsColoredLineByLine(t *testing.T) {
	inColor(t)
	const source = "```go\n/* one\ntwo */\nfunc main() {\n\treturn 42\n}\n```\n"
	m := answering(t, 80, 24, true)
	stream(m, source, 1, func(sofar string) {
		if strings.HasSuffix(sofar, "return 42\n") {
			rows := m.transcript.there(false)
			if len(rows) == 0 || !strings.Contains(rows[len(rows)-1], "\x1b[") || !strings.Contains(m.transcript.shown(), "return 42") {
				t.Fatalf("expected a colored return statement, got %q", rows)
			}
		}
	})
	got := strings.Trim(strings.Join(m.transcript.there(false), "\n"), "\n")
	if want := renderAnswer(source, 78, true); got != want {
		t.Fatalf("the colors depend on how it came:\n%q\n%q", got, want)
	}
}

func TestNarrowTableWithoutDataKeepsHeaders(t *testing.T) {
	headers := []string{"Long header text", "Another long heading", "And a third", "Fourth", "Fifth"}
	table := "| " + strings.Join(headers, " | ") + " |\n|----|----|----|----|----|"
	got := stripChatANSI(renderMarkdownForView("Results\n\n"+table+"\n\nEnd of results.", 32))
	for _, header := range headers {
		if strings.Count(got, header) != 1 {
			t.Errorf("missing header %q:\n%s", header, got)
		}
	}
}
