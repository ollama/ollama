package chat

import (
	"fmt"
	"maps"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func sampleAnswer(r *rand.Rand, bars bool) string {
	words := func(n int) string {
		all := []string{"the", "answer", "**keeps**", "its", "`place`", "while", "_more_", "arrives", "日本語", "👍", "[here](https://ollama.com)", "a*b", "1.5", "今天的天气很好，我们一起去公园散步吧。"}
		var out []string
		for range 1 + r.Intn(n) {
			out = append(out, all[r.Intn(len(all))])
		}
		return strings.Join(out, " ")
	}
	var b strings.Builder
	for range 1 + r.Intn(7) {
		switch r.Intn(10) {
		case 0:
			b.WriteString([]string{"## ", "### "}[r.Intn(2)] + words(5) + "\n")
		case 9:
			b.WriteString([]string{"---", "***", "- - -"}[r.Intn(3)] + "\n")
		case 1, 2:
			mark := []string{"-", "*", "1."}[r.Intn(3)]
			for i := range 1 + r.Intn(5) {
				if mark == "1." {
					fmt.Fprintf(&b, "%d. %s\n", i+1, words(18))
				} else {
					b.WriteString(mark + " " + words(18) + "\n")
				}
				switch r.Intn(7) {
				case 0:
					b.WriteString("   - " + words(6) + "\n   - " + words(6) + "\n")
				case 1:
					b.WriteString("\n   " + words(12) + "\n")
					if r.Intn(3) == 0 {
						b.WriteString("   " + words(12) + "\n")
					}
					b.WriteString("\n")
				case 2:
					b.WriteString("   ```sh\n   echo " + words(3) + "\n\n   ls\n   ```\n")
				case 3:
					b.WriteString("\n")
				case 4:
					b.WriteString("   | " + words(3) + " | b |\n   |---|---|\n   | " + words(9) + " | " + words(3) + " |\n")
				}
			}
		case 3, 4:
			b.WriteString("```" + []string{"go", "", "python"}[r.Intn(3)] + "\n")
			for range r.Intn(6) {
				b.WriteString([]string{"func main() {", "\treturn nil // " + words(3), "", "x = \"text\" # note", "}", "- not a list"}[r.Intn(6)] + "\n")
			}
			b.WriteString("end()\n```\n")
		case 5:
			if bars || r.Intn(3) > 0 {
				b.WriteString("| Name | " + words(3) + " |\n|---|:-:|\n")
			} else {
				b.WriteString("Name | " + words(3) + "\n---|:-:\n")
			}
			for range r.Intn(6) {
				if bars || r.Intn(3) > 0 {
					b.WriteString("| " + words(3) + " | " + words(9) + " |\n")
				} else {
					b.WriteString(words(3) + " | " + words(9) + "\n")
				}
			}
		case 6:
			b.WriteString("> " + words(12) + "\n" + []string{
				"> " + words(4) + "\n",
				">\n> - " + words(12) + "\n> - " + words(4) + "\n",
				"> 1. " + words(4) + "\n>\n> " + words(12) + "\n",
				"> | " + words(3) + " | b |\n> |---|---|\n> | " + words(9) + " | " + words(3) + " |\n",
				"> ```go\n> return nil // " + words(3) + "\n> ```\n> " + words(4) + "\n",
			}[r.Intn(5)])
		default:
			b.WriteString(words([]int{40, 40, 40, 300}[r.Intn(4)]) + "\n")
			if r.Intn(4) == 0 {
				b.WriteString(words(9) + "\n")
			}
		}
		if r.Intn(4) > 0 {
			b.WriteString("\n")
		}
	}
	return b.String()
}

// gaps is the rows with no gap over two rows high.
func gaps(rows []string) string {
	var out []string
	for _, row := range rows {
		row = strings.TrimRight(row, " ")
		if stripChatANSI(row) == "" {
			if n := len(out); n > 1 && out[n-1] == "" && out[n-2] == "" {
				continue
			}
			row = ""
		}
		out = append(out, row)
	}
	return strings.Trim(strings.Join(out, "\n"), "\n")
}

// The scrollback, the reader and a reloaded chat must agree, even when
// a token splits a UTF-8 character.
func TestStreamedAnswerMatchesWholeAnswer(t *testing.T) {
	inColor(t)
	for seed := range int64(6) {
		r := rand.New(rand.NewSource(seed))
		answer := sampleAnswer(r, false)
		width, wrap := 40+r.Intn(60), seed%3 != 0
		m := answering(t, width, 30, wrap)
		for at := 0; at < len(answer); {
			to := min(len(answer), at+1+r.Intn(9))
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[at:to]}}, m.state)
			at = to
			m.frame()
		}
		m.transcript.flush(m.state)
		m.transcript.print()
		got := gaps(m.transcript.all(m.layout))
		var printed []string
		for _, b := range m.transcript.blocks {
			for _, row := range b.printed {
				printed = append(printed, wrapHighlightedMarkdownCode(row, m.layout.width)...)
			}
		}
		if printed := gaps(printed); printed != got {
			a, b := strings.Split(printed, "\n"), strings.Split(got, "\n")
			at := firstDifference(a, b)
			t.Fatalf("seed %d: printed row %d:\n%s\n\nwant:\n%s\n\nfrom %q", seed, at, around(a, at), around(b, at), answer)
		}

		whole := chatModel{layout: m.layout, state: m.state}
		whole.transcript.size = m.layout
		whole.loadTranscript([]api.Message{{Role: "assistant", Content: answer}})
		if want := gaps(whole.transcript.all(m.layout)); got != want {
			a, b := strings.Split(got, "\n"), strings.Split(want, "\n")
			at := firstDifference(a, b)
			t.Fatalf("seed %d, width %d, wrap %v, row %d:\n%s\n\nwant:\n%s\n\nfrom %q", seed, width, wrap, at, around(a, at), around(b, at), answer)
		}
	}
}

// Every row knows where it ends in the source, so what's left of a block when its top
// scrolled away is laid out from there.
func TestRowsKnowWhereTheyEnd(t *testing.T) {
	profile := lipgloss.ColorProfile()
	defer lipgloss.SetColorProfile(profile)
	for _, text := range []string{
		"A **long sentence** with a link [here](https://ollama.com) and 日本語\n\nNext.",
		"- one\n  - two\n  - three\n\n> a long quotation\n> on two lines\n",
		"| Name | Size |\n|---|---|\n| apple | 1 |\n| lime | 22 |\n\nThen some text.",
		"```go\n// a long comment going past the right edge\nreturn nil\n```\n\nDone.",
	} {
		for width, color := range map[int]termenv.Profile{12: termenv.TrueColor, 40: termenv.Ascii} {
			lipgloss.SetColorProfile(color)
			for name, b := range map[string]block{
				"answer":  answerBlock(text, true),
				"plain":   plain(text),
				"message": userBlock(text),
			} {
				all, last := b.lay(width, 0), 0
				for i, row := range all {
					if row.end == ahead || row.end == last || i == len(all)-1 {
						continue
					}
					if row.end < last {
						t.Fatalf("%s goes back from %d to %d in %q", name, last, row.end, text)
					}
					if last = row.end; row.end == all[len(all)-1].end {
						break
					}
					b.from = row.end
					want := trimEmpty(between(all, row.end, math.MaxInt))
					if got := trimEmpty(b.lay(width, b.from)); !slices.Equal(rowTexts(got), rowTexts(want)) {
						t.Fatalf("width %d: %s after row %d of %d in %q:\n%q\n\nwant:\n%q", width, name, i, len(all), text, rowTexts(got), rowTexts(want))
					}
				}
			}
		}
	}
}

// Cross the paragraph split while streaming mixed styles, wide characters, and text that has no
// spaces, such as Chinese.
func TestLongParagraph(t *testing.T) {
	for _, part := range []string{
		"The **answer keeps** its `place` while _more_ arrives 日本語 👍 [here](https://ollama.com). ",
		"今天的天气很好我们一起去公园散步吧。",
	} {
		m := answering(t, 60, 12, true)
		text := strings.TrimSpace(strings.Repeat(part, 9000/len(part)))
		stream(m, text, 37, func(sofar string) {
			if live := len(m.transcript.live.lines); live > 6 {
				t.Fatalf("%d live rows after %d bytes", live, len(sofar))
			}
			if kept := len(m.transcript.live.answer.text); kept > 6<<10 {
				t.Fatalf("%d bytes are laid out again", kept)
			}
		})
		m.transcript.flush(m.state)
		m.transcript.print()
		got := m.transcript.there(false)
		want := strings.Split(renderAnswer(text, m.layout.text(), true), "\n")
		if got = got[1:]; !slices.Equal(got, want) {
			at := firstDifference(got, want)
			t.Fatalf("row %d:\n%s\n\nwant:\n%s", at, around(got, at), around(want, at))
		}
	}
}

func TestLiveTableFollowsTheTheme(t *testing.T) {
	profile, dark := lipgloss.ColorProfile(), lipgloss.HasDarkBackground()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer func() { lipgloss.SetColorProfile(profile); lipgloss.SetHasDarkBackground(dark) }()
	rows := func(dark bool) []string {
		lipgloss.SetHasDarkBackground(dark)
		m := answering(t, 60, 30, true)
		for _, text := range []string{"| `a` | b |\n|---|---|\n| `c` | d |\n", "| `e` | f |\n"} {
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: text}}, m.state)
			m.frame()
			lipgloss.SetHasDarkBackground(false)
			m.transcript.recolor()
		}
		return m.transcript.live.lines
	}
	if got, want := rows(true), rows(false); !slices.Equal(got, want) {
		t.Fatalf("kept the old colors: %q, want %q", got, want)
	}
}

// stream feeds text a few letters at a time and calls check after each frame.
func stream(m *chatModel, text string, step int, check func(sofar string)) {
	for at := 0; at < len(text); {
		to := min(len(text), at+step)
		for to < len(text) && !utf8.RuneStart(text[to]) {
			to++
		}
		m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: text[at:to]}}, m.state)
		at = to
		m.frame()
		check(text[:at])
	}
}

// all is the whole conversation, as the reader has it.
func (m *transcript) all(l layout) (rows []string) {
	for _, b := range m.blocks {
		rows = appendWhole(rows, b, l)
	}
	return rows
}

func answering(t *testing.T, width, height int, wrap bool) *chatModel {
	m := &chatModel{layout: newLayout(width, height), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: wrap}}}
	m.transcript.size = m.layout
	return m
}

// shown is everything printed and live.
func (m *transcript) shown() string {
	var rows []string
	for _, b := range m.blocks {
		rows = append(rows, b.printed...)
	}
	rows = append(append(rows, m.aboveLive()...), m.live.lines...)
	return strings.Trim(stripChatANSI(strings.Join(rows, "\n")), "\n")
}

// A window that gets taller shows more of what's still being written.
func TestTallerWindowShowsMore(t *testing.T) {
	var text strings.Builder
	for i := range 200 {
		fmt.Fprintf(&text, "item%03d ", i)
	}
	for name, before := range map[string]string{"text": "", "table": "| a |\n|---|\n"} {
		source := text.String()
		if before != "" {
			source = before + "| " + strings.Join(strings.Fields(source), " |\n| ") + " |\n"
		}
		m := answering(t, 80, 10, true)
		stream(m, source, 50, func(string) {})
		m.update(tea.WindowSizeMsg{Width: 80, Height: 600})
		m.frame()
		if got := strings.Count(m.transcript.shown(), "item"); got != 200 {
			t.Errorf("%s: %d of 200 items are there", name, got)
		}
	}
}

// A table that's taller than the window comes in row by row, and its columns stay in line.
func TestLongTable(t *testing.T) {
	w := session{app: "kitty", width: 80, height: 14}.open(t)
	w.write("| number | words |\n|---|---|\n")
	for i := range 30 {
		w.write(fmt.Sprintf("| q%03d | %s|\n", i, strings.Repeat("word ", 1+i%9)))
		w.settle()
		if text := strings.Join(w.term.text(), "\n"); !strings.Contains(text, fmt.Sprintf("q%03d", i)) {
			t.Fatalf("row %d doesn't show:\n%s", i, text)
		}
	}
	w.write("\nDone.")
	if wrong := w.end(); wrong != "" {
		t.Fatal(wrong)
	}
	widths := map[int]bool{}
	for _, row := range w.term.text() {
		if strings.ContainsAny(row, "│┼┬┴") {
			widths[ansi.StringWidth(row)] = true
		}
	}
	if len(widths) != 1 {
		t.Fatalf("the rows are %v wide:\n%s", slices.Collect(maps.Keys(widths)), strings.Join(w.term.text(), "\n"))
	}
}

// Where a table's rows are cut into tokens doesn't matter, nor whether its rows
// start with a bar.
func TestTablesFromTokens(t *testing.T) {
	for _, table := range []string{
		"| Name | Size |\n|---|---|\nred | 1\ngreen | 22\nblue | 3\n",
		"Name | Size\n---|---\nred | 1\ngreen | 22\n",
		"Name | Size\n---|---\n| red | 1 |\ngreen | 22\n",
	} {
		for _, after := range []string{"", "Then some text\n", "\nThen some text\n"} {
			for _, step := range []int{1, 3, 8, 200} {
				source := "Here:\n\n" + table + after
				m := answering(t, 60, 40, true)
				stream(m, source, step, func(sofar string) {
					if !strings.Contains(source[len(sofar):], "|") && strings.HasSuffix(sofar, "Then some") && !strings.Contains(m.transcript.shown(), "Then some") {
						t.Fatalf("step %d: text after the table isn't there:\n%s", step, m.transcript.shown())
					}
				})
				m.transcript.flush(m.state)
				m.transcript.print()
				want := strings.Trim(stripChatANSI(renderAnswer(source, 57, true)), "\n")
				if got := m.transcript.shown(); got != want {
					t.Fatalf("step %d, %q:\n%s\n\nwant:\n%s", step, source, got, want)
				}
			}
		}
	}
}

func TestWindowsLineEndings(t *testing.T) {
	for _, wrap := range []bool{true, false} {
		for _, step := range []int{1, 2, 5, 100} {
			m := answering(t, 60, 40, wrap)
			stream(m, "apples\r\npears\r\n\r\nplums\r\n", step, func(sofar string) {
				if got := m.transcript.shown(); strings.ContainsAny(got, "\r�") {
					t.Fatalf("wrap %v, step %d, after %q: %q", wrap, step, sofar, got)
				}
			})
			m.transcript.flush(m.state)
			m.transcript.print()
			if got := m.transcript.shown(); got != "apples\npears\n\nplums" {
				t.Fatalf("wrap %v, step %d: %q", wrap, step, got)
			}
		}
	}
	m := answering(t, 60, 40, true)
	m.transcript.thinking = true
	for _, text := range []string{"one\r", "\ntwo\r\n", "three\r\nfour"} {
		m.transcript.event(agent.Event{Payload: &agent.ThinkingDelta{Thinking: text}}, m.state)
		m.frame()
	}
	if got := m.transcript.shown(); got != "one\ntwo\nthree\nfour" {
		t.Fatalf("thinking: %q", got)
	}
}

func TestCodeWaitsForNewlineOrEnd(t *testing.T) {
	for _, source := range []string{
		"```\r\nfirst\r\nsecond",
		"- example\n  ```\n  first\n  second",
		"> ```\n> first\n> second",
	} {
		m := answering(t, 60, 24, true)
		stream(m, source, 1, func(string) {})
		if got := m.transcript.shown(); !strings.HasSuffix(got, "first") {
			t.Errorf("streaming %q: %q", source, got)
		}
		m.transcript.flush(m.state)
		m.frame()
		if got := m.transcript.shown(); strings.Count(got, "first") != 1 || strings.Count(got, "second") != 1 {
			t.Errorf("finished %q: %q", source, got)
		}
	}
}

// Code can start with word wrap on and end without it, or the other way around. What
// follows is text again.
func TestWordWrapChangesInCode(t *testing.T) {
	for _, first := range []bool{true, false} {
		m := answering(t, 60, 40, first)
		seen := func(string) {}
		stream(m, "```go\none()\n", 3, seen)
		m.state.WordWrap = !first
		stream(m, "two()\n", 3, seen)
		if first {
			stream(m, "```\n", 3, seen)
			m.state.WordWrap = true
			stream(m, "\nThen **text**.\n", 3, seen)
		} else {
			stream(m, "```\n\nThen **text**.\n", 3, seen)
		}
		m.transcript.flush(m.state)
		m.transcript.print()
		want := map[bool]string{true: "    one()\ntwo()\n```\n\nThen text.", false: "```go\none()\n    two()\n\nThen text."}[first]
		if got := m.transcript.shown(); strings.TrimSpace(got) != strings.TrimSpace(want) {
			t.Errorf("wrap first %v: %q, want %q", first, got, want)
		}
	}
}

// A longer fence is for code that has fences of its own, such as a README.
func TestCodeWithCodeInIt(t *testing.T) {
	const start, end = "````md\n# Setup\n\n```sh\nnpm install\n", "```\n\nThen **start** it.\n````\n\n**Done**."
	for _, tc := range []struct {
		first            bool // word wrap at the start
		start, end, want string
	}{
		{true, start, end, "    # Setup\n\n    ```sh\n    npm install\n    ```\n\n    Then **start** it.\n\nDone."},
		{false, start, end, "````md\n# Setup\n\n```sh\nnpm install\n    ```\n\n    Then **start** it.\n\nDone."},
		{true, "- a\n  ````\n  ```\n  ls\n", "  ```\n  ````\n- b", "• a\n\n      ```\n      ls\n      ```\n\n• b"},
		{true, "```md\n```sh\nls\n", "```\n\nb", "    ```sh\n    ls\n\nb"},
	} {
		m := answering(t, 60, 40, tc.first)
		stream(m, tc.start, 3, func(string) {})
		m.state.WordWrap = true
		stream(m, tc.end, 3, func(string) {})
		m.transcript.flush(m.state)
		m.transcript.print()
		if got := strings.TrimSpace(m.transcript.shown()); got != strings.TrimSpace(tc.want) {
			t.Errorf("wrap first %v:\n%s\n\nwant:\n%s", tc.first, got, tc.want)
		}
	}
}

// Drawing again only copies what's above once.
func TestLongConversationStaysCheap(t *testing.T) {
	m := answering(t, 80, 24, true)
	for range 1000 {
		m.transcript.printBlock("A paragraph of it.")
	}
	m.transcript.print()
	if n := testing.AllocsPerRun(5, func() { m.transcript.above() }); n > 50 {
		t.Fatalf("%.0f copies of 1000 paragraphs", n)
	}
}

// The second item can still get more when the reply comes, so it goes under it.
func TestReplyInTheMiddleOfAList(t *testing.T) {
	m := answering(t, 40, 20, true)
	seen := func(string) {}
	stream(m, "- a\n- b\n", 9, seen)
	m.transcript.commandText("a reply")
	stream(m, "- c\n- d\n", 9, seen)
	m.transcript.flush(m.state)
	m.frame()
	if got, want := m.transcript.shown(), "• a\n\na reply\n\n• b\n• c\n• d"; got != want {
		t.Fatalf("got:\n%s\n\nwant:\n%s", got, want)
	}
}

// Four times as many lines in one update should need about four times as many allocations.
func TestLongAnswersStayCheap(t *testing.T) {
	inColor(t)
	for _, c := range []struct{ start, line string }{
		{"", "- A short item\n"},
		{"", "A paragraph.\n\n"},
		{"- First\n", "  more of the item\n"},
		{"```go\n", "\treturn nil // a comment\n"},
	} {
		cost := func(n int) float64 {
			text := c.start + strings.Repeat(c.line, n)
			return testing.AllocsPerRun(1, func() {
				m := transcript{size: newLayout(80, 24)}
				m.live.answer.add(text)
				m.commit(true)
				m.print()
				m.reflow()
			})
		}
		if short, long := cost(40), cost(160); long > 8*short {
			t.Errorf("%q: %.0f allocations for 40 lines, %.0f for 160", c.line, short, long)
		}
	}
}

// What's printed of a long item or quote isn't wrapped and colored again at every update.
func TestLongBlocksStayCheap(t *testing.T) {
	inColor(t)
	const lines = 400
	for name, c := range map[string]struct{ first, line string }{
		"one line of an item":   {"- Top ", "some **words** of it and `more` of them "},
		"lines of an item":      {"- Top\n", "  a line that **goes** on with the item\n"},
		"items of an item":      {"- Top\n", "  - A short item with **some** words of it\n"},
		"paragraphs of an item": {"- Top\n\n", "  A paragraph with **some** words of it.\n\n"},
		"lines of a quote":      {"> Top\n", "> A line of it with **some** words\n"},
		"a quote in a quote":    {"> > Top\n", "> > A line of it with **some** words\n"},
	} {
		m := answering(t, 80, 24, true)
		write := func(text string) {
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: text}}, m.state)
			m.frame()
			m.transcript.take()
		}
		write(c.first + strings.Repeat(c.line, lines) + strings.TrimRight(c.line, "\n"))
		if n := testing.AllocsPerRun(3, func() { write("more ") }); n > 9*lines {
			t.Errorf("%s: %.0f allocations for an update after %d lines", name, n, lines)
		}
	}
}

func TestLongAnswerKeepsLittle(t *testing.T) {
	for name, line := range map[string]string{
		"text": "A line of the answer.\n", "list": "- An item of the list\n", "loose list": "- An item\n\n",
		"numbers": "1. An item\n   - with another\n", "code": "\treturn nil\n",
	} {
		m := answering(t, 80, 24, true)
		if name == "code" {
			line = "```go\n" + strings.Repeat(line, 400)
		} else {
			line = strings.Repeat(line, 400)
		}
		for at := 0; at < len(line); at += 7 {
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: line[at:min(len(line), at+7)]}}, m.state)
			m.frame()
			m.transcript.take()
			if kept := len(m.transcript.live.answer.text); kept > 100 {
				t.Fatalf("%s: %d bytes are laid out again after %d", name, kept, at)
			}
		}
		if len(m.transcript.live.lines) > 4 {
			t.Errorf("%s: %d live rows", name, len(m.transcript.live.lines))
		}
	}
}
