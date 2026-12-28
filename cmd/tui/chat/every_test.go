package chat

import (
	"flag"
	"fmt"
	"iter"
	"math"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/cmd/tui"
)

var more = flag.Int("more", 0, "how many more pieces TestEveryCut puts together")

// pieces are what the answers in TestEveryCut are made of. Those in one line can turn
// each other into something else.
var pieces = []struct {
	name string
	long int // how many are put together
	of   []string
}{
	{"lists", 3, []string{"- ", "a", "\n", "\n\n", "  ", "   ", "1.", "5", " ", "- b\n", "1. c\n", "-", "word word word"}},
	{"nested lists", 3, []string{"- a\n", "  - b\n", "    - c\n", "\n", "  p q\n", "  1.", "5", "  ", " x", "1. d\n", "   e", "t\n"}},
	{"tables", 3, []string{"| a | b |\n", "|---|---|\n", "| 1 | 2 |\n", "x | y\n", "---|---\n", "|", "-", "a", "\n", "- ", "> ", "  ", " "}},
	{"quotes", 3, []string{"> ", ">", "a", "\n", "- ", "1.", "5", " ", "b c\n", "\n\n", "| x |\n", "> |---|\n", "```"}},
	{"code", 3, []string{"```", "`", "go", "\n", "a b", "  ", "- a\n", "> ", " ", "```\n", "\n\n", "x\n"}},
	{"marks", 3, []string{"**", "*", "_", "`", "[", "](u)", "a", " ", "!", "word ", "日", "\n", "- "}},
	{"headings", 3, []string{"#", "## ", " ", "a\n", "b", "\n", "---", "-", "*", "- c\n", "---\n", "\n\n", "> q\n"}},
	{"long lines", 2, []string{strings.Repeat("some words ", 10), "**bold and `code` in it** ", " ", "\n", "|", "- ", "> ", "**", "`", "a", "---|---\n", "  ", "\n\n", "1."}},
	{"line endings", 3, []string{"\r\n", "\r", "\n", "- a", "b", "  ", "```", "| a |", "|---|", " "}},
	{"all of them", 2, []string{"- a\n", "  - b\n", "1. c\n", "\n", "text here\n", "  more\n", "```\n", "  ```\n", "code\n", "| a | b |\n", "|---|---|\n", "x | y\n", "---|---\n", "> q\n", "> - r\n", "> | a |\n", "> |---|\n", "# h\n", "---\n", "**", "`", "1.", "5 ", "日本", "   p\n", ">\n"}},
}

// TestEveryCut writes every short answer there is, letter by letter, and checks the
// rules in AGENTS.md at every letter. Run it with -more 2 after a change to how
// answers are laid out or printed.
func TestEveryCut(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.Ascii)
	defer lipgloss.SetColorProfile(profile)
	for _, set := range pieces {
		for _, columns := range []int{16, 60} {
			t.Run(fmt.Sprintf("%s, %d columns", set.name, columns), func(t *testing.T) {
				var wrong wrongs
				starts := make(chan [2]string)
				var working sync.WaitGroup
				for range runtime.GOMAXPROCS(0) {
					working.Go(func() {
						for start := range starts {
							c := cutter{pieces: set.of, columns: columns, wrong: &wrong}
							m := c.write(&transcript{size: newLayout(columns, 1000)}, "", start[0])
							c.all(c.write(m, start[0], start[1]), start[0]+start[1], set.long+*more-2)
						}
					})
				}
				for _, first := range set.of {
					for _, second := range set.of {
						starts <- [2]string{first, second}
					}
				}
				close(starts)
				working.Wait()
				wrong.report(t)
			})
		}
	}
}

// Each of these broke a rule once.
func TestAnswersThatWentWrong(t *testing.T) {
	for name, text := range map[string]string{
		"an empty line in an item":             "- a\n\n   1.5 x",
		"an item turns into a table":           "- x | y\n|",
		"a second item isn't a table":          "- \n- x | y\n|",
		"a quote turns into a table":           "> x | y\n---|---",
		"a table without a header":             "|\n---|---\n|",
		"a table without a header, in a list":  "- a\n  |\n  ---|---\nx | y",
		"a block of code with nothing in it":   "x\n```\n```\n-",
		"empty lines at the start of code":     "```\n\n\na\n```\nb",
		"a fence with a bar in it":             "> |---|\n``````| x |\n-",
		"a line ends a list":                   "- a\n---\n  - b\n1.",
		"a carriage return at the end":         "a\r",
		"half of a Windows line ending":        "a\r\nb\r\n\r\n- c\r\n",
		"a bar far into a line":                strings.Repeat("some words ", 12) + "| b\n---|---\n1 | 2",
		"a bar just near enough":               strings.Repeat("a", headerStart-1) + "| b\n---|---\n1 | 2",
		"a long line of marks":                 strings.Repeat("# ", 60) + "a",
		"a long line of dashes with a word":    strings.Repeat("- ", 60) + "a",
		"a mark closes in an item's next line": "- a\n  **" + strings.Repeat("some words ", 12) + "\n  b** c",
		"a long line in a quote in a list":     "- a\n  > " + strings.Repeat("some words ", 12) + "**b** c",
		"a link right after Chinese":           "看https://example.com/some/long/path/to/a/page/that/does/not/fit.md\nb",
	} {
		t.Run(name, func(t *testing.T) {
			for _, columns := range []int{16, 60} {
				var wrong wrongs
				c := cutter{columns: columns, wrong: &wrong}
				c.write(&transcript{size: newLayout(columns, 1000)}, "", text)
				wrong.report(t)
			}
		})
	}
}

// How answers look. The space between things is part of it.
func TestLooks(t *testing.T) {
	for text, want := range map[string]string{
		"a\n# b\nc":                           "a\n\n\nb\nc",
		"# a\n## b\nc":                        "a\n\nb\nc",
		"a\n---\nb":                           "a\n\n\nb",
		"---\na":                              "a",
		"a\nb\n\nc":                           "a\nb\n\nc",
		"- a\n  - b\n    - c\n1. d":           "• a\n  ◦ b\n    ▪ c\n1. d",
		"- a\n\n  p\n  q\n\n- b\n\nc":         "• a\n\n  p q\n\n• b\n\nc",
		"- a\n---\n- --":                      "• a",
		"- b\n- --":                           "• b\n• --",
		"a\n- b\nc":                           "a\n\n• b\nc",
		"- a\n\n\n- b\n1. c":                  "• a\n\n• b\n1. c",
		"> a\n> - b\n\nc":                     "▎ a\n▎ \n▎ • b\n\nc",
		"a\n```\nx\n\n  y\n```\nb":            "a\n\n  x\n\n    y\n\nb",
		"- a\n  ```\n  x\n  ```\n- b":         "• a\n\n    x\n\n• b",
		"| a | b |\n|---|--:|\n| 1 | 22 |\nc": "┌───┬────┐\n│ a │  b │\n├───┼────┤\n│ 1 │ 22 │\n└───┴────┘\n\nc",
		"a | b\n---|---\n1 | 2":               "┌───┬───┐\n│ a │ b │\n├───┼───┤\n│ 1 │ 2 │\n└───┴───┘",
		"- a\n  | b | c |\n  |---|---|\n  | 1 | 2 |\n- d": "• a\n\n  ┌───┬───┐\n  │ b │ c │\n  ├───┼───┤\n  │ 1 │ 2 │\n  └───┴───┘\n\n• d",
		"**b** _e_ `c` [t](u) ![i](u) a*b 2 * 3":          "b e c t i a*b 2 * 3",
		"- some words that go on for more than one row":   "• some words that go on\n  for more than one row",
		"> some words that go on for more than one row":   "▎ some words that go on\n▎ for more than one row",
	} {
		if got := renderAnswer(text, 24, true); got != want {
			t.Errorf("%q\n%s\n\nwant:\n%s", text, got, want)
		}
	}
}

// wrongs keeps the shortest answer that breaks each rule.
type wrongs struct {
	mu    sync.Mutex
	rules map[string][3]string
	count int
}

func (w *wrongs) add(rule, text string, got, want []string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.count++
	if was, ok := w.rules[rule]; ok && (len(was[0]) < len(text) || len(was[0]) == len(text) && was[0] <= text) {
		return
	}
	if w.rules == nil {
		w.rules = map[string][3]string{}
	}
	w.rules[rule] = [3]string{text, strings.Join(got, "\n"), strings.Join(want, "\n")}
}

func (w *wrongs) report(t *testing.T) {
	t.Helper()
	for rule, is := range w.rules {
		t.Errorf("%s: %q\n%s\n\nwant:\n%s\n\n(%d in all)", rule, is[0], is[1], is[2], w.count)
	}
}

type cutter struct {
	pieces  []string
	columns int
	wrong   *wrongs
}

// all goes on with an answer in every way there is.
func (c *cutter) all(m *transcript, text string, left int) {
	for _, piece := range c.pieces {
		if left > 0 {
			c.all(c.write(m, text, piece), text+piece, left-1)
		}
	}
}

// write goes on with a copy of an answer, and checks it at every letter.
func (c *cutter) write(m *transcript, before, piece string) *transcript {
	m = m.fork()
	wrap := State{Preferences: Preferences{WordWrap: true}}
	at, printed := 0, slices.Clone(m.there(false))
	for next := range piece + "." {
		if next == 0 {
			continue
		}
		m.live.answer.add(piece[at:next])
		at = next
		m.commit(true)
		m.print()
		m.reflow(wrap)
		text, now := before+piece[:next], m.there(false)
		if strings.HasPrefix(text, "```") && len(now) > 1 && strings.TrimSpace(now[1]) == "" {
			c.wrong.add("code starts with an empty row", text, now, nil)
		}
		if len(now) < len(printed) || !slices.Equal(now[:len(printed)], printed) {
			c.wrong.add("printed rows changed", text, now, printed)
		}
		printed = now
		c.look(text, m.there(true))

		end := m.fork()
		end.flush(wrap)
		end.print()
		if got, want := tidyRows(end.there(false)), c.whole(text, true); !slices.Equal(got, want) {
			c.wrong.add("the finished answer is different", text, got, want)
		}
	}
	return m
}

// fork copies a transcript, so both can go on with the same answer.
func (m *transcript) fork() *transcript {
	c := *m
	a := &c.live.answer
	a.all = strings.Builder{}
	a.all.WriteString(m.live.answer.all.String())
	a.lines, c.blocks = slices.Clone(a.lines), slices.Clone(c.blocks)
	if a.table != nil {
		table := *a.table
		table.natural, table.words = slices.Clone(table.natural), slices.Clone(table.words)
		a.table = &table
	}
	if a.code != nil {
		code := *a.code
		a.code = &code
	}
	if a.part != nil {
		part := *a.part
		for i := range c.blocks {
			if b := &c.blocks[i]; b.part == a.part {
				b.part, b.lay = &part, part.lay
			}
		}
		a.part = &part
	}
	return &c
}

// there is what's printed, or all that is on screen and above it.
func (m *transcript) there(live bool) (rows []string) {
	for _, b := range m.blocks {
		rows = append(rows, b.printed...)
	}
	if live {
		rows = append(append(rows, m.live.above()...), hang(m.live.lines)...)
	}
	return rows
}

func tidyRows(rows []string) []string {
	for i, row := range rows {
		rows[i] = strings.TrimRight(row, " ")
	}
	for len(rows) > 0 && rows[0] == "" {
		rows = rows[1:]
	}
	return trimBlank(rows)
}

// whole is an answer laid out at once.
func (c *cutter) whole(text string, printed bool) []string {
	width := newLayout(c.columns, 1000).width - gutter
	r := answerRenderer(width)
	r.scrollback = printed
	rows := rowTexts(r.lay(mdLines(strings.TrimRight(tui.TerminalText(text), "\n"))))
	if !printed {
		rows = strings.Split(ansi.Hardwrap(strings.Join(rows, "\n"), width, true), "\n")
	}
	return tidyRows(hang(rows))
}

// look checks that an answer looks as if this were all of it.
func (c *cutter) look(text string, got []string) {
	text = strings.TrimLeft(tui.TerminalText(strings.TrimSuffix(text, "\r")), "\n")
	got = tidyRows(got)
	looks := c.looks(text)
	long := !slices.Equal(c.whole(text, true), c.whole(text, false)) // Long words are only cut while they're live.
	for want := range looks {
		if slices.Equal(got, want) || long && words(got) == words(want) {
			return
		}
	}
	for want := range looks {
		c.wrong.add("it doesn't look like that's all of it", text, got, want)
		return
	}
}

// looks are the ways an unfinished answer can look. The marks to tidy up are the ones
// in its last block, or in all the blocks that aren't clear yet. Under a table and in
// code there are none, and half of a table's row shows under it.
func (c *cutter) looks(text string) iter.Seq[[]string] {
	return func(yield func([]string) bool) {
		var starts []int
		f, table, code := flow{}, 0, false
		for lines := mdLines(text); len(lines) > 0; {
			if lines[0].blank() {
				f.blank++
				lines = lines[1:]
				continue
			}
			b := answerRenderer(math.MaxInt).block(lines, f)
			starts = append(starts, lines[0].at)
			table, code = 0, b.kind == mdCode && b.lines == len(lines)
			if b.kind == mdTable {
				table = lines[b.lines-1].end()
				if b.lines == len(lines) && b.lines > 2 {
					last := lines[b.lines-1]
					if !yield(tidyRows(slices.Concat(c.whole(text[:last.at], false), []string{""}, c.whole(closeMarks(last.text), false)))) {
						return
					}
				}
			}
			f, lines = b.next, lines[b.lines:]
		}
		if last := strings.TrimSpace(text[strings.LastIndexByte(text, '\n')+1:]); code && (last == "" || strings.Trim(last, "`") != "") {
			yield(c.whole(text, false))
			return
		}
		if table > 0 && !yield(c.whole(text[:table]+closeMarks(text[table:]), false)) {
			return
		}
		for _, start := range slices.Backward(append([]int{0}, starts...)) {
			if !yield(c.whole(text[:start]+closeMarks(text[start:]), false)) {
				return
			}
		}
	}
}

// words is what rows say, wherever they break.
func words(rows []string) string {
	return strings.Join(strings.Fields(strings.ReplaceAll(strings.Join(rows, " "), "▎", "")), "")
}
