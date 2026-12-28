package chat

import (
	"fmt"
	"math"
	"math/rand"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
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

// However an answer arrives, it ends up like one that was there from the start,
// and the prompt under it never moves up on the way.
func TestStreamedAnswerMatchesWholeAnswer(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)
	for seed := range int64(200) {
		r := rand.New(rand.NewSource(seed))
		answer := sampleAnswer(r, false)
		width, wrap := 40+r.Intn(60), r.Intn(8) > 0
		m := chatModel{layout: newLayout(width, 30), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: wrap}}}
		m.transcript.size = m.layout
		height, last := 0, ""
		for at := 0; at < len(answer); {
			to := min(len(answer), at+1+r.Intn(9))
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[at:to]}}, m.state)
			at = to
			live := m.frame()
			now := len(live)
			for _, b := range m.transcript.blocks {
				for _, row := range b.printed {
					now += rowHeight(row, width)
				}
			}
			if now < height {
				t.Fatalf("seed %d: the prompt moved up from %d to %d after %q\nbefore:\n%s\nafter:\n%s", seed, height, now, answer[max(0, at-60):at], last, strings.Join(live, "\n"))
			}
			height, last = now, strings.Join(live, "\n")
		}
		m.transcript.flush(m.state)
		m.transcript.print()
		got := gaps(m.transcript.all(m.layout.width))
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
		if want := gaps(whole.transcript.all(m.layout.width)); got != want {
			a, b := strings.Split(got, "\n"), strings.Split(want, "\n")
			at := firstDifference(a, b)
			t.Fatalf("seed %d, width %d, wrap %v, row %d:\n%s\n\nwant:\n%s\n\nfrom %q", seed, width, wrap, at, around(a, at), around(b, at), answer)
		}
	}
}

// While it's written, an answer looks the way it would if this were all of it.
func TestAnswerIsRightAtEveryStep(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)
	for seed := range int64(40) {
		r := rand.New(rand.NewSource(seed))
		answer := sampleAnswer(r, true)
		m := chatModel{layout: newLayout(150, 200), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
		for at := 0; at < len(answer); {
			to := min(len(answer), at+1+r.Intn(9))
			for to < len(answer) && !utf8.RuneStart(answer[to]) {
				to++
			}
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[at:to]}}, m.state)
			at = to
			m.frame()
			shown := m.transcript.all(m.layout.width)
			if len(m.transcript.live.lines) > 0 {
				shown = slices.Concat(shown, m.transcript.live.above(), hang(m.transcript.live.lines))
			}
			got := stripChatANSI(gaps(shown))
			want := stripChatANSI(gaps(hang(strings.Split(renderAnswer(closeMarks(answer[:at]), m.layout.width-gutter, false), "\n"))))
			if got != want {
				a, b := strings.Split(got, "\n"), strings.Split(want, "\n")
				row := firstDifference(a, b)
				t.Fatalf("seed %d, after %q, row %d:\n%s\n\nwant:\n%s", seed, answer[max(0, at-60):at], row, around(a, row), around(b, row))
			}
		}
	}
}

// Every row knows where it ends in the source, so what's left of a block when its top
// scrolled away is laid out from there.
func TestRowsKnowWhereTheyEnd(t *testing.T) {
	profile := lipgloss.ColorProfile()
	defer lipgloss.SetColorProfile(profile)
	for seed := range int64(60) {
		lipgloss.SetColorProfile([]termenv.Profile{termenv.Ascii, termenv.TrueColor}[seed%2])
		r := rand.New(rand.NewSource(seed))
		text, width := sampleAnswer(r, false), 12+r.Intn(80)
		step := chatEntry{role: "tool", detail: "read", status: agent.ToolStatusDone, content: "output"}
		for name, b := range map[string]block{
			"answer":  answerBlock(text, true),
			"plain":   plain(text),
			"message": userBlock(text),
			"steps":   {steps: []chatEntry{step, step, {role: "thinking", content: text}, step}},
		} {
			show := showing{output: seed%5 == 0, thinking: seed%3 == 0}
			all, last := b.rows(width, show), 0
			for i, row := range all {
				if row.end == ahead || i == len(all)-1 {
					continue
				}
				if row.end < last {
					t.Fatalf("seed %d: %s goes back from %d to %d", seed, name, last, row.end)
				}
				if last = row.end; row.end == all[len(all)-1].end {
					break
				}
				b.from = row.end
				want := trimEmpty(between(all, row.end, math.MaxInt))
				if got := trimEmpty(b.rows(width, show)); !slices.Equal(rowTexts(got), rowTexts(want)) {
					t.Fatalf("seed %d, width %d: %s after row %d of %d:\n%q\n\nwant:\n%q", seed, width, name, i, len(all), rowTexts(got), rowTexts(want))
				}
			}
		}
	}
}

// Rows of a long paragraph are printed while it's written, and it still looks the
// same.
func TestLongParagraph(t *testing.T) {
	for seed := range int64(3) {
		r := rand.New(rand.NewSource(seed))
		words := []string{"the", "answer", "**keeps", "its**", "`place`", "while", "_more_", "arrives,", "日本語", "👍", "[here](https://ollama.com)", "1.5"}
		m := chatModel{layout: newLayout(40+r.Intn(60), 12), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
		text, bold := "Text", false
		m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: text}}, m.state)
		for range 900 {
			word := words[r.Intn(len(words))]
			if strings.Contains(word, "**") {
				word = map[bool]string{false: "**keeps", true: "its**"}[bold]
				bold = !bold
			}
			text += " " + word
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: " " + word}}, m.state)
			m.frame()
			if live := len(m.transcript.live.lines); live > 6 && !bold {
				t.Fatalf("seed %d: %d live rows", seed, live)
			}
			if kept := len(m.transcript.live.answer.text); kept > 6<<10 {
				t.Fatalf("seed %d: %d bytes are laid out again", seed, kept)
			}
		}
		m.transcript.flush(m.state)
		m.transcript.print()
		var got []string
		for _, b := range m.transcript.blocks {
			got = append(got, b.printed...)
		}
		want := hang(strings.Split(renderAnswer(text, m.layout.width-gutter, true), "\n"))
		if got = got[1:]; !slices.Equal(got, want) {
			at := firstDifference(got, want)
			t.Fatalf("seed %d, row %d:\n%s\n\nwant:\n%s", seed, at, around(got, at), around(want, at))
		}
	}
}

func TestLiveTableFollowsTheTheme(t *testing.T) {
	profile, dark := lipgloss.ColorProfile(), lipgloss.HasDarkBackground()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer func() { lipgloss.SetColorProfile(profile); lipgloss.SetHasDarkBackground(dark) }()
	rows := func(dark bool) []string {
		lipgloss.SetHasDarkBackground(dark)
		m := chatModel{layout: newLayout(60, 30), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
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
	rows = append(append(rows, m.live.above()...), hang(m.live.lines)...)
	return strings.Trim(stripChatANSI(strings.Join(rows, "\n")), "\n")
}

// Chinese and Japanese have no spaces between words. Long paragraphs of them are
// printed as they come too, and don't slow down.
func TestTextWithoutSpaces(t *testing.T) {
	m := answering(t, 80, 24, true)
	text := strings.Repeat("今天的天气很好我们一起去公园散步吧。", 200)
	stream(m, text, 9, func(sofar string) {
		if live := len(m.transcript.live.lines); live > 5 {
			t.Fatalf("%d live rows after %d bytes", live, len(sofar))
		}
		if kept := len(m.transcript.live.answer.text); kept > 6<<10 {
			t.Fatalf("%d bytes are laid out again", kept)
		}
	})
	m.transcript.flush(m.state)
	m.transcript.print()
	if got := strings.Join(strings.Fields(m.transcript.shown()), ""); got != text {
		t.Fatalf("printed %q", got)
	}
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
				want := strings.Trim(stripChatANSI(strings.Join(hang(strings.Split(renderAnswer(source, 57, true), "\n")), "\n")), "\n")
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
			if got := m.transcript.shown(); got != "  apples\n  pears\n\n  plums" {
				t.Fatalf("wrap %v, step %d: %q", wrap, step, got)
			}
		}
	}
	m := answering(t, 60, 40, true)
	for _, text := range []string{"one\r", "\ntwo\r\n"} {
		m.transcript.event(agent.Event{Payload: &agent.ThinkingDelta{Thinking: text}}, m.state)
		m.frame()
		if got := m.transcript.shown(); strings.ContainsAny(got, "\r�") {
			t.Fatalf("thinking: %q", got)
		}
	}
}

// A command's reply can come in the middle of a paragraph. Every word is still
// there once, before or after it, also when read back or at another width.
func TestReplyInTheMiddleOfAParagraph(t *testing.T) {
	for seed := range int64(16) {
		r := rand.New(rand.NewSource(seed))
		m := answering(t, 40+r.Intn(50), 20, true)
		var words []string
		replies, resizes := 0, seed%2 == 0
		for i := range 300 {
			words = append(words, fmt.Sprintf("w%03d", i))
			text := words[i] + []string{" ", " ", ", **bold** ", " `code` "}[r.Intn(4)]
			if i == 0 && r.Intn(2) == 0 {
				text = "- " + text
			}
			m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: text}}, m.state)
			if r.Intn(40) == 0 {
				m.transcript.commandText("a reply")
				replies++
			}
			if resizes && r.Intn(60) == 0 {
				m.update(tea.WindowSizeMsg{Width: 40 + r.Intn(50), Height: 20})
				m.transcript.placed(m.transcript.height, false)
			}
			m.frame()
			m.transcript.take()
		}
		m.transcript.flush(m.state)
		m.frame()
		for name, text := range map[string]string{"printed": m.transcript.shown(), "read back": stripChatANSI(strings.Join(m.transcript.all(m.layout.width), "\n"))} {
			if name == "printed" && resizes {
				continue // Blocks forget rows that scrolled away before a resize.
			}
			got := regexp.MustCompile(`w\d{3}`).FindAllString(text, -1)
			if !slices.Equal(got, words) {
				t.Fatalf("seed %d, %s: %v\n%s", seed, name, got, text)
			}
			if n := strings.Count(text, "a reply"); n != replies {
				t.Fatalf("seed %d, %s: %d replies, want %d", seed, name, n, replies)
			}
		}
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
	if got, want := m.transcript.shown(), "  • a\n\n  a reply\n\n  • b\n  • c\n  • d"; got != want {
		t.Fatalf("got:\n%s\n\nwant:\n%s", got, want)
	}
}

// Four times the text takes about four times the work and memory, however it comes.
func TestLongAnswersStayCheap(t *testing.T) {
	inColor(t)
	cost := func(text string, step int) (allocated, kept uint64) {
		var before, after, end runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&before)
		m := answering(t, 80, 24, true)
		stream(m, text, step, func(string) { m.transcript.take() })
		runtime.ReadMemStats(&after)
		runtime.GC()
		runtime.ReadMemStats(&end)
		runtime.KeepAlive(m)
		return after.TotalAlloc - before.TotalAlloc, end.HeapAlloc - min(end.HeapAlloc, before.HeapAlloc)
	}
	for name, c := range map[string]struct {
		first, line string
		step        int
	}{
		"items at once":    {"", "- A short item of it\n", math.MaxInt32},
		"text at once":     {"", "A line of the answer with some words.\n\n", math.MaxInt32},
		"one item at once": {"- Top\n", "  a line that goes on with the item\n", math.MaxInt32},
		"code at once":     {"```go\n", "\treturn nil // a comment\n", math.MaxInt32},
		"rows of a table":  {"| a | b |\n|---|---|\n", "| apples | round and red or green |\n", 40},
		"code":             {"```go\n", "\treturn nil // a comment\n", 40},
		"items of an item": {"- Top\n", "  - A short item of it\n", 40},
		"lines of a quote": {"> Top\n", "> A line of it with some words\n", 40},
	} {
		short, long := c.first+strings.Repeat(c.line, 200), c.first+strings.Repeat(c.line, 800)
		a, k := cost(short, c.step)
		allocated, kept := cost(long, c.step)
		if c.step > 40 && allocated > 8*a {
			t.Errorf("%s: %d KB for 200 lines, and %d KB for 800", name, a>>10, allocated>>10)
		}
		if kept > 8*max(k, 64<<10) {
			t.Errorf("%s: keeps %d KB of 200 lines, and %d KB of 800", name, k>>10, kept>>10)
		}
	}
}

func TestLongAnswerKeepsLittle(t *testing.T) {
	for name, line := range map[string]string{
		"text": "A line of the answer.\n", "list": "- An item of the list\n", "loose list": "- An item\n\n",
		"numbers": "1. An item\n   - with another\n", "code": "\treturn nil\n",
	} {
		m := chatModel{layout: newLayout(80, 24), turn: testTurn(t), state: State{Preferences: Preferences{WordWrap: true}}}
		m.transcript.size = m.layout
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
