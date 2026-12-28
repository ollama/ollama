package chat

import (
	"fmt"
	"math/rand"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/api"
)

// A window that changes size while an answer is written must not lose, repeat or
// reorder anything in the scrollback. The sessions are different every time.
func TestSizeChangesAtRandom(t *testing.T) {
	inColor(t)
	var left atomic.Int64
	left.Store(int64(*sessions))
	var working sync.WaitGroup
	for range runtime.GOMAXPROCS(0) {
		working.Go(func() {
			for left.Add(-1) >= 0 && !t.Failed() {
				seed := rand.Int63()
				if wrong, s := randomSession(t, seed, 20); wrong != "" {
					t.Errorf("seed %d: %s\n\nThis is enough, for TestSizeChanges:\n%#v", seed, wrong, s.shrink(t))
				}
			}
		})
	}
	working.Wait()
}

func inColor(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	t.Cleanup(func() { lipgloss.SetColorProfile(profile) })
}

// numbers is text with a number every few words, to tell what's missing.
func numbers(from, to int) string {
	var out []string
	for i := from; i < to; i++ {
		out = append(out, fmt.Sprintf("q%03d with some words", i))
	}
	return strings.Join(out, " ")
}

// Each of these lost or repeated text. Those without a height are played at many, so it
// doesn't matter where exactly something is cut off.
func TestSizeChanges(t *testing.T) {
	inColor(t)
	lines := func(from, to int) string { return "- " + strings.ReplaceAll(numbers(from, to), " q", "\n- q") + "\n" }
	long := func(from, to int) string { // two rows each, and one in a wide window
		words := strings.Repeat(" word", 8)
		return strings.ReplaceAll(numbers(from, to), " q", words+"\nq") + words + "\n"
	}
	for name, s := range map[string]session{
		"VS Code leaves the line with the cursor as it is": {app: "VS Code", width: 100, steps: []string{
			"write " + numbers(0, 3), "frame", "size 24", "seen", "frame", "size 100",
		}},
		"VS Code pushes rows off though they'd fit": {app: "VS Code", width: 99, height: 10, shell: 4, pulls: true, steps: []string{
			"write e](https://ollama.com) while |\n|---", "write |:-:|\n| q000 | 👍 a*b q001", "write  q002 _more_ 今天的天气很好", "write s://ollama.com) |\n",
			"frame", "size 85x10", "seen", "frame", "size 65x11", "seen", "frame", "size 40x11",
		}},
		"the terminal answers for an older size": {width: 60, steps: []string{
			"write ```\n" + long(0, 12), "frame", "size 61", "seen", "frame", "still", "size 100", "frame",
			"write " + long(12, 13), "frame", "seen", "told", "place", "frame",
		}},
		"only the prompt is pushed off": {app: "Ghostty", width: 120, steps: []string{
			"write " + lines(0, 12), "frame", "size 24x20", "seen", "frame", "write " + lines(12, 13), "still", "frame", "place", "frame", "size 60x24",
		}},
		"the window changes again before a frame": {app: "kitty", width: 100, steps: []string{
			"write " + numbers(0, 12), "frame", "size 90", "seen", "told", "size 20x14",
		}},
		"a reply isn't on the screen yet": {app: "kitty", width: 100, steps: []string{
			"write " + numbers(0, 8), "frame", "reply", "size 20x14",
		}},
		"a step opens before the terminal answers": {width: 63, height: 17, shell: 14, steps: []string{
			"reply", "size 40x18", "seen", "write {\n- not a list\n- not a li", "reply", "frame", "size 40x13", "ctrl+o", "frame",
		}},
		"colors change where a message is cut off": {app: "kitty", width: 90, steps: []string{
			"write " + lines(0, 6), "frame", "size 60", "seen", "still", "frame", "place", "frame", "colors", "frame",
		}},
		"colors change where a quote has rows for two windows": {app: "kitty", width: 40, steps: []string{
			"write > " + numbers(0, 6) + "\n>\n", "frame", "size 60", "seen", "frame",
			"write > | a | b |\n> |---|---|\n> | " + numbers(6, 10) + " | " + numbers(10, 18) + " |\n\n" + lines(18, 21), "frame",
			"size 40", "seen", "still", "frame", "place", "frame", "colors", "frame",
		}},
		"the window is wider for a while, and the reader is open": {app: "kitty", width: 60, steps: []string{
			"write " + numbers(0, 12), "frame", "reader", "frame", "write  " + numbers(12, 14), "frame",
			"size 100", "seen", "esc", "frame", "size 60", "seen", "frame", "write  " + numbers(14, 24), "frame",
		}},
		"a step is cut off above its first row": {app: "VS Code", width: 111, height: 15, shell: 1, pulls: true, steps: []string{
			"write ```\nq000", "write \n", "size 111x17", "seen", "write =", "use edit", "write e \n", "reply", "frame", "write \n",
			"ctrl+o", "write e", "use bash", "write c", "think " + strings.Repeat("a thought ", 22), "frame", "size 114x22", "seen",
			"still", "frame", "place", "write \n", "write c", "frame", "size 128x28",
		}},
		"only the end of a step shows": {app: "VS Code", width: 55, height: 21, shell: 11, pulls: true, steps: []string{
			"write ere](https://ollama.com) a*b 日本", "ctrl+o", "write ://ollama.com) q000 q001 今天的天\xe6\xb0", "write \x8e\xbb公园散步吧。 `place` ",
			"write a*b q002 q003", "use bash", "frame", "size 74x13", "seen", "still", "frame", "place", "write 们", "think " + strings.Repeat("a thought ", 17),
			"frame", "ctrl+o", "frame", "size 92x18",
		}},
		"only a thought is live": {app: "Ghostty", width: 100, steps: []string{
			"ctrl+t", "think " + strings.Repeat("a thought ", 30), "frame", "size 20x10", "seen", "frame", "write " + numbers(0, 2),
		}},
		"a tab is wider than a letter": {app: "kitty", width: 70, raw: true, steps: []string{
			"write q000\nq001\n\t" + numbers(2, 4), "frame", "size 40", "seen", "frame", "told", "frame",
		}},
		"two empty rows go above the live ones": {width: 60, steps: []string{
			"write q000\n\n---\n**" + numbers(1, 30), "frame",
		}},
		"the prompt stays as far down as it was": {app: "Ghostty", width: 63, height: 16, shell: 6, steps: []string{
			"write ## 1.5", "write https", "write ://ollama.com) _more_ |\n|---|:-:|\n| q000", "write  | 日本語 **keeps** q001 [her", "write  👍 q002 [here]",
			"size 48x23", "seen", "write ) q003 |\n| ", "frame", "size 40x18", "seen", "frame",
		}},
		"a row ends with a space": {app: "Ghostty", width: 56, height: 10, pulls: true, steps: []string{
			"write ```", "write \n", "write q000 ", "write \n", "write q001 = code c", "write ode code code code code \n", "frame", "size 40x11",
		}},
		"words don't wrap anymore": {width: 60, steps: []string{
			"write " + numbers(0, 12), "frame", "wrap", "write  " + numbers(12, 14) + "\n", "frame",
		}},
		"a mark is only half there": {app: "Ghostty", width: 111, height: 13, shell: 9, steps: []string{
			"write a*b q000 q001 a*b **k", "frame", "size 40x10", "seen", "frame",
		}},
	} {
		t.Run(name, func(t *testing.T) {
			if s.height > 0 {
				if wrong := s.play(t); wrong != "" {
					t.Error(wrong)
				}
				return
			}
			for s.height, s.shell = 10, 40; s.height < 35; s.height++ {
				if wrong := s.play(t); wrong != "" {
					t.Fatalf("%d rows: %s", s.height, wrong)
				}
			}
		})
	}
}

// What's still being written wraps again as a whole, also where rows of it are printed.
func TestNewWidthInTheMiddle(t *testing.T) {
	inColor(t)
	for kind, start := range map[string]string{
		"a paragraph": "", "a list": "- one\n- ", "text of an item": "- one\n\n  ", "a quote": "> one\n>\n> ", "a nested list": "- one\n  - ",
	} {
		for _, app := range []string{"kitty", "Ghostty", "VS Code", "tmux", ""} {
			for width := 50; width <= 100; width += 7 {
				text := start + numbers(0, 40)
				from := session{app: app, width: 73, height: 40, shell: 5}.open(t)
				want := session{app: app, width: width, height: 40, shell: 5}.open(t)
				for _, w := range []*window{from, want} {
					for i, part := range []string{text[:len(text)/2], text[len(text)/2:]} {
						w.write(part)
						w.frame()
						if i == 0 {
							w.do("place")
							w.resize(width, 40)
							w.settle()
						}
					}
					if wrong := w.end(); wrong != "" {
						t.Fatal(wrong)
					}
				}
				if got, want := strings.Join(from.term.text(), "\n"), strings.Join(want.term.text(), "\n"); got != want {
					t.Fatalf("%s in %q, from 73 to %d columns:\n%s\n\nwant:\n%s", kind, app, width, got, want)
				}
			}
		}
	}
}

// Another theme, or going back, only changes colors. No letter may move.
func TestNewColorsMoveNothing(t *testing.T) {
	inColor(t)
	repeat := func(n int, format string) string {
		var b strings.Builder
		for i := range n {
			fmt.Fprintf(&b, format, i)
		}
		return b.String()
	}
	for kind, text := range map[string]string{
		"paragraphs":           repeat(40, "p%02d some words\n\n"),
		"code":                 "```go\n" + repeat(30, "line%02d()\n\n") + "```\n",
		"a loose list":         repeat(30, "- item %02d\n\n"),
		"an item":              "- item\n\n" + repeat(30, "  p%02d in it\n\n"),
		"headings":             repeat(20, "## h%02d\n\nwords\n\n"),
		"a table":              "| a | b |\n|---|---|\n" + repeat(30, "| r%02d | x |\n"),
		"a quote":              repeat(30, "> q%02d\n>\n"),
		"code that starts low": "```\n\n\n" + repeat(30, "line%02d()\n") + "```\n",
	} {
		for _, loaded := range []bool{true, false} {
			for _, back := range []bool{true, false} {
				for height := 12; height < 36; height++ {
					w := openWindow(t, []string{"kitty", ""}[height%2], 80, height)
					if loaded {
						w.loadTranscript([]api.Message{{Role: "user", Content: "the question"}, {Role: "assistant", Content: text}})
					} else {
						w.send(draft{input: []rune("the question")})
						for _, line := range strings.SplitAfter(text, "\n") {
							w.write(line)
							w.frame()
						}
						w.transcript.finish("", nil, w.state)
					}
					w.turn = nil
					w.settle()
					before := w.term.text()
					if back {
						w.goBack(0)
						w.composer.reset()
					} else {
						w.transcript.recolor()
					}
					w.settle()
					if after := w.term.text(); !slices.Equal(after, before) {
						at := firstDifference(after, before)
						t.Fatalf("%s, loaded %v, back %v, %d rows, row %d:\n%s\n\nwas:\n%s", kind, loaded, back, height, at, around(after, at), around(before, at))
					}
				}
			}
		}
	}
}

// Some terminals tell of a new size late, so there's no telling what they pushed off.
func TestLateTerminalsPushNothing(t *testing.T) {
	w := openWindow(t, "", 100, 20)
	w.write("**" + numbers(0, 12))
	w.frame()
	w.do("place")
	w.resize(20, 10)
	if printed := w.transcript.live.answer.printed; printed != 0 {
		t.Errorf("%d letters count as printed", printed)
	}
}

// A thought can come in the middle of an answer. It's kept with the words under it.
func TestThoughtThatDoesntFit(t *testing.T) {
	w := openWindow(t, "kitty", 100, 20)
	w.do("ctrl+t")
	w.write(numbers(0, 8))
	w.do("think once upon a time")
	w.frame()
	w.resize(20, 14)
	w.frame()
	if n := strings.Count(words(w.term.text()), "onceuponatime"); n != 1 {
		t.Errorf("the thought is there %d times\n%s", n, strings.Join(w.term.text(), "\n"))
	}
}

// A narrower window can leave no room for all of the live rows. What's gone into the
// scrollback stays there, so it counts as printed.
func TestLiveRowsThatDontFit(t *testing.T) {
	inColor(t)
	for _, app := range []string{"kitty", "Ghostty", "VS Code"} {
		for kind, start := range map[string]string{
			"a paragraph":        "",
			"bold":               "**",
			"a list":             "- one\n- ",
			"code":               "```\n",
			"code in a list":     "- one\n  ```\n  ",
			"a table":            "a | b\n---|---\n1 | 2\n3 | ",
			"a table in a quote": "> a | b\n> ---|---\n> 1 | 2\n> 3 | ",
			"an indented line":   "    ",
			"one in a quote":     ">     ",
		} {
			for _, model := range []string{"writer", ""} { // With and without a row under the prompt.
				t.Run(fmt.Sprintf("%s, %s, model %q", app, kind, model), func(t *testing.T) {
					for height := 8; height < 20; height++ {
						w := session{app: app, width: 100, height: 20, shell: 30}.open(t)
						w.state.Model = model
						w.write(start + numbers(0, 8))
						w.frame()
						w.write(" " + numbers(8, 10)) // It isn't on the screen yet.
						w.resize(20, height)
						w.frame()
						w.write(" " + numbers(10, 11) + "\n")
						w.frame()
						w.resize(100, 20)
						if wrong := w.end(); wrong != "" {
							t.Fatalf("%d rows: %s", height, wrong)
						}
					}
				})
			}
		}
	}
}

// Terminals disagree on whether spaces at the end of a row wrap.
func TestFooterEndsWithALetter(t *testing.T) {
	for width := 12; width < 80; width++ {
		for _, notice := range []string{"", "Thinking shown"} {
			w := openWindow(t, "", width, 20)
			w.notice = notice
			if row := ansi.Strip(w.footer(w.layout.width)); strings.TrimRight(row, " ") != row && strings.TrimSpace(row) != "" {
				t.Errorf("%d columns: %q", width, row)
			}
		}
	}
}

// It has three rows, or only one in a narrow window.
func TestTopOfTheHeaderScrolledAway(t *testing.T) {
	inColor(t)
	for height := 8; height < 30; height++ {
		w := openWindow(t, "", 31, height)
		w.transcript.load(nil, true, w.header())
		w.write("a line\na line\na line\n")
		w.frame()
		w.do("place")
		w.resize(30, height)
		w.settle()
	}
}

// With the slash menu there can be more rows than a small window has.
func TestMenuInASmallWindow(t *testing.T) {
	inColor(t)
	for _, app := range []string{"kitty", "Ghostty", "VS Code", "tmux"} {
		for height := 6; height < 18; height++ {
			w := session{app: app, width: 100, height: height, shell: 30}.open(t)
			for i := range 8 {
				w.state.Commands = append(w.state.Commands, Command{Name: fmt.Sprintf("/command%d", i)})
			}
			w.write(numbers(0, 3))
			w.frame()
			w.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("/")})
			w.frame()
			prompts := 1
			if w.pushes(99, height) { // Ghostty pushes that off, and there it stays.
				prompts++
			}
			w.resize(99, height)
			w.frame()
			w.composer.reset()
			w.frame()
			w.resize(99, height+1)
			w.frame()
			if n := strings.Count(strings.Join(w.term.text(), "\n"), "█"); n > prompts {
				t.Fatalf("%s, %d rows: %d prompts\n%s", app, height, n, strings.Join(w.term.text(), "\n"))
			}
			w.write(" " + numbers(3, 5))
			if wrong := w.end(); wrong != "" && (height > 12 || strings.HasPrefix(wrong, "lost")) {
				t.Fatalf("%s, %d rows: %s", app, height, wrong)
			}
		}
	}
}

// The messages that are about to be replaced are gray, and their bands have no edges.
func TestWindowChangesWhileGoingBack(t *testing.T) {
	inColor(t)
	for _, app := range []string{"kitty", "Ghostty", "VS Code", "tmux", ""} {
		for height := 20; height < 50; height++ {
			w := openWindow(t, app, 80, height)
			for i := range 6 {
				w.send(draft{input: []rune("a question")})
				w.transcript.add(plain(fmt.Sprintf("answer q%d00\nq%d01\nq%d02", i, i, i)))
			}
			w.settle()
			w.goBack(2)
			w.frame()
			w.resize(60, height)
			w.settle()
			if got := numbered.FindAllString(strings.Join(w.term.text(), "\n"), -1); len(got) != 18 || !slices.IsSorted(got) {
				t.Fatalf("%s, %d rows: %v\n%s", app, height, got, strings.Join(w.term.text(), "\n"))
			}
		}
	}
}

// Going back to a message and sending it again can happen between two frames.
func TestReplacedMessageLeavesNothingBehind(t *testing.T) {
	m := openWindow(t, "", 60, 30)
	message := func(text string) draft { return draft{input: []rune(text)} }
	m.transcript.add(plain("the header"))
	for _, text := range []string{"first", "second", "third"} {
		m.send(message(text))
		m.transcript.add(plain("answer to " + text))
		m.frame()
	}
	m.goBack(2)
	m.turn.replacing = &replacement{at: 2, draft: message("third, again")}
	m.back = goingBack{}
	m.composer.reset()
	m.replaceSent()
	m.frame()
	got := strings.Join(m.term.text(), "\n")
	for text, want := range map[string]int{"the header": 1, "first": 2, "second": 2, "third": 1, "third, again": 1} {
		if n := strings.Count(got, text); n != want {
			t.Errorf("%q is there %d times, want %d", text, n, want)
		}
	}
	if t.Failed() {
		t.Log(got)
	}
}
