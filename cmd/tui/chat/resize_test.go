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
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

// A window that changes size while an answer is written must not lose, repeat or
// reorder anything in the scrollback. The sessions are different every time.
func TestSizeChangesAtRandom(t *testing.T) {
	if *sessions <= 0 {
		t.Skip("use -sessions=N to run randomized resize tests")
	}
	inColor(t)
	var left atomic.Int64
	left.Store(int64(*sessions))
	var working sync.WaitGroup
	for range min(*sessions, runtime.GOMAXPROCS(0)) {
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

// Replay tricky resizes and check that no text is lost, repeated or reordered.
func TestSizeChanges(t *testing.T) {
	inColor(t)
	lines := func(from, to int) string { return "- " + strings.ReplaceAll(numbers(from, to), " q", "\n- q") + "\n" }
	long := func(from, to int) string { // two rows each, and one in a wide window
		words := strings.Repeat(" word", 8)
		return strings.ReplaceAll(numbers(from, to), " q", words+"\nq") + words + "\n"
	}
	for name, s := range map[string]session{
		"VS Code has to retry a redraw after a line wraps": {app: "VS Code", width: 53, height: 21, shell: 20, steps: []string{
			"write " + numbers(0, 5) + "\n\nnext", "size 22x30", "frame", "thoughts", "frame",
		}},
		"part of the redraw has already scrolled away": {app: "VS Code", width: 53, height: 21, shell: 20, steps: []string{
			"write " + numbers(0, 5) + "\n\nnext ", "size 40x12", "frame", "write " + numbers(5, 7), "seen", "still",
			"frame", "place", "frame", "place", "frame", "size 28x15", "thoughts", "frame",
		}},
		"a paragraph grows across two resizes": {app: "VS Code", width: 53, height: 21, shell: 20, steps: []string{
			"write " + numbers(0, 3) + "\n\nnext ", "size 56x34", "seen", "write " + numbers(3, 8),
			"size 95x34", "frame", "seen", "still", "frame", "place", "frame",
		}},
		"unwrapped text is pushed into scrollback": {app: "Ghostty", width: 117, height: 22, shell: 4, raw: true, steps: []string{
			"write " + numbers(0, 9), "frame", "size 21x14",
		}},
		"a hidden thought in the middle of a paragraph": {app: "tmux", width: 60, height: 20, steps: []string{
			"write " + numbers(0, 20), "frame", "think a thought\na thought\n", "frame", "write " + numbers(20, 30), "frame",
		}},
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
		"a taller window has rows from before the chat": {app: "tmux", width: 94, height: 15, shell: 5, cleared: true, raw: true, steps: []string{
			"write " + numbers(0, 10), "frame", "size 22x17", "place",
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
			"reply", "size 40x18", "seen", "write {\n- not a list\n- not a li", "reply", "frame", "size 40x13", "frame",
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
			"write e", "use bash", "write c", "think " + strings.Repeat("a thought ", 22), "frame", "size 114x22", "seen",
			"still", "frame", "place", "write \n", "write c", "frame", "size 128x28",
		}},
		"only the end of a step shows": {app: "VS Code", width: 55, height: 21, shell: 11, pulls: true, steps: []string{
			"write ere](https://ollama.com) a*b 日本", "write ://ollama.com) q000 q001 今天的天\xe6\xb0", "write \x8e\xbb公园散步吧。 `place` ",
			"write a*b q002 q003", "use bash", "frame", "size 74x13", "seen", "still", "frame", "place", "write 们", "think " + strings.Repeat("a thought ", 17),
			"frame", "frame", "size 92x18",
		}},
		"only a thought is live": {app: "Ghostty", width: 100, steps: []string{
			"thoughts", "think " + strings.Repeat("a thought ", 30), "frame", "size 20x10", "seen", "frame", "write " + numbers(0, 2),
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
			for _, height := range []int{10, 18, 34} {
				s.height, s.shell = height, 40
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
			for _, width := range []int{50, 100} {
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

// Terminal keeps the last row in place, also when it's empty. That can push off the row with
// the cursor. What's left behind goes away once it's back.
func TestShorterWindowInTerminal(t *testing.T) {
	inColor(t)
	for _, steps := range []int{1, 30} { // rows at a time
		for _, least := range []int{10, 26} {
			for _, running := range []bool{false, true} {
				w := session{width: 80, height: 40, shell: 2, cleared: true}.open(t)
				w.write(numbers(0, 8) + "\n\n" + numbers(8, 11))
				w.frame()
				w.do("place")
				if running {
					w.event(&agent.ToolCallDetected{})
					w.event(&agent.ToolStarted{ToolName: "bash", Args: map[string]any{"command": "make"}})
				} else {
					w.transcript.finish("", nil, w.state)
					w.turn = nil
				}
				w.settle()
				size := func(height int) {
					w.term.resize(80, height)
					w.told = tea.WindowSizeMsg{Width: 80, Height: height}
					w.update(w.told)
					w.frame()
					w.do("place")
					w.do("frame")
				}
				for height := 40 - steps; height > least; height -= steps {
					size(height)
				}
				size(least)
				w.settle()
				size(40)
				w.settle()
				text := strings.Join(w.term.text(), "\n")
				if n := strings.Count(text, ">>>"); n != 2 { // The question has one too.
					t.Fatalf("%d rows at a time to %d, running %v: %d prompts\n%s", steps, least, running, n, text)
				}
				if wrong := w.end(); wrong != "" {
					t.Fatalf("%d rows at a time to %d, running %v: %s", steps, least, running, wrong)
				}
			}
		}
	}
}

// The answer can end after Terminal was asked where the cursor is, and before it says so.
func TestAnswerEndsWhileTerminalIsAsked(t *testing.T) {
	for replies := range 4 {
		w := session{width: 80, height: 24, shell: 20}.open(t)
		w.settle()
		w.resize(80, 4)
		w.write("Done.")
		w.frame()
		for range replies {
			w.do("reply")
		}
		w.transcript.finish("", nil, w.state)
		w.turn = nil
		w.settle()
		if n := strings.Count(words(w.transcript.all(w.layout)), "reply"); n != replies {
			t.Errorf("%d replies are there %d times", replies, n)
		}
	}
}

// Another theme, or going back, only changes colors. No letter may move.
func TestNewColorsMoveNothing(t *testing.T) {
	inColor(t)
	text := strings.Repeat("some words\n\n- item\n\n  more in it\n\n- another\n\n## title\n\n> quote\n>\n> more\n\n| a | b |\n|---|---|\n| 1 | x |\n\n```go\n\n\nline()\n\nend()\n```\n\n", 3)
	for _, app := range []string{"kitty", ""} {
		for _, back := range []bool{true, false} {
			for height := 12; height < 36; height += 4 {
				w := openWindow(t, app, 80, height)
				w.loadTranscript([]api.Message{{Role: "user", Content: "the question"}, {Role: "assistant", Content: text}})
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
					t.Fatalf("%q, back %v, %d rows, row %d:\n%s\n\nwas:\n%s", app, back, height, at, around(after, at), around(before, at))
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

// A single unfinished line can wrap out of the window before the next frame.
func TestResizeDuringLongLine(t *testing.T) {
	inColor(t)
	for _, app := range []string{"tmux", "Ghostty", "iTerm2", ""} {
		for _, code := range []bool{false, true} {
			w := session{app: app, width: 100, height: 24, shell: 3}.open(t)
			w.do("thoughts")
			if code {
				w.write("```go\n" + numbers(0, 30))
			} else {
				w.do("think " + numbers(0, 30))
			}
			w.settle()
			w.resize(40, 12)
			w.settle()
			if code {
				if strings.Contains(words(w.term.text()), "q000") {
					t.Fatalf("%s: unfinished code reached the terminal", app)
				}
				w.write(" more\n```\n")
			} else {
				w.do("think  more")
			}
			w.write("\n\nDone.")
			w.transcript.finish("", nil, w.state)
			w.turn = nil
			w.settle()
			w.resize(100, 30)
			w.settle()
			want := words([]string{"the question", numbers(0, 30), "more", "Done."})
			for _, rows := range [][]string{w.term.text(), w.transcript.all(w.layout)} {
				text := ansi.Strip(words(rows))
				if !strings.Contains(text, want) || strings.Count(text, "q000") != 1 || strings.Count(text, "thequestion") != 1 {
					t.Fatalf("%s, code %v:\n%s", app, code, strings.Join(rows, "\n"))
				}
			}
		}
	}
}

// A long thought is printed a row at a time. In another window size it still wraps as one.
func TestThoughtWrapsAsOne(t *testing.T) {
	inColor(t)
	text := numbers(0, 30)
	for _, app := range []string{"kitty", "Ghostty", "VS Code", ""} { // tmux moves the first rows into its history.
		for _, width := range []int{50, 100} {
			for _, during := range []bool{true, false} {
				w := session{app: app, width: 80, height: 30}.open(t)
				w.do("thoughts")
				for i := 0; i < len(text); i += 30 {
					w.do("think " + text[i:min(len(text), i+30)])
					w.settle()
					if during && i == 330 {
						w.resize(width, 30)
					}
				}
				w.write("Done.")
				w.settle()
				w.resize(width, 30)
				w.settle()
				want := ansi.Strip(strings.Join(rowTexts(wrapThought(text, w.layout.text())), "\n"))
				for _, rows := range [][]string{w.term.text(), w.transcript.all(w.layout)} {
					if got := ansi.Strip(strings.Join(rows, "\n")); strings.Count(got, want) != 1 {
						t.Fatalf("%q, %d columns, during %v:\n%s", app, width, during, got)
					}
				}
			}
		}
	}
}

// A second resize reaches the terminal during a redraw. The first rows of
// the thought are in scrollback, so the renderer has to undo the redraw.
func TestResizeDuringThoughtRedraw(t *testing.T) {
	for _, reply := range []bool{false, true} {
		w := session{app: "tmux", width: 60, height: 26, shell: 8}.open(t)
		w.do("thoughts")
		w.do("think " + numbers(0, 37))
		w.settle()
		w.resize(80, 26)
		for _, step := range []string{"frame", "place", "still", "frame", "place", "size 78x7", "frame", "seen", "told"} {
			if !w.do(step) {
				t.Fatal(step)
			}
		}
		if reply {
			w.do("reply")
		} else {
			w.settle()
		}
		w.do("think  " + numbers(37, 45))
		w.settle()
		w.write("Done.")
		w.settle()
		want := numbered.FindAllString(numbers(0, 45), -1)
		for _, rows := range [][]string{w.term.text(), w.transcript.all(w.layout)} {
			if got := numbered.FindAllString(ansi.Strip(words(rows)), -1); !slices.Equal(got, want) {
				t.Fatalf("reply %v: lost or repeated text\n%s", reply, strings.Join(rows, "\n"))
			}
		}
	}
}

// Thinking can be hidden in the middle of a line, and shown again when it's at the next one.
func TestThoughtHiddenForAWhile(t *testing.T) {
	w := openWindow(t, "kitty", 60, 24)
	w.do("thoughts")
	for _, step := range []string{"think " + numbers(0, 12), "thoughts", "think  " + numbers(12, 14) + "\n", "thoughts", "think " + numbers(14, 30)} {
		w.do(step)
		w.settle()
	}
	w.write("Done.")
	w.settle()
	for _, rows := range [][]string{w.term.text(), w.transcript.all(w.layout)} {
		if got := numbered.FindAllString(ansi.Strip(words(rows)), -1); !slices.Equal(got, numbered.FindAllString(numbers(0, 30), -1)) {
			t.Fatalf("%v\n%s", got, strings.Join(rows, "\n"))
		}
	}
}

// The terminal can wrap a preview after the model has moved on, but
// before the next draw. Count the entire scrollback, not just the pane.
func TestResizeBeforeNextFrame(t *testing.T) {
	for _, kind := range []string{"thought", "answer", "code", "table", "cell"} {
		w := session{app: "tmux", width: 100, height: 24, shell: 3}.open(t)
		text := numbers(0, 100)
		width, height := 80, 24
		switch kind {
		case "thought", "answer":
			w.do("thoughts")
			w.do("think " + text)
		case "code":
			w.write("```go\n" + text)
		case "table":
			w.write("name | other\n---|---\n" + strings.ReplaceAll(text, " words ", " words | some other words\n") + " | end\n")
			width, height = 20, 16
		case "cell":
			w.write("name | other\n---|---\nitem | " + text + "\n")
			width, height = 40, 12
		}
		w.settle()
		if kind == "answer" {
			w.write("Done.")
			width, height = 40, 12
		}
		if kind == "code" {
			w.write("\n```\n")
			w.transcript.finish("", nil, w.state)
			w.turn = nil
			w.send(draft{input: []rune("next question")})
			width, height = 40, 12
		}
		w.resize(width, height)
		w.settle()
		if w.turn != nil {
			w.write("\n\nFinished.")
			w.transcript.finish("", nil, w.state)
			w.turn = nil
		} else if !strings.Contains(words(rowTexts(w.transcript.blocks[w.sent[0].blocks].render(80))), "nextquestion") {
			t.Fatal("the queued message moved")
		}
		w.settle()
		w.resize(100, 30)
		w.settle()
		for _, rows := range [][]string{w.term.text(), w.transcript.all(w.layout)} {
			got := numbered.FindAllString(ansi.Strip(words(rows)), -1)
			if !slices.Equal(got, numbered.FindAllString(text, -1)) {
				t.Fatalf("%s: %v", kind, got)
			}
			if kind == "cell" && !strings.Contains(words(rows), "┘") {
				t.Fatal("the table lost its bottom border")
			}
		}
	}
}

// A thought can come in the middle of an answer. It's kept with the words under it.
func TestThoughtThatDoesntFit(t *testing.T) {
	for _, app := range []string{"kitty", "Ghostty"} {
		for _, answer := range []string{numbers(0, 8), "| a | b |\n|---|---|\n| 1 | 2 |\n"} {
			for height := 6; height < 16; height++ {
				w := openWindow(t, app, 100, 20)
				w.do("thoughts")
				w.write(answer)
				w.do("think once upon a time")
				w.frame()
				w.do("place")
				w.resize(20, height)
				w.settle()
				if n := strings.Count(words(w.term.text()), "onceuponatime"); n != 1 {
					t.Errorf("%s, %d rows: the thought is there %d times\n%s", app, height, n, strings.Join(w.term.text(), "\n"))
				}
			}
		}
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
			t.Run(app+", "+kind, func(t *testing.T) {
				for _, height := range []int{8, 19} {
					w := session{app: app, width: 100, height: 20, shell: 30}.open(t)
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

// Another width lays out what's on screen again, also in the middle of an answer.
func TestTextWidth(t *testing.T) {
	inColor(t)
	for _, app := range []string{"kitty", "Ghostty", "VS Code", "tmux", ""} {
		w := session{app: app, width: 140, height: 30}.open(t)
		written := 0
		for _, c := range []struct{ width, most int }{{0, 90}, {120, 120}, {FullWidth, 139}, {60, 60}, {0, 90}} {
			change := w.state.Preferences
			change.Width = c.width
			DisplayChange{Preferences: change}.apply(w.chatModel)
			w.write(" " + numbers(written, written+4))
			written += 4
			w.settle()
			widest := 0
			for _, row := range w.term.text() {
				if strings.Contains(row, " words") {
					widest = max(widest, ansi.StringWidth(row))
				}
			}
			if widest > c.most || widest < c.most-20 && written > 8 {
				t.Fatalf("%s, up to %d: a row has %d columns\n%s", app, c.most, widest, strings.Join(w.term.text(), "\n"))
			}
		}
		w.resize(100, 30) // It stays that way in a new window size.
		w.settle()
		if wrong := w.end(); wrong != "" {
			t.Fatalf("%s: %s", app, wrong)
		}
	}
}

// A short menu still shows the prompt and the selected command.
func TestMenuInASmallWindow(t *testing.T) {
	inColor(t)
	for _, app := range []string{"kitty", "Ghostty", "VS Code", "tmux"} {
		for _, height := range []int{6, 8, 12, 17} {
			w := session{app: app, width: 100, height: height, shell: 30}.open(t)
			for i := range 8 {
				w.state.Commands = append(w.state.Commands, Command{Name: fmt.Sprintf("/command%d", i)})
			}
			w.write(numbers(0, 3))
			w.frame()
			w.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("/")})
			w.frame()
			if view := strings.Join(w.term.text(), "\n"); !strings.Contains(view, ">>> /") || !strings.Contains(view, "/command0") {
				t.Fatalf("%s, %d rows:\n%s", app, height, view)
			}
			prompts := 2              // The question has one too.
			if w.pushes(99, height) { // Ghostty pushes that off, and there it stays.
				prompts++
			}
			w.resize(99, height)
			w.frame()
			w.composer.reset()
			w.frame()
			w.resize(99, height+1)
			w.frame()
			if n := strings.Count(strings.Join(w.term.text(), "\n"), ">>>"); n > prompts {
				t.Fatalf("%s, %d rows: %d prompts\n%s", app, height, n, strings.Join(w.term.text(), "\n"))
			}
			w.write(" " + numbers(3, 5))
			if wrong := w.end(); wrong != "" && (height > 12 || strings.HasPrefix(wrong, "lost")) {
				t.Fatalf("%s, %d rows: %s", app, height, wrong)
			}
		}
	}
}
