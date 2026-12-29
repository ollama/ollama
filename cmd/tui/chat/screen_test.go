package chat

import (
	"bytes"
	"fmt"
	"io"
	"math/rand"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

func testScreen(t *testing.T, out io.Writer, width, height int, wake func()) *screen {
	s := newScreen(out, width, height, wake)
	t.Cleanup(func() { close(s.frames) })
	return s
}

var sampleWords = []string{"plain", "words", "in", "a", "row", "\x1b[1mbold\x1b[0m", "\x1b[32mgreen\x1b[0m", "日本語", "한국", "👍", "👩‍👩‍👧", "é"}

func sampleRow(r *rand.Rand, width int, tabs bool) string {
	var row strings.Builder
	for range r.Intn(8) {
		word := sampleWords[r.Intn(len(sampleWords))]
		if tabs && r.Intn(5) == 0 {
			word = "a\tb"
		}
		if _, column := rowSize(row.String()+word, 1000); column+2 >= width {
			break
		}
		row.WriteString(word + " ")
	}
	return strings.TrimSpace(row.String())
}

// Every frame has to leave the terminal the way drawing everything again would.
func TestScreenMatchesFullRedraw(t *testing.T) {
	for seed := range int64(10) {
		r := rand.New(rand.NewSource(seed))
		width, height := 30+r.Intn(50), 16+r.Intn(14)
		term := newTerminal(width, height)
		term.pulls = r.Intn(2) == 0
		tabs := seed >= 5 // Terminals wrap them again as spaces, so then the size stays.
		s := testScreen(t, term, width, height, func() {})
		switch seed % 5 {
		case 0:
			s.kitty, term.kitty = true, true
		case 1:
			s.joins, term.xterm = true, true
		case 2:
			term.counts = true
		case 3:
			term.sticks = true
		}
		var printed, live []string
		var trail []string
		for i := range 24 {
			switch r.Intn(8) {
			case 0: // a window that changes, and a frame made just before it
				if tabs {
					break
				}
				if r.Intn(2) == 0 {
					s.out.Write(s.frame(live))
				}
				old := live
				width = min(max(30, width+r.Intn(31)-15), 80)
				height = min(max(16, height+r.Intn(9)-4), 30)
				if r.Intn(3) == 0 {
					live = sampleLive(r, s.width, tabs)
					frame := s.frame(live)
					term.resize(width, height)
					term.Write(frame)
				} else {
					term.resize(width, height)
				}
				s.resize(width, height, 0)
				trail = append(trail, fmt.Sprintf("%d: %dx%d, was %q", i, width, height, old))
			case 7: // a page on the full screen, and maybe another size when it closes
				s.do(step{page: 1})
				s.out.Write(s.frame([]string{"a page", "of text"}))
				if !tabs && r.Intn(2) == 0 {
					width, height = min(max(30, width+r.Intn(31)-15), 80), min(max(16, height+r.Intn(9)-4), 30)
					term.resize(width, height)
					s.resize(width, height, 0)
					trail = append(trail, fmt.Sprintf("%d: %dx%d under a page", i, width, height))
				}
				s.out.Write(s.frame([]string{"the page", "", "again"}))
				if got := strings.Join(term.text(), "|"); got != "the page||again" {
					t.Fatalf("seed %d, step %d: page = %q", seed, i, got)
				}
				s.do(step{page: -1})
			case 1, 2, 3:
				rows := make([]string, 1+r.Intn(4))
				for j := range rows {
					if rows[j] = sampleRow(r, width, tabs); r.Intn(4) == 0 {
						rows[j] = strings.TrimSpace(strings.Repeat("日本語 long ", r.Intn(12)))
					} else if r.Intn(6) == 0 {
						rows[j] = strings.Repeat("▄", width)
					}
				}
				over := 0
				if r.Intn(3) == 0 { // Draw the last ones that are still on screen again.
					for len(printed) > 0 {
						n := rowHeight(printed[len(printed)-1], width)
						if over+n > term.y || r.Intn(3) == 0 {
							break
						}
						over, printed = over+n, printed[:len(printed)-1]
					}
				}
				printed = append(printed, rows...)
				s.do(step{rows: rows, over: over})
				trail = append(trail, fmt.Sprintf("%d: print %q over %d", i, rows, over))
			}
			live = sampleLive(r, width, tabs)
			s.out.Write(s.frame(live))
			trail = append(trail, fmt.Sprintf("%d: live %q", i, live))

			want := newTerminal(width, height)
			for _, row := range printed {
				fmt.Fprint(want, row+"\r\n")
			}
			fmt.Fprint(want, strings.Join(live, "\r\n"))
			if got, want := term.looks(), want.looks(); !slices.Equal(got, want) {
				at := firstDifference(got, want)
				t.Fatalf("seed %d, step %d, row %d:\n%s\n\nwant:\n%s\n\n%s", seed, i, at, around(got, at), around(want, at), strings.Join(trail[max(0, len(trail)-6):], "\n"))
			}
		}
	}
}

func sampleLive(r *rand.Rand, width int, tabs bool) []string {
	live := []string{""}
	for range r.Intn(6) {
		row := sampleRow(r, width, tabs)
		if r.Intn(4) == 0 {
			row = "\x1b[48;5;235m " + strings.ReplaceAll(sampleRow(r, width-8, tabs), "\x1b[0m", "\x1b[0m\x1b[48;5;235m") + " \x1b[0m"
		}
		live = append(live, row)
	}
	return append(live, "footer")
}

func TestScreenWritesOnlyChangedRows(t *testing.T) {
	var out bytes.Buffer
	s := testScreen(t, &out, 80, 24, func() {})
	s.frame([]string{"", "first", "second", "third"})
	if frame := s.frame([]string{"", "first", "second", "third"}); frame != nil {
		t.Fatalf("nothing changed, but it wrote %q", frame)
	}
	frame := string(s.frame([]string{"", "first", "changed", "third"}))
	if strings.Contains(frame, "first") || !strings.Contains(frame, "changed") || strings.Contains(frame, "third") {
		t.Fatalf("frame = %q", frame)
	}
}

func TestScreenGivesTheTerminalBack(t *testing.T) {
	for _, onPage := range []bool{false, true} {
		term := newTerminal(60, 12)
		s := testScreen(t, term, 60, 12, func() {})
		s.focus, s.kitty, s.open, s.raw = true, true, true, func() {}
		fmt.Fprint(term, "$ ollama run\r\n")
		s.do(step{mode: s.modes(true)}, step{rows: []string{"Hello"}})
		s.draw([]string{"", "prompt", "footer"}, nil)
		if onPage {
			s.drain()
			s.do(step{page: 1, wheel: true})
			s.draw([]string{"a page"}, nil)
			s.drain()
			if term.main == nil || term.stack != 1 || !term.modes["1002"] {
				t.Fatal("the full screen didn't open with the wheel and its own keys")
			}
		}
		s.do(step{page: 0, rows: []string{"Last words"}})
		if onPage {
			s.waiting = slices.Insert(s.waiting, 0, step{page: -1})
		}
		s.release()
		s.release()
		if got := strings.Join(term.text(), "|"); got != "$ ollama run|Hello|Last words" {
			t.Errorf("left on screen: %q", got)
		}
		for _, mode := range []string{"1002", "1004", "1006", "2004", "2026"} {
			if term.modes[mode] {
				t.Errorf("mode %s stayed on", mode)
			}
		}
		if !term.modes["25"] || term.noWrap || term.stack != 0 || term.main != nil {
			t.Errorf("cursor shown %v, wraps %v, keys %d, full screen %v", term.modes["25"], !term.noWrap, term.stack, term.main != nil)
		}
	}
}

func TestPanicGivesTheTerminalBack(t *testing.T) {
	term := newTerminal(60, 12)
	s := testScreen(t, term, 60, 12, func() {})
	s.open, s.raw = true, func() {}
	s.do(step{mode: s.modes(true)})
	s.draw([]string{"", "prompt"}, nil)
	func() {
		defer func() {
			if recover() == nil {
				t.Error("the panic was swallowed")
			}
		}()
		onPanic := s.onPanic // As the goroutine of a turn gets it.
		defer onPanic()
		panic("boom")
	}()
	if !term.modes["25"] || term.modes["2004"] {
		t.Error("the terminal was left as it was")
	}
}

// In a tiny window a band can be as wide as the line.
func TestWideLetterClearsTheColumnItSkips(t *testing.T) {
	term := newTerminal(9, 6)
	s := testScreen(t, term, 9, 6, func() {})
	term.Write(s.frame([]string{"xxxxxxxxx", "xxxxxxxxx", "xxxxxxxxx"}))
	s.do(step{rows: []string{"日本日本日本"}})
	term.Write(s.frame([]string{"x"}))
	if got := strings.Join(term.text(), "|"); got != "日本日本|日本|x" {
		t.Fatalf("screen = %q", got)
	}
}

// Such a line can take more rows than the program knows the window has.
func TestLongLineInATallerWindow(t *testing.T) {
	live := []string{strings.Repeat("live words ", 5), strings.Repeat("live words ", 5), strings.Repeat(" ", 12) + "a footer"}
	for _, n := range []int{1, 10, 12, 40, 59} {
		term := newTerminal(60, 6)
		s := testScreen(t, term, 60, 6, func() {})
		term.Write(s.frame(live))
		term.resize(20, 40) // The program hasn't heard of it.
		s.do(step{rows: []string{strings.Repeat("some words ", n) + "$"}})
		term.Write(s.frame([]string{"a prompt"}))
		if got := strings.Join(term.text(), "\n"); !strings.Contains(got+"\n", "$\na prompt\n") {
			t.Fatalf("%d times:\n%s", n, got)
		}
	}
}

type partialWrite struct {
	io.Writer
	limit int
}

func (w partialWrite) Write(p []byte) (int, error) {
	n, _ := w.Writer.Write(p[:min(w.limit, len(p))])
	return n, io.ErrShortWrite
}

func TestRetryFinalFrame(t *testing.T) {
	for _, limit := range []int{0, 80} {
		w := session{app: "tmux", width: 80, height: 24}.open(t)
		w.write("Before")
		w.settle()
		w.write(" the end.\n\nLast line.")
		w.transcript.finish("", nil, w.state)
		w.turn = nil
		w.screen.out = partialWrite{w.term, limit}
		w.frame()
		w.screen.out = w.term
		w.settle()
		page := strings.Join(w.term.text(), "\n")
		if strings.Count(page, "Before") != 1 || !strings.Contains(page, "Before the end.\n\nLast line.") {
			t.Fatalf("write stopped at %d bytes: %q", limit, page)
		}
	}
}

type slowTerminal struct {
	mu   sync.Mutex
	open chan struct{}
	got  bytes.Buffer
}

func (s *slowTerminal) Write(p []byte) (int, error) {
	<-s.open
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.got.Write(p)
}

// A terminal that doesn't read must not stop anything. Old frames are skipped,
// finished text never is.
func TestSlowTerminal(t *testing.T) {
	out := &slowTerminal{open: make(chan struct{})}
	woken := make(chan struct{}, 10)
	s := testScreen(t, out, 80, 24, func() { woken <- struct{}{} })
	s.open = true
	if !s.ready(false) {
		t.Fatal("a quiet screen has to draw at once")
	}
	s.draw([]string{"frame 0"}, nil)
	var want []string
	start := time.Now()
	for i := range 100 {
		row := fmt.Sprintf("row %d", i)
		want = append(want, row)
		s.do(step{rows: []string{row}})
		if s.ready(true) {
			t.Fatal("drew while the last frame was still being written")
		}
	}
	if took := time.Since(start); took > time.Second {
		t.Fatalf("a slow terminal held things up for %v", took)
	}
	close(out.open)
	<-woken
	if !s.ready(false) {
		t.Fatal("a key that came during a frame waited longer than that frame")
	}
	s.draw([]string{"frame 100"}, nil)
	s.drain()
	term := newTerminal(80, 200)
	term.Write(out.got.Bytes())
	if got := term.text(); !slices.Equal(got, append(want, "frame 100")) {
		t.Fatalf("got %q", got)
	}
}

func TestFramesWaitTheirTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		woken := make(chan time.Time, 10)
		s := testScreen(t, &bytes.Buffer{}, 80, 24, func() { woken <- time.Now() })
		s.open = true
		if !s.ready(false) {
			t.Fatal("the first frame waited")
		}
		start := time.Now()
		s.draw([]string{"one"}, nil)
		s.drain()
		for range 2 { // It asks to be woken only once.
			if s.ready(false) {
				t.Fatal("the next frame didn't wait")
			}
		}
		if !s.ready(true) {
			t.Fatal("a key waited for the frame before it")
		}
		if s.ready(true) {
			t.Fatal("a burst of keys drew more than one frame")
		}
		if at := <-woken; at.Sub(start) < frameEvery {
			t.Fatalf("woken after %v", at.Sub(start))
		}
		time.Sleep(3 * frameEvery)
		if len(woken) > 0 {
			t.Fatal("a quiet screen kept a timer")
		}
	})
}
