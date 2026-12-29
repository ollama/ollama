package chat

import (
	"flag"
	"fmt"
	"math/rand"
	"regexp"
	"slices"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/cmd/tui"
)

// window is the program in a stand-in for a terminal.
type window struct {
	*chatModel
	term    *terminal
	app     string
	answers []string // what was written of each
	replies int
	heard   chan tea.Msg // what the terminal answered

	told       tea.WindowSizeMsg // the size the program can ask for
	news       bool              // the terminal has another one
	untold     bool              // and there's no message about it yet
	soon       bool              // and it's heard of before the next frame
	made, wide int               // what the last one was made for, and what the terminal was then
	behind     bool              // it has to take a frame before its size changes
	shrunk     bool              // something above the prompt did, so empty rows can hold it in place
	over       bool              // the live rows grew out of the window before the program could know
}

func openWindow(t *testing.T, app string, width, height int) *window {
	w := &window{app: app, term: newTerminal(width, height), answers: []string{""}, told: tea.WindowSizeMsg{Width: width, Height: height}}
	w.chatModel = &chatModel{ctx: t.Context(), layout: newLayout(80, 24), turn: testTurn(t), state: State{
		SessionState: SessionState{Model: "writer"}, Preferences: Preferences{WordWrap: true},
	}}
	w.screen, w.input, w.heard = testScreen(t, w.term, width, height, func() {}), &keyInput{}, make(chan tea.Msg, 1)
	w.input.send = func(msg tea.Msg) { w.heard <- msg }
	w.screen.open, w.screen.locate, w.screen.ask, w.screen.raw = true, true, w.input.ask, func() {}
	w.measure = func() tea.Msg { return w.told }
	w.input.atOnce = app != ""
	switch app {
	case "kitty":
		w.screen.kitty, w.term.kitty = true, true
	case "Ghostty":
		w.screen.wraps, w.term.counts = true, true
	case "VS Code":
		w.transcript.splits, w.screen.joins, w.term.xterm = true, true, true
	case "tmux":
		w.screen.tmux = true
		w.term.sticks, w.term.splits = true, true
	case "iTerm2":
		w.term.splits = true
	case "":
		w.term.anchors, w.screen.jumps = true, true
	}
	w.update(w.told)
	return w
}

func (w *window) frame() {
	w.draw()
	w.screen.drain()
}

func (w *window) event(payload agent.EventPayload) {
	w.update(streamFrame{delta: agent.Event{Payload: payload}})
}

func (w *window) write(text string) { w.do("write " + text) }

func (w *window) resize(width, height int) {
	w.do("place") // Nothing was on its way.
	w.term.resize(width, height)
	w.told = tea.WindowSizeMsg{Width: width, Height: height}
	w.update(w.told)
}

// lend gives the terminal to a program that prints something.
func (w *window) lend(prints string) {
	_ = handedOff{w.chatModel, func() error { fmt.Fprint(w.term, prints); return nil }}.Run()
	w.screen.raw() // It's the real terminal's.
	w.screen.raw = func() {}
}

// settle is for when nothing changed for a while.
func (w *window) settle() {
	for _, step := range []string{"place", "frame", "place", "frame", "still", "frame", "place", "frame", "place", "frame"} {
		w.do(step)
	}
}

// do takes one step of a session, and reports whether it can happen now.
func (w *window) do(step string) bool {
	t := &w.transcript
	step, what, _ := strings.Cut(step, " ")
	switch step {
	case "write":
		w.answers[len(w.answers)-1] += what
		w.event(&agent.MessageDelta{Content: what})
	case "think":
		w.event(&agent.ThinkingDelta{Thinking: what})
		w.shrunk = true
	case "use": // a tool, which ends the answer
		if w.soon {
			return false
		}
		w.answers = append(w.answers, "")
		w.event(&agent.ToolCallDetected{})
		w.event(&agent.ToolStarted{ToolName: what})
		w.event(&agent.ToolFinished{ToolName: what, Content: "output\nof it", ToolStatus: agent.ToolStatusDone})
		w.behind = true
	case "reply": // to a command
		t.commandText("reply")
		w.replies++
	case "thoughts": // show from now on, or don't
		showThinking(w.state.Snapshot(), !t.thinking).apply(w.chatModel)
	case "wrap": // words, or don't
		w.state.WordWrap = !w.state.WordWrap
		w.shrunk = true
	case "colors": // are different now
		t.recolor()
	case "reader": // opens
		if t.reader != nil {
			return false
		}
		t.openReader()
	case "esc":
		if t.reader == nil {
			return false
		}
		t.closeReader()
	case "size": // of the terminal: 80x24, or 80 if it stays as high
		width, height := 0, w.term.height
		fmt.Sscanf(what, "%dx%d", &width, &height)
		if w.behind || w.soon || !w.canBe(width, height) {
			return false
		}
		if w.soon = (w.app == "Ghostty" || w.app == "") && w.pushes(width, height); w.soon {
			if w.made != w.term.width || w.wide != w.term.width || w.news || w.untold {
				w.soon = false
				return false // It lets the program draw between two changes.
			}
			w.do("place") // Nothing was on its way.
		}
		w.term.resize(width, height)
		w.news, w.untold = true, true
	case "seen": // by the program, when it asks
		w.told, w.news = tea.WindowSizeMsg{Width: w.term.width, Height: w.term.height}, false
	case "told":
		w.update(w.told)
		w.untold = false
		w.behind = w.behind || t.live.tall == 0 // Some of them were pushed off.
	case "still": // nothing changed for a while
		w.update(resizedMsg(w.layout))
	case "place": // The terminal says where its cursor is.
		asked := slices.Contains(w.input.open, true)
		w.input.translate([]byte(w.term.answers))
		if w.term.answers = ""; asked && !slices.Contains(w.input.open, true) {
			w.update(<-w.heard)
		}
	case "silence": // It took too long for that.
		if t.redrawing != nil {
			return false
		}
		w.input.last = 0
		w.update(noAnswerMsg(w.questions))
	case "frame":
		if t.asked || w.news && w.soon || w.untold && w.app == "" && (t.stale || t.faded) && !t.unsure {
			return false
		}
		w.frame()
		w.made, w.wide = w.screen.width, w.term.width
		w.behind, w.soon, w.over = false, false, w.over || w.news && len(w.screen.live) > w.term.height
	default:
		panic("no such step: " + step)
	}
	return true
}

// pushes reports whether some of the live rows won't fit.
func (w *window) pushes(width, height int) bool {
	t := *w.term
	t.rows = slices.Clone(t.rows)
	t.resize(width, height)
	return t.pushed
}

// canBe reports whether the terminal can change to a size. If the live rows don't fit
// it, some are pushed into the scrollback, where they stay. Nothing can be done about that
// if there are more of them than the window shows, as with a very long table, or in a
// terminal that can tell of its size late. tmux and iTerm2 do that. In Terminal they go
// away once they're back, but only if it's sure how many there are. TestShorterWindowInTerminal
// has those cases.
func (w *window) canBe(width, height int) bool {
	t := &w.transcript
	if w.screen.full {
		return true
	}
	if w.app == "kitty" || w.app == "VS Code" || w.app == "Ghostty" && t.live.tall > 0 {
		return true
	}
	return !w.pushes(width, height)
}

var (
	numbered   = regexp.MustCompile(`q\d{3}`)
	halfNumber = regexp.MustCompile(`q\d{0,2}$`)
	sampleWord = regexp.MustCompile(`\b(the|its|answer|while|arrives)\b`)
	others     = regexp.MustCompile(`reply|Edited|Ran|output|ofit|(a?thought)+`) // what can come in the middle of one
)

// wrong compares the terminal with what was written. The numbers in it tell.
func (w *window) wrong() string {
	live := len(w.transcript.live.lines)
	switch {
	case w.news, w.screen.full, w.transcript.look != nil, w.transcript.leftovers(), w.transcript.redrawing != nil, w.transcript.broken != nil, w.transcript.live.tall < live, w.layout.columns < w.layout.width:
		return "" // Not everything is on the screen.
	case w.transcript.rows > w.term.height:
		return fmt.Sprintf("%d live rows in a window of %d", w.transcript.rows, w.term.height)
	case !w.shrunk && w.layout.columns >= 40 && w.transcript.rows > live+14:
		return fmt.Sprintf("too tall: %d rows for %d of text", w.transcript.rows, live)
	}
	return w.wrongIn(w.term.text())
}

func (w *window) wrongIn(rows []string) string {
	var shows []string // where nothing wraps
	a := &w.transcript.live.answer
	for i, text := range w.answers {
		text = tui.TerminalText(text)
		if i == len(w.answers)-1 && !a.raw {
			text = strings.TrimSuffix(text, a.text+tui.TerminalText(a.held))
		}
		shows = append(shows, rowTexts(answerBlock(text, w.state.WordWrap).lay(1000, 0))...)
	}
	// Keep the last line marked as unfinished, even inside a list or quote.
	if !a.raw && a.code == nil {
		shows = append(shows, rowTexts(answerRenderer(1000).lay(a.lines))...)
	}
	want := numbered.FindAllString(ansi.Strip(strings.Join(shows, " ")), -1)
	all := ansi.Strip(words(rows))
	got := numbered.FindAllString(others.ReplaceAllString(all, ""), -1)
	if strings.Contains(strings.Join(w.answers, ""), "|") { // In a table, the order depends on how wide it is. And what can be its header waits for the next line.
		coming := w.transcript.live.answer.text + w.transcript.live.answer.more
		want = slices.DeleteFunc(want, func(n string) bool { return strings.Contains(coming, n) && !slices.Contains(got, n) })
		slices.Sort(want)
		slices.Sort(got)
	}
	switch {
	case slices.Equal(got, want):
	case len(slices.Compact(slices.Sorted(slices.Values(got)))) < len(want):
		return "lost: " + strings.Join(got, " ")
	default:
		return "repeated: " + strings.Join(got, " ")
	}
	if n := strings.Count(all, "thequestion"); n != 1 {
		return fmt.Sprintf("the question is there %d times", n)
	}
	if n := strings.Count(all, "reply"); w.transcript.done == len(w.transcript.blocks) && n != w.replies {
		return fmt.Sprintf("%d of %d replies", n, w.replies)
	}
	return ""
}

// session is all that happens in a window. See do for the steps.
type session struct {
	app           string
	width, height int
	shell         int  // rows above it
	cleared       bool // the screen was, so there's older text above and empty rows below
	pulls, raw    bool // the terminal takes rows back from the scrollback, and nothing is formatted
	steps         []string
}

func (s session) open(t *testing.T) *window {
	w := openWindow(t, s.app, s.width, s.height)
	w.term.pulls, w.state.WordWrap = s.pulls || s.app == "", !s.raw
	if s.cleared {
		fmt.Fprint(w.term, strings.Repeat("older\r\n", s.height+20)+"\x1b[H\x1b[J")
	}
	fmt.Fprint(w.term, strings.Repeat("shell\r\n", s.shell))
	w.transcript.user("the question")
	w.do("frame")
	w.do("place")
	return w
}

// play returns what's wrong after one of the steps, or at the end.
func (s session) play(t *testing.T) string {
	w := s.open(t)
	for i, step := range s.steps {
		if !w.do(step) {
			continue
		}
		if w.over {
			return ""
		}
		if step == "frame" {
			if wrong := w.wrong(); wrong != "" {
				return fmt.Sprintf("%s\nafter step %d\n%s", wrong, i, strings.Join(w.term.text(), "\n"))
			}
		}
	}
	return w.end()
}

// end finishes the answer, and returns what's wrong then.
func (w *window) end() string {
	for _, step := range []string{"seen", "told", "place", "frame", "esc", "place", "frame"} {
		w.do(step)
	}
	w.transcript.finish("", nil, w.state)
	w.turn = nil
	w.settle()
	if w.transcript.leftovers() { // They go away once all of them are on the screen.
		w.resize(w.term.width, len(w.term.rows))
		w.settle()
	}
	for where, rows := range map[string][]string{"on the terminal": w.term.text(), "in the reader": w.transcript.all(w.layout)} {
		if wrong := w.wrongIn(rows); wrong != "" {
			return fmt.Sprintf("%s\n%s at the end\n%s", wrong, where, strings.Join(rows, "\n"))
		}
	}
	return ""
}

// shrink leaves out what isn't needed for something to go wrong.
func (s session) shrink(t *testing.T) session {
	what, _, _ := strings.Cut(s.play(t), " ")
	try := func(steps []string) bool {
		less := s
		less.steps = steps
		if wrong, _, _ := strings.Cut(less.play(t), " "); wrong != what {
			return false
		}
		s = less
		return true
	}
	for size, again := len(s.steps), true; again || size > 1; {
		if !again {
			size /= 2
		}
		again = false
		for i := 0; i+size <= len(s.steps); {
			if try(slices.Concat(s.steps[:i], s.steps[i+size:])) {
				again = true
			} else {
				i++
			}
		}
	}
	for i := range s.steps { // Half of the text can do too.
		for _, cut := range []func(text string, half int) string{
			func(text string, half int) string { return text[half:] },
			func(text string, half int) string { return text[:half] },
		} {
			for {
				text, ok := strings.CutPrefix(s.steps[i], "write ")
				steps := slices.Clone(s.steps)
				if steps[i] = "write " + strings.ToValidUTF8(cut(text, len(text)/2), ""); !ok || len(text) < 2 || !try(steps) {
					break
				}
			}
		}
	}
	return s
}

var sessions = flag.Int("sessions", 0, "how many TestSizeChangesAtRandom tries")

// randomSession writes answers in a window that keeps changing size, and gets as narrow as
// told. It returns what's wrong, and what happened until then.
func randomSession(t *testing.T, seed int64, narrow int) (string, session) {
	r := rand.New(rand.NewSource(seed))
	oneIn := func(n int) bool { return r.Intn(n) == 0 }
	width, height := 50+r.Intn(70), 10+r.Intn(26)
	s := session{
		app: []string{"kitty", "Ghostty", "VS Code", "tmux", "iTerm2", ""}[r.Intn(6)], width: width, height: height,
		shell: r.Intn(height), cleared: oneIn(3), pulls: oneIn(2), raw: oneIn(8),
	}
	w := s.open(t)
	w.term.anchors, w.screen.jumps = false, false // Terminal can leave a copy if this happens while words come.
	do := func(step string) bool {
		s.steps = append(s.steps, step)
		return w.do(step)
	}
	kind := r.Intn(8)
	text, n := "", 0
	number := func() string { n++; return fmt.Sprintf("q%03d", n-1) }
	late, slow := 0, 0 // how long a new size takes, and how long the terminal takes no frame
	quiet, still := []int{100, 30}[r.Intn(2)], 2+r.Intn(8)
	for range 150 {
		if text == "" {
			text = numberedText(r, kind, number)
		}
		if !oneIn(3) {
			do("place")
		}
		cut := min(len(text), 1+r.Intn(40))
		for cut < len(text) && halfNumber.MatchString(text[:cut]) {
			cut++
		}
		do("write " + text[:cut])
		text = text[cut:]
		switch r.Intn(quiet) {
		case 0, 1:
			do("reply") // in the middle of a paragraph
		case 2, 3:
			do("use " + []string{"bash", "edit"}[r.Intn(2)])
		case 4:
			do("think " + strings.Repeat([]string{"a thought ", "a thought\n"}[r.Intn(2)], r.Intn(30)))
		case 5, 6:
			do("thoughts")
		case 7:
			do("colors")
		case 8:
			slow = r.Intn(8)
		case 15:
			do("wrap")
		case 9:
			do("reader")
		case 10, 11, 12, 13, 14:
			if w.transcript.reader != nil {
				do("esc")
			}
		}
		if oneIn(still) {
			for range 2 { // A redraw that's under way gets there first.
				if slow == 0 || s.app == "" || s.app == "tmux" {
					do("place")
					do("frame")
				}
			}
			to, h := min(max(40, width+r.Intn(61)-30), 130), min(max(10, height+r.Intn(11)-5), 40)
			if seed%3 == 0 && oneIn(3) && !w.transcript.unsure {
				to = narrow + r.Intn(12)
			}
			from := w.term.width
			if do(fmt.Sprintf("size %dx%d", to, h)) {
				if width, height, late = to, h, r.Intn(3); w.transcript.unsure {
					late = r.Intn(5)
				}
			} else if s.app == "iTerm2" && w.state.WordWrap && len(w.answers) == 1 && kind < 5 && h >= 26 && from >= 40 && 2*to >= from && !w.transcript.unsure && !w.behind && w.transcript.live.thinking.Len() == 0 {
				return fmt.Sprintf("too much is live to go from %d to %dx%d:\n%s", from, to, h, strings.Join(w.screen.live, "\n")), s
			}
		}
		if late--; late < 0 && w.news {
			if do("seen"); oneIn(2) && slow == 0 {
				do("frame") // before the news of it
			}
			do("told")
		}
		if oneIn(4) {
			do("still")
		}
		if slow > 0 {
			slow--
			continue
		}
		if oneIn(20) {
			do("silence")
		}
		if !do("frame") {
			continue
		}
		if w.over {
			return "", s
		}
		if wrong := w.wrong(); wrong != "" {
			return fmt.Sprintf("%s\nin %q, kind %d\n%s", wrong, s.app, kind, strings.Join(w.term.text(), "\n")), s
		}
	}
	if wrong := w.end(); !w.over {
		return wrong, s
	}
	return "", s
}

// numberedText is the next piece of an answer.
func numberedText(r *rand.Rand, kind int, number func() string) string {
	some := func() string { return number() + " with " + strings.Repeat("some words ", r.Intn(12)) }
	switch kind {
	case 0:
		return some() + "\n\n"
	case 1:
		return "- " + some() + "\n"
	case 2:
		first := number()
		if first == "q000" {
			first = "```\n" + first
		}
		return first + " = " + strings.Repeat("code ", r.Intn(24)) + "\n"
	case 3, 4: // A long paragraph, or a long item of a list.
		text := some() + "**bold**, and `code`. "
		if r.Intn(12) == 0 {
			text += "\n\n" + []string{"", "- "}[kind-3]
		}
		return text
	}
	lines := strings.SplitAfter(sampleAnswer(r, true), "\n")
	for i, line := range lines {
		if i+1 < len(lines) && strings.Contains(lines[i+1], "|---") {
			continue // A narrow table repeats its header.
		}
		lines[i] = sampleWord.ReplaceAllStringFunc(line, func(string) string { return number() })
	}
	return strings.Join(lines, "")
}
