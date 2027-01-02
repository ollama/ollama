package chat

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

// A transcript spans turns. Only liveResponse is replaced on every submit.
type transcript struct {
	lastAnswer string
	tokens     int
	tally      tally
	estimated  bool
	live       liveResponse
	last       *lastView
	reader     *reader
	page       *textPage

	blocks    []block
	steps     []step // for the next frame
	redrawing *redraw
	half      bool    // the prompt still has to follow the last one
	broken    *redraw // it went wrong
	done      int     // how many blocks were printed
	thinking  bool    // is part of the conversation, not only of the reader
	first     bool    // The conversation starts right under the command that opened it.
	stale     bool    // what's printed has to be drawn again
	size      layout
	splits    bool // VS Code ends a line if the rest of it is cleared
	position       // of the live view
	look      *look
	given     *placeMsg // where the live view was when another program got the terminal
	resized   bool      // text on screen needs the new width
	faded     bool      // text on screen needs its new colors
	echoed    bool      // the last message was a command
	wipe      bool      // clear the screen before the next print
	waiting   bool      // for an answer
}

type liveResponse struct {
	verifying  bool
	running    *chatEntry // the step in progress
	output     string     // of that
	status     string     // what goes on other than thinking, in a word
	word       string     // the one that shows, unless words came last
	doing      string     // the one that's true now, and since when
	doingSince time.Time
	reading    int // new tokens in the request, until the model starts to answer
	liveText
	since     time.Time // the last words, or when the word that shows began
	approvals map[string]toolApproval
	reached   int  // how far down the prompt came
	held      bool // It doesn't go back up from there.
}

// The rows and their source travel together, even when another stream begins.
type liveText struct {
	thinking   strings.Builder // what isn't printed yet
	thought    *answerPart     // what's printed of the line it goes on with
	answer     liveAnswer
	apart      bool // something else was printed in the middle of it
	lines      []string
	thoughtEnd []int // where the first rows end in the line of thinking
	ends       []int // where in the answer the last of those end
	top, tall  int   // first row of text and how many of its rows show
	clipped    bool  // The last frame had no room for all of them.
}

// lastView keeps the source of the rows still on the terminal when a stream
// ends between frames. A resize can still move them into scrollback. Finish
// them at the next draw, ahead of anything that arrived in the meantime.
type lastView struct {
	at   int
	wrap bool
	text transcript
}

func (m *transcript) holdView(wrap bool) bool {
	l := &m.live
	if l.tall == 0 {
		return false
	}
	v := &lastView{at: len(m.blocks), wrap: wrap}
	t := &v.text
	t.size, t.thinking, t.done = m.size, m.thinking, m.done
	t.blocks = m.blocks[:v.at:v.at]
	// Builders can't be moved after a write. The complete answer is
	// already in lastAnswer. Only the unfinished thought needs its text.
	thought := l.thinking.String()
	l.thinking.Reset()
	l.answer.all.Reset()
	t.live.liveText, l.liveText = l.liveText, liveText{}
	t.live.thinking.WriteString(thought)
	m.last = v
	return true
}

func (m *transcript) finishView(sent []sent) {
	v := m.last
	if v == nil {
		return
	}
	m.last = nil
	t := &v.text
	later := m.blocks[v.at:]
	if t.done == m.done {
		// No resize took ownership of these blocks. Keep just the new
		// ones aside so ending the stream needn't copy the conversation.
		later = slices.Clone(later)
		t.blocks = m.blocks[:v.at]
	}
	t.think()
	if t.live.answer.begun {
		t.end(v.wrap)
	}
	// A queued message can start before the previous frame is drawn.
	for i := len(sent) - 1; i >= 0 && sent[i].blocks >= v.at; i-- {
		sent[i].blocks += len(t.blocks) - v.at
	}
	m.blocks = append(t.blocks, later...)
	m.done, m.faded = t.done, m.faded || t.faded
}

// say shows a word for what goes on now, without waiting to see if it lasts.
func (r *liveResponse) say(word string) {
	r.status, r.word, r.since = word, word, time.Now()
}

func (r *liveResponse) recordApproval(id string, a toolApproval) {
	if id == "" {
		return
	}
	if r.approvals == nil {
		r.approvals = make(map[string]toolApproval)
	}
	r.approvals[id] = a
}

func plain(text string) block {
	lines := strings.Split(strings.Trim(text, "\n"), "\n")
	return block{lay: func(width, from int) (rows []rowAt) {
		for i := from; i < len(lines) && text != ""; i++ {
			for _, row := range strings.Split(ansi.Wrap(lines[i], width, ""), "\n") {
				rows = append(rows, rowAt{text: row, end: i + 1})
			}
		}
		return rows
	}}
}

// fixed is for rows that don't depend on the width.
func fixed(rows []string) block {
	return block{lay: func(_, from int) []rowAt { return fixedRows(rows)[from:] }}
}

func (m *transcript) printBlock(text string) { m.add(plain(text)) }

// load returns where each message from the person starts.
func (m *transcript) load(messages []api.Message, wordWrap bool) (starts []sent) {
	m.closeReader()
	m.closePage()
	m.print() // An answer can still be on its way to the scrollback.
	*m = transcript{size: m.size, steps: m.steps, splits: m.splits, position: m.position, thinking: m.thinking, first: m.height == 0}
	for _, entry := range entriesFromMessages(messages) {
		if entry.role == "user" {
			starts = append(starts, sent{blocks: len(m.blocks), lastAnswer: m.lastAnswer})
		}
		m.blocks = append(m.blocks, m.loadedBlock(entry, wordWrap))
		if entry.role == "assistant" {
			m.lastAnswer = entry.content
		}
	}
	return starts
}

func (m *transcript) user(raw string) {
	m.live.held = false
	text := tui.TerminalText(raw)
	m.echoed = strings.HasPrefix(text, "/")
	m.add(userBlock(text))
}

func (m *transcript) commandText(text string) {
	reply := plain(tui.TerminalText(text))
	if m.echoed {
		reply.gap = noRow
	}
	m.add(reply)
}

func (m *transcript) finish(text string, err error, s State) {
	m.flush(s)
	m.live = liveResponse{reached: m.live.reached, held: m.live.held}
	if m.waiting && err == nil {
		m.printBlock(gray.Render("No answer."))
	}
	m.waiting = false
	if text != "" {
		m.commandText(text)
	}
	if err == nil {
		return
	}
	message := tui.TerminalText("Error: " + err.Error())
	if errors.Is(err, context.Canceled) {
		message = gray.Render("Stopped.")
	} else if auth := (api.AuthorizationError{}); errors.As(err, &auth) {
		message = "Sign in to use cloud models: run ollama signin, then try again."
	} else if rest, ok := strings.CutPrefix(message, "Error: "); ok {
		message = bad.Render("Error:") + " " + rest
	}
	m.printBlock(message)
}

// recolor draws what's on screen again, and forgets rows with the old colors.
func (m *transcript) recolor() {
	m.faded = true
	m.live.answer.laid = laidOut{}
	m.reader.again()
}

// reflow lays out what's still being written. Only what fits is needed.
func (m *transcript) reflow() {
	width, limit := m.size.text(), m.size.height
	m.live.lines, m.live.thoughtEnd, m.live.ends = nil, nil, nil
	if m.thinking {
		rows := m.liveThought(width)
		m.live.lines, m.live.thoughtEnd = rowTexts(rows), rowEnds(rows)
	}
	if m.live.answer.begun {
		rows := m.live.answer.rows(width, limit)
		if len(rows) == 0 {
			rows = []rowAt{emptyRow} // Where the next words start.
		}
		m.live.lines, m.live.ends = append(m.live.lines, rowTexts(rows)...), rowEnds(rows)
	}
}

func answerBlock(text string, wordWrap bool) block {
	if !wordWrap {
		return fixed(strings.Split(strings.Trim(text, "\n"), "\n"))
	}
	return block{lay: func(width, from int) []rowAt {
		r := answerRenderer(width)
		r.from = from
		rows := between(r.lay(mdLines(strings.TrimRight(text, "\n"))), from, math.MaxInt)
		if from == 0 {
			rows = trimEmpty(rows)
		}
		return rows
	}}
}

// The screen can skip any unchanged row. Each row must reset its own style.
func styledRows(text string, width int, style lipgloss.Style) []string {
	lines := strings.Split(ansi.Hardwrap(text, width, true), "\n")
	for i, line := range lines {
		lines[i] = style.Render(line)
	}
	return lines
}

func (m *transcript) flush(s State) {
	answer := m.live.answer.all.String()
	if answer != "" {
		if strings.TrimSpace(answer) != "" {
			m.waiting = false
		}
		m.lastAnswer = answer
	}
	if m.holdView(s.WordWrap) {
		return
	}
	m.think()
	m.live.lines, m.live.thoughtEnd, m.live.ends = nil, nil, nil
	if answer != "" {
		m.end(s.WordWrap)
	}
	m.live.answer = liveAnswer{}
}

func (m *transcript) event(e agent.Event, s State) {
	switch data := e.Payload.(type) {
	case *agent.VerificationStarted:
		m.live.verifying = true
		m.flush(s)
	case *agent.VerificationComplete:
		m.flush(s)
		m.printBlock(chatMetaStyle.Render("Verified."))
	case *agent.ThinkingDelta:
		m.live.reading = 0
		m.live.status = ""
		m.tally.runes += utf8.RuneCountInString(data.Thinking)
		if !s.SuppressThinking {
			m.addThinking(data.Thinking)
		}
		if m.thinking && strings.TrimSpace(data.Thinking) != "" {
			m.live.since, m.live.word = time.Now(), ""
		}
	case *agent.MessageDelta:
		m.live.reading = 0
		if m.live.answer.all.Len() == 0 && !m.holdView(s.WordWrap) {
			m.think()
		}
		m.live.answer.add(data.Content)
		m.live.status = ""
		if strings.TrimSpace(data.Content) != "" && !m.unseen(data.Content) {
			m.live.since, m.live.word = time.Now(), ""
		}
		m.tally.runes += utf8.RuneCountInString(data.Content)
	case *agent.MetricsEvent:
		if data.Metrics != nil {
			m.tokens = data.Metrics.PromptEvalCount + data.Metrics.EvalCount
			m.estimated = false
			if s.Verbose {
				m.flush(s)
				m.add(fixed(renderMetricsLines(data.Metrics, m.size.width)))
			}
		}
	case *agent.ToolCallDetected:
		m.live.reading = 0
		m.live.status = "Checking"
		m.flush(s)
	case *agent.ToolStarted:
		m.live.status = "Running"
		m.live.running = &chatEntry{
			role: "tool", detail: data.ToolName, args: data.Args, status: agent.ToolStatusRunning, dir: s.Dir, started: time.Now(),
		}
		m.live.output = ""
	case *agent.ToolOutput:
		m.live.output += strings.ToValidUTF8(data.Content, "�")
		if over := len(m.live.output) - outputKept; over > outputKept {
			m.live.output = strings.ToValidUTF8(strings.Clone(m.live.output[over:]), "")
		}
	case *agent.ToolFinished:
		m.waiting = true
		m.live.status = ""
		started, took := time.Now(), time.Duration(0)
		if m.live.running != nil {
			started = m.live.running.started
			took = time.Since(started)
		}
		m.live.running, m.live.output = nil, ""
		entry := newChatEntry(chatEntry{
			role: "tool", content: strings.TrimSpace(data.Content), detail: data.ToolName,
			status: data.ToolStatus, args: data.Args, approval: m.live.approvals[data.ToolCallID],
			dir: s.Dir, started: started, took: took,
		})
		delete(m.live.approvals, data.ToolCallID)
		m.add(stepBlock(entry))
	case *agent.ApprovalReviewed:
		if data.Review == nil {
			return
		}
		for _, id := range data.ToolCallIDs {
			// On escalation, the user has already answered the approval prompt.
			a := m.live.approvals[id]
			a.review = data.Review
			m.live.recordApproval(id, a)
		}
		if s.Verbose || data.Review.Outcome != "allow" {
			m.printBlock(strings.Join(reviewLines(data.Review, m.size.text()), "\n"))
		}
	case *agent.CompactionStarted:
		m.live.say("Compacting") // It takes a while.
		m.tally = tally{}
		m.flush(s)
	case *agent.CompactionProgress:
		m.tally.shown = data.Tokens
	case *agent.Compacted:
		m.live.status, m.tally = "", tally{}
		m.compacted(Compaction{Summary: data.Content, Stats: data.CompactionStats}, "Automatic")
	case *agent.CompactionSkipped:
		m.live.status = ""
		m.printBlock(tui.TerminalText(data.Content))
	case *agent.ModelRetry:
		m.live.say("Retrying")
	}
}

// unseen reports whether new words can't show yet. A line of code waits until it's complete, and
// what doesn't fit the window until there's room.
func (m *transcript) unseen(text string) bool {
	live := &m.live
	if a := &live.answer; a.code != nil && !a.raw {
		return live.word != "" || !strings.Contains(text, "\n")
	}
	return live.clipped
}

const outputKept = 8 << 10 // of a command that's running, whose last rows show

// visibleLines keeps a prefix of what's being written. A suffix without the
// rows above it could get into scrollback ahead of them on the next resize.
func (m *transcript) visibleLines(wait string, available int) []string {
	var below []string
	add := func(row string) {
		if len(m.live.lines)+len(below) > 0 {
			below = append(below, "")
		}
		below = append(below, row)
	}
	if step := m.live.running; step != nil {
		add(stepLine(*step, m.size.text(), ""))
	}
	if wait != "" {
		add(wait)
	}
	below = below[max(0, len(below)-available):]
	m.live.tall = min(len(m.live.lines), available-len(below))
	m.live.clipped = m.live.tall < len(m.live.lines)
	if a := &m.live.answer; m.live.clipped && a.table != nil && !a.table.grows {
		a.table.grow()
		a.laid = laidOut{}
	}
	return slices.Concat(m.live.lines[:m.live.tall], below)
}

// aboveLive is the space between what's printed and the live rows.
func (m *transcript) aboveLive() []string {
	live := &m.live
	if m.first && m.height == 0 {
		return nil
	}
	if live.running != nil && len(live.lines) == 0 {
		for _, b := range slices.Backward(m.blocks[:m.done]) {
			if len(b.printed) > 0 {
				if b.step && !b.past {
					return nil
				}
				break
			}
		}
	}
	if m.thinking && live.thinking.Len() > 0 && len(live.lines) > 0 {
		return m.aboveThought().rows()
	}
	if live.apart {
		return oneRow.rows()
	}
	return live.answer.gap.rows()
}

func (m *transcript) loadedBlock(e chatEntry, wordWrap bool) block {
	switch e.role {
	case "thinking":
		return thoughtBlock(strings.TrimSpace(e.content))
	case "tool":
		return stepBlock(e)
	case "compaction_summary":
		return summaryBlock(e)
	case "user":
		return userBlock(e.content)
	case "assistant":
		return answerBlock(e.content, wordWrap)
	}
	return plain(e.content)
}

func countOf(n int, noun string) string { return formatInteger(n) + " " + noun + pluralSuffix(n) }
