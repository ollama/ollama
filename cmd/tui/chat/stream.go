package chat

import (
	"context"
	"errors"
	"fmt"
	"math"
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
	history    *historyView
	page       *textPage

	blocks     []block
	steps      []step // for the next frame
	redrawing  *redraw
	half       bool    // the prompt still has to follow the last one
	broken     *redraw // it went wrong
	done       int     // how many blocks were printed
	show       showing
	stale      bool // what's printed has to be drawn again
	size       layout
	wrapsBands bool // Ghostty wraps the color of a band like text
	splits     bool // VS Code ends a line if the rest of it is cleared
	position        // of the live view
	resized    bool // text on screen needs the new width
	faded      bool // text on screen needs its new colors
	echoed     bool // the last message was a command
	erase      int  // rows to clear before the next print
	wipe       bool // clear the screen before the next print
	waiting    bool // for an answer
}

type liveResponse struct {
	explored       []chatEntry
	verifying      bool
	status, output string
	running        *chatEntry // the step in progress
	word           string     // what a wait is called on screen
	doing          string     // what the model is doing
	doingSince     time.Time
	reading        int // new tokens in the request, until the model starts to answer
	thinking       liveThoughts
	answer         liveAnswer
	apart          bool      // something else was printed in the middle of it
	since          time.Time // the last words, or when the model was asked
	approvals      map[string]toolApproval
	lines          []string
	ends           []int // where in the answer the last of those end
	tall           int   // rows of the live view down to the last of those, if they all show
	reached        int   // how far down the answer came
	held           bool  // that is known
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
			for _, row := range strings.Split(ansi.Hardwrap(lines[i], width, true), "\n") {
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
func (m *transcript) load(messages []api.Message, wordWrap bool, before ...block) (starts []sent) {
	m.print() // An answer can still be on its way to the scrollback.
	*m = transcript{size: m.size, steps: m.steps, wrapsBands: m.wrapsBands, splits: m.splits, position: m.position, show: m.show, blocks: before}
	for _, entry := range entriesFromMessages(messages) {
		if last := len(m.blocks) - 1; entry.folds() && last >= 0 && m.blocks[last].steps != nil {
			m.blocks[last].steps = append(m.blocks[last].steps, entry)
			continue
		}
		if entry.role == "user" {
			starts = append(starts, sent{blocks: len(m.blocks), lastAnswer: m.lastAnswer})
		}
		m.blocks = append(m.blocks, loadedBlock(entry, wordWrap))
		if entry.role == "assistant" {
			m.lastAnswer = entry.content
		}
	}
	return starts
}

func (m *transcript) user(raw string) {
	text := tui.TerminalText(raw)
	if m.echoed = strings.HasPrefix(text, "/"); m.echoed {
		m.add(plain(gray.Render(text)))
		return
	}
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
	m.settle()
	m.live = liveResponse{}
	if m.waiting && err == nil {
		m.printBlock(gray.Render("No answer"))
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
		message = gray.Render("Stopped")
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
	m.live.answer.table, m.live.answer.laid = nil, laidOut{}
	m.live.thinking.rows, m.live.thinking.read = nil, 0
}

// reflow lays out what's still being written. Only what fits is needed.
func (m *transcript) reflow(s State) {
	width, limit := m.size.width-gutter, m.size.height
	m.live.lines, m.live.ends = nil, nil
	if m.live.thinking.all.Len() > 0 && !s.HideThinking && !s.SuppressThinking {
		m.live.lines = m.live.thinking.lines(width, limit)
	}
	if m.live.answer.all.Len() > 0 {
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

// think keeps finished thinking with the steps around it.
func (m *transcript) think() {
	if text := m.live.thinking.all.String(); strings.TrimSpace(text) != "" {
		m.live.explored = append(m.live.explored, chatEntry{role: "thinking", content: text})
	}
	m.live.thinking = liveThoughts{}
}

func (m *transcript) flush(s State) {
	m.think()
	m.live.lines, m.live.ends = nil, nil
	if answer := m.live.answer.all.String(); answer != "" {
		if strings.TrimSpace(answer) != "" {
			m.waiting = false
		}
		m.lastAnswer = answer
		m.end(s.WordWrap)
	}
	m.live.answer = liveAnswer{}
}

func (m *transcript) event(e agent.Event, s State) {
	switch data := e.Payload.(type) {
	case *agent.VerificationStarted:
		m.live.verifying = true
		m.live.status = "Verifying…"
		m.flush(s)
	case *agent.VerificationComplete:
		m.live.status = ""
		m.flush(s)
		m.printBlock(chatMetaStyle.Render("✓ Verification complete"))
	case *agent.ThinkingDelta:
		m.live.reading = 0
		if !m.live.verifying {
			m.live.status = "Thinking…"
		}
		m.tally.runes += utf8.RuneCountInString(data.Thinking)
		if !s.SuppressThinking {
			m.live.thinking.all.WriteString(data.Thinking)
		}
	case *agent.MessageDelta:
		m.live.reading = 0
		m.live.status = ""
		if m.live.answer.all.Len() == 0 {
			m.think()
			m.settle()
		}
		m.live.answer.add(data.Content)
		if strings.TrimSpace(data.Content) != "" {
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
		m.live.status = "Checking permissions…"
		m.flush(s)
	case *agent.ToolStarted:
		m.live.status = "Running…"
		m.live.running = &chatEntry{
			role: "tool", detail: data.ToolName, args: data.Args, status: agent.ToolStatusRunning, dir: s.Dir, started: time.Now(),
		}
		m.live.output = ""
	case *agent.ToolOutput:
		m.live.output += tui.TerminalText(data.Content)
		if over := len(m.live.output) - outputKept; over > outputKept {
			m.live.output = strings.ToValidUTF8(strings.Clone(m.live.output[over:]), "")
		}
	case *agent.ToolFinished:
		m.waiting = true
		m.live.status = "Working…"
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
		if entry.folds() {
			m.live.explored = append(m.live.explored, entry)
			return
		}
		m.add(block{step: &entry})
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
			m.printBlock(strings.Join(reviewLines(data.Review, m.size.width), "\n"))
		}
	case *agent.CompactionStarted:
		m.live.status = "Compacting context…"
		m.flush(s)
	case *agent.CompactionProgress:
		m.live.status = fmt.Sprintf("Compacting context… %d tokens", data.Tokens)
	case *agent.Compacted:
		m.live.status = "Working…"
		m.compacted(Compaction{Summary: data.Content, Stats: data.CompactionStats}, "Automatic")
	case *agent.CompactionSkipped:
		m.live.status = "Working…"
		m.printBlock(tui.TerminalText(data.Content))
	case *agent.ModelRetry:
		m.live.status = fmt.Sprintf("Retrying in %d s…", data.RetryDelayMs/1000)
	}
}

const outputKept = 8 << 10 // of a command that's running, whose last rows show

// outputTail is what a longer command is printing. A quick one's output would
// only flash by.
func (m *transcript) outputTail(width int) []string {
	if m.live.running == nil || time.Since(m.live.running.started) < 2*time.Second {
		return nil
	}
	output := strings.TrimSpace(ansi.Strip(m.live.output))
	if output == "" {
		return nil
	}
	rows := strings.Split(strings.ReplaceAll(output, "\t", "    "), "\n")
	rows = rows[max(0, len(rows)-3):]
	for i, row := range rows {
		rows[i] = "  " + gray.Render(ansi.Truncate(strings.TrimSpace(row), width-2, "…"))
	}
	return rows
}

func (m *transcript) visibleLines(width, available int, now *chatEntry) []string {
	var lines []string
	scroll := 0
	if m.history != nil {
		lines, scroll = m.history.lines, m.history.scroll
	} else {
		steps, words := m.live.explored, m.live.lines
		steps = steps[max(0, len(steps)-2*available):] // More can't fit.
		if last := len(steps) - 1; now == nil && len(words) == 0 && last >= 0 && steps[last].role == "tool" && !m.show.output {
			steps, now = steps[:last], &steps[last] // It stands apart until the next one, so nothing moves.
		}
		add := func(rows ...string) {
			if len(lines) > 0 && len(rows) > 0 {
				lines = append(lines, "")
			}
			lines = append(lines, rows...)
		}
		add(rowTexts(groupRows(steps, width-gutter, m.show, true))...)
		add(words...)
		m.live.tall = len(lines)
		if now != nil {
			add(stepLine(*now, width-gutter, true))
			if m.show.output {
				lines = append(lines, m.outputTail(width-gutter)...)
			}
		}
		lines = hang(lines)
	}
	end := clamp(len(lines)-scroll, min(available, len(lines)), len(lines))
	if end > available {
		m.live.tall = 0
	}
	// The caller appends editor rows. Do not let append overwrite scrolled content.
	return lines[max(0, end-available):end:end]
}
