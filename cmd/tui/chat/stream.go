package chat

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"

	tea "github.com/charmbracelet/bubbletea"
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

	blocks   []block
	done     int // how many blocks were printed
	show     showing
	stale    bool // a toggle is waiting for the normal screen
	size     layout
	viewRows int
	view     string // the live view as it was last drawn
	below    int    // rows from its start to the end of the screen, at least
	resized  bool   // text on screen needs the new width
	echoed   bool   // the last message was a command
	erase    int    // rows to clear before the next print
	wipe     bool   // clear the screen before the next print, after what's waiting to print
	waiting  bool   // for an answer
}

type liveResponse struct {
	explored         []chatEntry
	verifying        bool
	status, output   string
	running          *chatEntry // the step in progress
	word             string     // what a wait is called on screen
	doing            string     // what the model is doing
	doingSince       time.Time
	reading          int // new tokens in the request, until the model starts to answer
	thinking, answer string
	printed          int       // how much of answer is in the scrollback
	since            time.Time // the last words, or when the model was asked
	speaking         bool      // answer has something to show, not just "**"
	approvals        map[string]toolApproval
	lines            []string
	code             liveCode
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
	return block{make: func(width int) string { return ansi.Hardwrap(strings.TrimRight(text, "\n"), width, true) }}
}

func (m *transcript) printBlock(l layout, text string) tea.Cmd {
	return m.add(plain(text))
}

// load returns where each message from the person starts.
func (m *transcript) load(messages []api.Message, wordWrap bool, before ...block) (starts []sent) {
	*m = transcript{size: m.size, viewRows: m.viewRows, view: m.view, below: m.below, show: m.show, blocks: before}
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

func (m *transcript) user(raw string, l layout) tea.Cmd {
	text := tui.TerminalText(raw)
	if m.echoed = strings.HasPrefix(text, "/"); m.echoed {
		return m.add(plain(gray.Render(text)))
	}
	return m.add(block{make: func(width int) string { return prompted(text, width) }, edge: true})
}

func (m *transcript) commandText(text string, l layout) tea.Cmd {
	text = tui.TerminalText(text)
	reply := plain(text)
	reply.joins = m.echoed
	return m.add(reply)
}

func (m *transcript) finish(text string, err error, s State, l layout) tea.Cmd {
	print := m.flush(s, l)
	m.settle()
	print = tea.Sequence(print, m.print())
	m.live = liveResponse{}
	var cmds []tea.Cmd
	if print != nil {
		cmds = append(cmds, print)
	}
	if m.waiting && err == nil {
		cmds = append(cmds, m.printBlock(l, gray.Render("No answer")))
	}
	m.waiting = false
	if text != "" {
		cmds = append(cmds, m.commandText(text, l))
	}
	if err != nil {
		message := tui.TerminalText("Error: " + err.Error())
		if errors.Is(err, context.Canceled) {
			message = "Stopped"
			return tea.Sequence(append(cmds, m.printBlock(l, gray.Render(message)+"\n"))...)
		}
		if auth := (api.AuthorizationError{}); errors.As(err, &auth) {
			message = "Sign in to use cloud models: run ollama signin, then try again."
		}
		if rest, ok := strings.CutPrefix(message, "Error: "); ok {
			message = bad.Render("Error:") + " " + rest
		}
		cmds = append(cmds, m.printBlock(l, message+"\n"))
	}
	return tea.Sequence(cmds...)
}

func (m *transcript) reflow(s State, l layout) tea.Cmd {
	l.width -= gutter
	if m.live.answer == "" && m.live.thinking == "" {
		return nil
	}
	var lines []string
	if m.live.thinking != "" && !s.HideThinking && !s.SuppressThinking {
		lines = thoughtRows(m.live.thinking, l.width)
	}
	if m.live.answer != "" {
		text := tui.TerminalText(m.live.answer[m.live.printed:])
		if s.WordWrap {
			text = closeMarks(text)
			section := m.live.printed > 0 && startsSection(text)
			if text = renderAnswer(text, l.width, false, &m.live.code); section {
				text = "\n" + strings.TrimLeft(text, "\n")
			}
		}
		if m.live.speaking = strings.TrimSpace(ansi.Strip(text)) != ""; m.live.speaking {
			lines = append(lines, strings.Split(ansi.Hardwrap(text, l.width, true), "\n")...)
		}
	}
	m.live.lines = lines
	return nil
}

// commit moves finished paragraphs of an answer into the scrollback while the
// rest is still being written, so the terminal can scroll through all of it.
func (m *transcript) commit(s State) tea.Cmd {
	end := finishedParagraphs(m.live.answer[m.live.printed:])
	if end == 0 {
		return nil
	}
	text := m.live.answer[m.live.printed : m.live.printed+end]
	print := m.addAnswer(text, s)
	m.live.printed += end
	return print
}

func (m *transcript) addAnswer(text string, s State) tea.Cmd {
	text = tui.TerminalText(text)
	if strings.TrimSpace(text) == "" {
		return nil
	}
	b := answerBlock(text, s.WordWrap)
	b.section = s.WordWrap && m.live.printed > 0 && startsSection(text)
	return m.add(b)
}

func answerBlock(text string, wordWrap bool) block {
	return block{make: func(width int) string {
		if !wordWrap {
			return text
		}
		return renderAnswer(text, width, true, nil)
	}}
}

var listItem = regexp.MustCompile(`^\s*([-*+]|\d+[.)])\s`)

// finishedParagraphs is the length of what later words can't change: everything
// before the last blank line, unless that is inside a code block or a list. A
// heading or a line stays with what comes after it.
func finishedParagraphs(text string) (end int) {
	var code, list, blank, opens bool
	for at := 0; at < len(text); {
		line, _, whole := strings.Cut(text[at:], "\n")
		words := strings.TrimSpace(line)
		if words == "" {
			blank = true
		} else if whole || len(words) >= 4 { // Fewer could still become a list item.
			item := listItem.MatchString(line)
			if blank && !code && !opens && line[0] != ' ' && line[0] != '\t' && !(list && item) {
				end, list = at, false
			}
			blank = false
			if strings.HasPrefix(words, "```") || strings.HasPrefix(words, "~~~") {
				code = !code
			}
			list = list || item && !code
			opens = !code && startsSection(line)
		}
		if !whole {
			break
		}
		at += len(line) + 1
	}
	return end
}

// Bubble Tea can skip any unchanged row. Each row must reset its own style.
func styledRows(text string, width int, style lipgloss.Style) []string {
	lines := strings.Split(ansi.Hardwrap(text, width, true), "\n")
	for i, line := range lines {
		lines[i] = style.Render(line)
	}
	return lines
}

// think keeps finished thinking with the steps around it.
func (m *transcript) think() {
	if strings.TrimSpace(m.live.thinking) != "" {
		m.live.explored = append(m.live.explored, chatEntry{role: "thinking", content: m.live.thinking})
	}
	m.live.thinking = ""
}

func (m *transcript) flush(s State, l layout) tea.Cmd {
	m.think()
	m.live.lines = nil
	var print tea.Cmd
	if strings.TrimSpace(m.live.answer) != "" {
		m.waiting = false
	}
	if m.live.answer != "" {
		m.lastAnswer = m.live.answer
		print = m.addAnswer(m.live.answer[m.live.printed:], s)
	}
	m.live.answer, m.live.thinking, m.live.speaking, m.live.printed = "", "", false, 0
	m.live.code = liveCode{}
	return tea.Sequence(print, m.print())
}

func (m *transcript) event(e agent.Event, s State, l layout) tea.Cmd {
	switch data := e.Payload.(type) {
	case *agent.VerificationStarted:
		m.live.verifying = true
		m.live.status = "Verifying…"
		return m.flush(s, l)
	case *agent.VerificationComplete:
		m.live.status = ""
		return tea.Sequence(m.flush(s, l), m.printBlock(l, chatMetaStyle.Render("✓ Verification complete")))
	case *agent.ThinkingDelta:
		m.live.reading = 0
		if !m.live.verifying {
			m.live.status = "Thinking…"
		}
		m.tally.runes += utf8.RuneCountInString(data.Thinking)
		if s.SuppressThinking {
			return nil
		}
		m.live.thinking += data.Thinking
		if !s.HideThinking && !s.SuppressThinking {
			return m.reflow(s, l)
		}
	case *agent.MessageDelta:
		m.live.reading = 0
		m.live.status = ""
		var print tea.Cmd
		if m.live.answer == "" {
			m.think()
			m.settle()
			print = m.print()
		}
		m.live.answer += data.Content
		if strings.TrimSpace(data.Content) != "" {
			m.live.since, m.live.word = time.Now(), ""
		}
		m.tally.runes += utf8.RuneCountInString(data.Content)
		return tea.Sequence(print, m.commit(s), m.reflow(s, l))
	case *agent.MetricsEvent:
		if data.Metrics != nil {
			m.tokens = data.Metrics.PromptEvalCount + data.Metrics.EvalCount
			m.estimated = false
			if s.Verbose {
				print := m.flush(s, l)
				return tea.Sequence(print, m.add(block{text: renderMetricsLines(data.Metrics, l.width)}))
			}
		}
	case *agent.ToolCallDetected:
		m.live.reading = 0
		m.live.status = "Checking permissions…"
		return m.flush(s, l)
	case *agent.ToolStarted:
		m.live.status = "Running…"
		m.live.running = &chatEntry{
			role: "tool", detail: data.ToolName, args: data.Args, status: agent.ToolStatusRunning, dir: s.Dir, started: time.Now(),
		}
		m.live.output = ""
	case *agent.ToolOutput:
		m.live.output += tui.TerminalText(data.Content)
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
			return nil
		}
		return m.add(block{step: &entry})
	case *agent.ApprovalReviewed:
		if data.Review == nil {
			return nil
		}
		for _, id := range data.ToolCallIDs {
			// On escalation, the user has already answered the approval prompt.
			a := m.live.approvals[id]
			a.review = data.Review
			m.live.recordApproval(id, a)
		}
		if s.Verbose || data.Review.Outcome != "allow" {
			return m.printBlock(l, strings.Join(reviewLines(data.Review, l.width), "\n")+"\n")
		}
	case *agent.CompactionStarted:
		m.live.status = "Compacting context…"
		return m.flush(s, l)
	case *agent.CompactionProgress:
		m.live.status = fmt.Sprintf("Compacting context… %d tokens", data.Tokens)
	case *agent.Compacted:
		m.live.status = "Working…"
		return m.compacted(l, Compaction{Summary: data.Content, Stats: data.CompactionStats}, "Automatic")
	case *agent.CompactionSkipped:
		m.live.status = "Working…"
		return m.printBlock(l, tui.TerminalText(data.Content))
	case *agent.ModelRetry:
		m.live.status = fmt.Sprintf("Retrying in %d s…", data.RetryDelayMs/1000)
	}
	return nil
}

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
		add(groupRows(steps, width-gutter, m.show, true)...)
		add(words...)
		if now != nil {
			add(stepLine(*now, width-gutter, true))
			if m.show.output {
				lines = append(lines, m.outputTail(width-gutter)...)
			}
		}
		lines = hang(lines)
	}
	end := clamp(len(lines)-scroll, min(available, len(lines)), len(lines))
	// The caller appends editor rows. Do not let append overwrite scrolled content.
	return lines[max(0, end-available):end:end]
}
