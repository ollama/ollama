package chat

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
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
	entries         []chatEntry
	lastAnswer      string
	lastTurnMetrics *api.Metrics
	tokens          int
	estimated       bool
	live            liveResponse
	history         *historyView
	wordWrap        bool
	toolView        *toolViewer
	page            *textPage
	committed       []string
	tmux            bool
	recent          []string
}

type liveScreen uint8

const (
	liveInline liveScreen = iota
	livePreview
	liveReader
)

type liveResponse struct {
	activity         *modelActivity
	verifying        bool
	status, output   string
	tool             *agent.ToolStarted
	thinking, answer string
	pending          []api.ToolCall
	approvals        map[string]toolApproval
	lines            []string
	scroll           int
	screen           liveScreen
	codeBlocks       map[markdownCodeBlockCacheKey]string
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

func (m *transcript) commit(l layout, text string) tea.Cmd {
	if text != "" {
		m.committed = append(m.committed, text)
		if m.tmux {
			// The alternate screen starts blank. Retain one screen of context.
			m.recent = append(m.recent, strings.Split(ansi.Hardwrap(text, l.width, true), "\n")...)
			if len(m.recent) > l.height {
				m.recent = slices.Clone(m.recent[len(m.recent)-l.height:])
			}
		}
	}
	return m.printCommitted()
}

// Bubble Tea discards Println on the alternate screen.
func (m *transcript) printCommitted() tea.Cmd {
	if m.reading() || m.live.screen != liveInline || len(m.committed) == 0 {
		return nil
	}
	text := strings.Join(m.committed, "\n")
	m.committed = nil
	return tea.Println(text)
}

func (m *transcript) printBlock(l layout, text string) tea.Cmd {
	return m.commit(l, ansi.Hardwrap(text, l.width, true))
}

func (m *transcript) load(messages []api.Message) {
	*m = transcript{tmux: m.tmux, entries: entriesFromMessages(messages)}
	for _, entry := range m.entries {
		if entry.role == "assistant" {
			m.lastAnswer = entry.content
		}
	}
}

func (m *transcript) user(raw string, l layout) tea.Cmd {
	text := tui.TerminalText(raw)
	m.entries = append(m.entries, newChatEntry(chatEntry{role: "user", content: text}))
	lines := wrapChatText(text, l.width-2)
	return m.printBlock(l, chatUserBlockStyle.Render("› "+strings.Join(lines, "\n  ")))
}

func (m *transcript) commandText(text string, l layout) tea.Cmd {
	text = tui.TerminalText(text)
	m.entries = append(m.entries, newSlashEntry(text))
	return m.printBlock(l, text)
}

func (m *transcript) finish(text string, err error, s State, l layout) tea.Cmd {
	print := m.flush(s, l)
	m.live = liveResponse{}
	var cmds []tea.Cmd
	if print != nil {
		cmds = append(cmds, print)
	}
	if text != "" {
		cmds = append(cmds, m.commandText(text, l))
	}
	if err != nil {
		message := tui.TerminalText("Error: " + err.Error())
		if errors.Is(err, context.Canceled) {
			message = "Interrupted"
		}
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "error", content: message}))
		cmds = append(cmds, m.printBlock(l, chatErrorStyle.Render(message)))
	}
	return tea.Sequence(cmds...)
}

func (m *transcript) reflow(s State, l layout) tea.Cmd {
	if m.live.answer == "" && m.live.thinking == "" {
		return nil
	}
	lines := m.thinkingLines(s, l, false)
	if m.live.answer != "" {
		text := tui.TerminalText(m.live.answer)
		if s.WordWrap {
			text = renderMarkdownForViewWithCodeCache(text, l.width-1, &m.live.codeBlocks)
		}
		lines = append(lines, strings.Split(ansi.Hardwrap(text, l.width, true), "\n")...)
	}
	previous := len(m.live.lines)
	m.live.lines = lines
	if m.live.scroll > 0 {
		m.live.scroll = max(0, m.live.scroll+len(m.live.lines)-previous)
	}

	if m.live.screen == liveReader {
		return nil
	}
	if len(lines) > max(1, l.height-4) {
		m.live.screen = liveReader
		if !m.reading() {
			return enterReader()
		}
	} else if m.tmux && m.live.screen == liveInline && len(lines) > 0 {
		// tmux may push even one unfinished line into scrollback before
		// SIGWINCH. Isolate it until commit, leaving mouse tracking off.
		m.live.screen = livePreview
		if !m.reading() {
			return tea.EnterAltScreen
		}
	}
	return nil
}

// Bubble Tea can skip any unchanged row. Each row must reset its own style.
func styledRows(text string, width int, style lipgloss.Style) []string {
	lines := strings.Split(ansi.Hardwrap(text, width, true), "\n")
	for i, line := range lines {
		lines[i] = style.Render(line)
	}
	return lines
}

func (m *transcript) thinkingLines(s State, l layout, scrollback bool) []string {
	if m.live.thinking == "" || s.HideThinking || s.SuppressThinking {
		return nil
	}
	text := tui.TerminalText(m.live.thinking)
	if m.live.answer != "" {
		text = strings.TrimRight(text, "\n")
		if text == "" {
			return nil
		}
	}
	var lines []string
	if s.WordWrap {
		lines = styleLines(wrapPlainText(text, l.width-1, scrollback), chatThinkingStyle)
	} else if scrollback {
		lines = styleLines(strings.Split(text, "\n"), chatThinkingStyle)
	} else {
		lines = styledRows(text, l.width, chatThinkingStyle)
	}
	if m.live.answer != "" && !strings.HasPrefix(m.live.answer, "\n") {
		lines = append(lines, "")
	}
	return lines
}

func (m *transcript) flush(s State, l layout) tea.Cmd {
	m.live.activity = nil
	blocks := m.thinkingLines(s, l, true)
	m.live.lines = nil
	if m.live.answer != "" {
		answer := tui.TerminalText(m.live.answer)
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "assistant", content: answer}))
		m.lastAnswer = m.live.answer
		if s.WordWrap {
			r := markdownRenderer{width: l.width - 1, scrollback: true, codeCache: &m.live.codeBlocks}
			answer = r.render(answer)
		}
		blocks = append(blocks, answer)
	}
	m.live.answer, m.live.thinking = "", ""
	m.live.scroll = 0
	var leave tea.Cmd
	if !m.reading() {
		switch m.live.screen {
		case liveReader:
			leave = leaveReader()
		case livePreview:
			leave = tea.ExitAltScreen
		}
	}
	m.live.screen = liveInline
	m.live.codeBlocks = nil
	text := strings.Join(blocks, "\n")
	if text != "" {
		text += "\n"
	}
	return tea.Sequence(leave, m.commit(l, text))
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
		if !m.live.verifying {
			m.live.status = "Thinking…"
		}
		if a := m.live.activity; a != nil {
			a.runes += utf8.RuneCountInString(data.Thinking)
		}
		if s.SuppressThinking {
			return nil
		}
		m.live.thinking += data.Thinking
		if !s.HideThinking && !s.SuppressThinking {
			return m.reflow(s, l)
		}
	case *agent.MessageDelta:
		m.live.activity = nil
		m.live.status = ""
		m.live.answer += data.Content
		return m.reflow(s, l)
	case *agent.MetricsEvent:
		if data.Metrics != nil {
			m.lastTurnMetrics = data.Metrics
			m.tokens = data.Metrics.PromptEvalCount + data.Metrics.EvalCount
			m.estimated = false
			if s.Verbose {
				entry := newChatEntry(chatEntry{role: "metrics", metrics: data.Metrics})
				print := m.flush(s, l)
				m.entries = append(m.entries, entry)
				lines := renderMetricsLines(data.Metrics, l.width)
				return tea.Sequence(print, m.commit(l, strings.Join(lines, "\n")))
			}
		}
	case *agent.ToolCallDetected:
		m.live.pending = append(m.live.pending, data.ToolCalls...)
		m.live.status = "Checking permissions…"
		return m.flush(s, l)
	case *agent.ToolStarted:
		m.live.status = "Running…"
		m.live.tool = data
		m.live.output = ""
	case *agent.ToolOutput:
		m.live.output += tui.TerminalText(data.Content)
	case *agent.ToolFinished:
		m.live.status = "Working…"
		m.live.tool, m.live.output = nil, ""
		m.live.pending = slices.DeleteFunc(m.live.pending, func(c api.ToolCall) bool { return c.ID == data.ToolCallID })
		entry := newChatEntry(chatEntry{
			role: "tool", content: strings.TrimSpace(data.Content), detail: data.ToolName,
			status: data.ToolStatus, args: data.Args, approval: m.live.approvals[data.ToolCallID],
		})
		delete(m.live.approvals, data.ToolCallID)
		m.entries = append(m.entries, entry)
		return m.printBlock(l, strings.Join(toolPreview(entry, l.width), "\n")+"\n")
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
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "review", label: reviewStatusLabel(data.Review, e.Model)}))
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
		m.live.activity = nil
		m.live.status = fmt.Sprintf("Retrying in %d s…", data.RetryDelayMs/1000)
	}
	return nil
}

func (m *transcript) visibleLines(width, available int) []string {
	lines, scroll := m.live.lines, m.live.scroll
	if m.history != nil {
		lines, scroll = m.history.lines, m.history.scroll
	} else if tool := m.live.tool; tool != nil {
		entry := chatEntry{role: "tool", detail: tool.ToolName, args: tool.Args, status: tool.ToolStatus, content: m.live.output}
		return toolPreview(entry, width)
	}
	end := clamp(len(lines)-scroll, min(available, len(lines)), len(lines))
	// The caller appends editor rows. Do not let append overwrite scrolled content.
	return lines[max(0, end-available):end:end]
}
