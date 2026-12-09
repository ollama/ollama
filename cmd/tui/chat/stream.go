package chat

import (
	"context"
	"errors"
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

// A transcript spans turns. Only liveResponse is replaced on every submit.
type transcript struct {
	entries            []chatEntry
	lastAnswer         string
	lastTurnMetrics    *api.Metrics
	tokens             int
	live               liveResponse
	history            *historyView
	expanded, wordWrap bool
}

type liveResponse struct {
	status, activity, output string
	thinking, answer         string
	lines                    []string
	scroll                   int
	overflow                 bool
	codeBlocks               map[markdownCodeBlockCacheKey]string
}

func (m *transcript) load(messages []api.Message) {
	*m = transcript{entries: entriesFromMessages(messages)}
	for _, entry := range m.entries {
		if entry.role == "assistant" {
			m.lastAnswer = entry.content
		}
	}
}

func (m *transcript) user(raw string, l layout) tea.Cmd {
	text := clean(raw)
	m.entries = append(m.entries, newChatEntry(chatEntry{role: "user", content: text}))
	lines := wrapChatText(text, l.width-2)
	return l.printBlock(chatUserBlockStyle.Render("› " + strings.Join(lines, "\n  ")))
}

func (m *transcript) finish(text string, err error, l layout) tea.Cmd {
	print := m.flush()
	m.live = liveResponse{}
	var cmds []tea.Cmd
	if print != nil {
		cmds = append(cmds, print)
	}
	if text != "" {
		text = clean(text)
		m.entries = append(m.entries, newSlashEntry(text))
		cmds = append(cmds, l.printBlock(text))
	}
	if err != nil {
		message := clean("Error: " + err.Error())
		if errors.Is(err, context.Canceled) {
			message = "Interrupted"
		}
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "error", content: message}))
		cmds = append(cmds, l.printBlock(chatErrorStyle.Render(message)))
	}
	return tea.Sequence(cmds...)
}

func (m *transcript) reflow(s State, l layout) tea.Cmd {
	if m.history != nil {
		m.layoutHistory(l)
		return nil
	}
	if m.live.answer == "" && m.live.thinking == "" {
		return nil
	}
	var sections []string
	if m.live.thinking != "" && (!s.HideThinking || m.expanded) {
		sections = append(sections, chatMetaStyle.Render(clean(m.live.thinking)))
	}
	if m.live.answer != "" {
		text := clean(m.live.answer)
		if s.WordWrap {
			text = renderMarkdownForViewWithCodeCache(text, max(l.width-1, 12), &m.live.codeBlocks)
		}
		sections = append(sections, text)
	}
	body := strings.Join(sections, "\n")
	previous := len(m.live.lines)
	m.live.lines = strings.Split(ansi.Hardwrap(body, l.width, true), "\n")
	if m.live.scroll > 0 {
		m.live.scroll = max(0, m.live.scroll+len(m.live.lines)-previous)
	}

	// A terminal resize can push a tall live view into native scrollback.
	// Keep it on the alternate screen until the answer is committed once.
	if !m.live.overflow && len(m.live.lines) > max(1, l.height-4) {
		m.live.overflow = true
		return enterReader()
	}
	return nil
}

func (m *transcript) flush() tea.Cmd {
	text := strings.Join(m.live.lines, "\n")
	m.live.lines = nil
	if m.live.thinking != "" {
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "thinking", content: clean(m.live.thinking), status: "done"}))
	}
	if m.live.answer != "" {
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "assistant", content: clean(m.live.answer)}))
		m.lastAnswer = m.live.answer
	}
	m.live.answer, m.live.thinking = "", ""
	m.live.scroll = 0
	var leave tea.Cmd
	if m.live.overflow {
		m.live.overflow = false
		leave = leaveReader()
	}
	m.live.codeBlocks = nil
	if text == "" {
		return leave
	}
	return tea.Sequence(leave, tea.Println(text+"\n"))
}

func (m *transcript) event(e agent.Event, s State, l layout) tea.Cmd {
	switch e.Type {
	case agent.EventThinkingDelta:
		m.live.status = "Thinking…"
		if s.SuppressThinking {
			return nil
		}
		m.live.thinking += e.Thinking
		if !s.HideThinking || m.expanded {
			return m.reflow(s, l)
		}
	case agent.EventMessageDelta:
		m.live.status = ""
		m.live.answer += e.Content
		return m.reflow(s, l)
	case agent.EventMetrics:
		if e.Metrics != nil {
			m.lastTurnMetrics = e.Metrics
			m.tokens = e.Metrics.PromptEvalCount + e.Metrics.EvalCount
			if s.Verbose {
				return tea.Sequence(m.flush(), l.printBlock(chatMetaStyle.Render(fmt.Sprintf("%d input · %d output tokens · %s", e.Metrics.PromptEvalCount, e.Metrics.EvalCount, e.Metrics.TotalDuration))))
			}
		}
	case agent.EventToolCallDetected:
		m.live.status = "Checking permissions…"
		return m.flush()
	case agent.EventToolStarted:
		m.live.status = "Running…"
		m.live.activity = clean(toolInvocationLabel(e.ToolName, e.Args))
		m.live.output = ""
	case agent.EventToolOutput:
		m.live.output += clean(e.Content)
	case agent.EventToolFinished:
		m.live.status = "Working…"
		m.live.activity, m.live.output = "", ""
		entry := newChatEntry(chatEntry{role: "tool", content: strings.TrimSpace(e.Content), label: toolInvocationLabel(e.ToolName, e.Args), toolID: e.ToolCallID, detail: e.ToolName, status: toolFinishedStatus(e), args: e.Args, err: e.Error, expanded: m.expanded})
		m.entries = append(m.entries, entry)
		width := max(12, l.width-3)
		prefix, _ := renderEntry(entry)
		lines := renderToolResultLines(entry, width)
		if !m.expanded && entry.content != "" {
			// Keep a short result in native scrollback. Ctrl+O opens the details.
			out := renderToolOutputLines(entry, entry.content, width)
			if len(out) > 5 {
				out = append(out[:5], "… ctrl+o to expand")
			}
			lines = append(lines, out...)
		}
		return l.printBlock(prefix + strings.Join(lines, "\n  "))
	case agent.EventApprovalReviewed:
		if e.Review != nil {
			m.entries = append(m.entries, newChatEntry(chatEntry{role: "review", label: clean(reviewStatusLabel(e.Review, e.Model)), content: clean(e.Review.Rationale)}))
		}
		if e.Review != nil && (s.Verbose || e.Review.Outcome != "allow") {
			return l.printBlock(chatMetaStyle.Render(clean(e.Review.Model + " · " + e.Review.Outcome + " · " + e.Review.Rationale)))
		}
	case agent.EventCompactionStarted:
		m.live.status = "Compacting context…"
	case agent.EventCompactionProgress:
		m.live.status = fmt.Sprintf("Compacting context… %d tokens", e.Tokens)
	case agent.EventCompacted:
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "compaction_summary", content: clean(e.Content), status: "done"}))
		m.tokens = 0
		return l.printBlock(chatMetaStyle.Render("Context compacted"))
	case agent.EventCompactionSkipped:
		return l.printBlock(clean(e.Content))
	case agent.EventModelRetry:
		m.live.status = fmt.Sprintf("Retrying in %d s…", e.RetryDelayMs/1000)
	}
	return nil
}

func (m *transcript) visibleLines(width, available int) []string {
	lines, scroll := m.live.lines, m.live.scroll
	if m.history != nil {
		lines, scroll = m.history.lines, m.history.scroll
	} else if m.live.activity != "" {
		body := chatHeaderStyle.Render("• "+m.live.activity) + "\n" + chatMetaStyle.Render(strings.TrimRight(m.live.output, "\n"))
		return strings.Split(ansi.Hardwrap(body, width, true), "\n")
	}
	end := clamp(len(lines)-scroll, min(available, len(lines)), len(lines))
	// The caller appends editor rows. Do not let append overwrite scrolled content.
	return lines[:end:end]
}
