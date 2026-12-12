package chat

import (
	"context"
	"errors"
	"fmt"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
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
	text := tui.TerminalText(raw)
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
		text = tui.TerminalText(text)
		m.entries = append(m.entries, newSlashEntry(text))
		cmds = append(cmds, l.printBlock(text))
	}
	if err != nil {
		message := tui.TerminalText("Error: " + err.Error())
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
	var lines []string
	if m.live.thinking != "" && (!s.HideThinking || m.expanded) {
		lines = styledRows(tui.TerminalText(m.live.thinking), l.width, chatMetaStyle)
	}
	if m.live.answer != "" {
		text := tui.TerminalText(m.live.answer)
		if s.WordWrap {
			text = renderMarkdownForViewWithCodeCache(text, max(l.width-1, 12), &m.live.codeBlocks)
		}
		lines = append(lines, strings.Split(ansi.Hardwrap(text, l.width, true), "\n")...)
	}
	previous := len(m.live.lines)
	m.live.lines = lines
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

// Bubble Tea can skip any unchanged row. Each row must reset its own style.
func styledRows(text string, width int, style lipgloss.Style) []string {
	lines := strings.Split(ansi.Hardwrap(text, width, true), "\n")
	for i, line := range lines {
		lines[i] = style.Render(line)
	}
	return lines
}

func (m *transcript) flush() tea.Cmd {
	text := strings.Join(m.live.lines, "\n")
	m.live.lines = nil
	if m.live.thinking != "" {
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "thinking", content: tui.TerminalText(m.live.thinking)}))
	}
	if m.live.answer != "" {
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "assistant", content: tui.TerminalText(m.live.answer)}))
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
	switch data := e.Payload.(type) {
	case *agent.ThinkingDelta:
		m.live.status = "Thinking…"
		if s.SuppressThinking {
			return nil
		}
		m.live.thinking += data.Thinking
		if !s.HideThinking || m.expanded {
			return m.reflow(s, l)
		}
	case *agent.MessageDelta:
		m.live.status = ""
		m.live.answer += data.Content
		return m.reflow(s, l)
	case *agent.MetricsEvent:
		if data.Metrics != nil {
			m.lastTurnMetrics = data.Metrics
			m.tokens = data.Metrics.PromptEvalCount + data.Metrics.EvalCount
			if s.Verbose {
				return tea.Sequence(m.flush(), l.printBlock(chatMetaStyle.Render(fmt.Sprintf("%d input · %d output tokens · %s", data.Metrics.PromptEvalCount, data.Metrics.EvalCount, data.Metrics.TotalDuration))))
			}
		}
	case *agent.ToolCallDetected:
		m.live.status = "Checking permissions…"
		return m.flush()
	case *agent.ToolStarted:
		m.live.status = "Running…"
		m.live.activity = tui.TerminalText(toolInvocationLabel(data.ToolName, data.Args))
		m.live.output = ""
	case *agent.ToolOutput:
		m.live.output += tui.TerminalText(data.Content)
	case *agent.ToolFinished:
		m.live.status = "Working…"
		m.live.activity, m.live.output = "", ""
		entry := newChatEntry(chatEntry{role: "tool", content: strings.TrimSpace(data.Content), label: toolInvocationLabel(data.ToolName, data.Args), toolID: data.ToolCallID, detail: data.ToolName, status: data.ToolStatus, args: data.Args, expanded: m.expanded})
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
	case *agent.ApprovalReviewed:
		if data.Review != nil {
			m.entries = append(m.entries, newChatEntry(chatEntry{role: "review", label: tui.TerminalText(reviewStatusLabel(data.Review, e.Model)), content: tui.TerminalText(data.Review.Rationale)}))
		}
		if data.Review != nil && (s.Verbose || data.Review.Outcome != "allow") {
			return l.printBlock(chatMetaStyle.Render(tui.TerminalText(data.Review.Model + " · " + data.Review.Outcome + " · " + data.Review.Rationale)))
		}
	case *agent.CompactionStarted:
		m.live.status = "Compacting context…"
	case *agent.CompactionProgress:
		m.live.status = fmt.Sprintf("Compacting context… %d tokens", data.Tokens)
	case *agent.Compacted:
		m.entries = append(m.entries, newChatEntry(chatEntry{role: "compaction_summary", content: tui.TerminalText(data.Content)}))
		m.tokens = 0
		return l.printBlock(chatMetaStyle.Render("Context compacted"))
	case *agent.CompactionSkipped:
		return l.printBlock(tui.TerminalText(data.Content))
	case *agent.ModelRetry:
		m.live.status = fmt.Sprintf("Retrying in %d s…", data.RetryDelayMs/1000)
	}
	return nil
}

func (m *transcript) visibleLines(width, available int) []string {
	lines, scroll := m.live.lines, m.live.scroll
	if m.history != nil {
		lines, scroll = m.history.lines, m.history.scroll
	} else if m.live.activity != "" {
		title := styledRows("• "+m.live.activity, width, chatHeaderStyle)
		return append(title, styledRows(strings.TrimRight(m.live.output, "\n"), width, chatMetaStyle)...)
	}
	end := clamp(len(lines)-scroll, min(available, len(lines)), len(lines))
	// The caller appends editor rows. Do not let append overwrite scrolled content.
	return lines[:end:end]
}
