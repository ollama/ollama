package chat

import (
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/cmd/tui"
)

// Keep the editable draft alongside the resolved submission. A paste may
// stand for a whole command, and attachments belong to the original draft.
type queuedInput struct {
	draft draft
	input Input
}

// sendQueued starts what's waiting, in order. A command runs on its own.
func (m *chatModel) sendQueued() tea.Cmd {
	var cmds []tea.Cmd
	for m.turn == nil && len(m.queued) > 0 {
		if m.queued[0].input.Command == nil {
			cmds = append(cmds, m.begin(m.takeQueued()))
			continue
		}
		q := m.dequeue()
		// An earlier command may have changed the model and its settings.
		q.input.Command = m.state.Commands.Resolve(q.input.Text)
		if q.input.Command == nil {
			name, _ := SplitCommand(q.input.Text)
			m.notice = "No command " + name
			m.giveBack(true)
			break
		}
		cmds = append(cmds, m.begin(q.input, q.draft))
	}
	return tea.Sequence(cmds...)
}

// giveBack restores unsent prompts. Interrupting a generation still lets a
// queued command run, but a failed command stops the rest of the queue.
func (m *chatModel) giveBack(stop bool) {
	var commands []queuedInput
	var messages []draft
	for _, q := range m.queued {
		if toModel(q.input.Command) {
			messages = append(messages, q.draft)
		} else {
			commands = append(commands, q)
		}
	}
	if len(messages) > 0 {
		m.composer.draft = merged(append(messages, m.composer.draft))
	}
	if stop && len(commands) > 0 {
		m.notice = "Skipped " + countOf(len(commands), "queued command")
		commands = nil
	}
	m.queued = commands
}

func (m *chatModel) dequeue() queuedInput {
	q := m.queued[0]
	m.queued[0] = queuedInput{}
	m.queued = m.queued[1:]
	return q
}

// Consecutive messages share a request. Commands always start a new one.
func (m *chatModel) takeQueued() (Input, draft) {
	var in Input
	var ready []draft
	var texts []string
	for len(m.queued) > 0 && m.queued[0].input.Command == nil {
		q := m.dequeue()
		ready = append(ready, q.draft)
		texts = append(texts, q.input.Text)
		in.Images = append(in.Images, q.input.Images...)
	}
	in.Text = strings.Join(texts, "\n\n")
	return in, merged(ready)
}

func (m *chatModel) unqueue() {
	last := len(m.queued) - 1
	m.composer.draft = m.queued[last].draft
	m.queued[last] = queuedInput{}
	m.queued = m.queued[:last]
}

func merged(drafts []draft) (all draft) {
	for _, d := range drafts {
		if len(d.input) == 0 {
			continue
		}
		if len(all.input) > 0 {
			all.input = append(all.input, []rune("\n\n")...)
		}
		all.input = append(all.input, d.input...)
		all.inputAttachments = append(all.inputAttachments, d.inputAttachments...)
		all.inputPastedTexts = append(all.inputPastedTexts, d.inputPastedTexts...)
	}
	all.inputCursor, all.inputCursorSet = len(all.input), true
	return all
}

// queuedRows wait in gray, already in the shape they'll have when they're sent.
func (m *chatModel) queuedRows(width int) []string {
	var rows, waiting []string
	band := func() {
		if len(waiting) > 0 {
			rows = append(append(rows, messageBand(waiting, width)...), "")
		}
		waiting = nil
	}
	const note = "   after this answer"
	for _, q := range m.queued {
		text := strings.Join(strings.Fields(tui.TerminalText(string(q.draft.input))), " ")
		if q.input.Command == nil {
			waiting = append(waiting, gray.Render(ansi.Truncate(text, width-gutter, "…")))
			continue
		}
		band()
		rows = append(rows, hang([]string{ansi.Truncate(text, width-gutter-len(note), "…") + gray.Render(note)})[0], "")
	}
	band()
	return rows
}
