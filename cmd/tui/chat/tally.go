package chat

import (
	"fmt"
	"slices"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

const tokensAfter = 2 * time.Second // A short wait needs no numbers.

// tally counts the tokens one turn has moved: what the model newly read and
// what it wrote. The step in progress is an estimate from its text until the
// final counts arrive.
type tally struct {
	read, wrote    int
	reading, runes int
	up, down       int // as shown
}

func (t *tally) settle(metrics *api.Metrics, context int) {
	read := metrics.PromptEvalCount
	if cached := metrics.PromptEvalCachedCount; cached != nil {
		read -= *cached
	} else {
		read -= context // Without a cached count, leave out what it had already seen.
	}
	t.read += max(0, read)
	t.wrote += metrics.EvalCount
	t.reading, t.runes = 0, 0
}

// roll moves the shown counts toward the real ones, so they climb and never
// drop. They take turns, as the model does: it reads, then it writes.
func (t *tally) roll() {
	climb := func(shown *int, to, ease int) {
		if to > *shown {
			*shown += (to - *shown + ease - 1) / ease
		}
	}
	switch reading := t.reading > 0 && t.runes == 0; {
	case reading && t.down < t.wrote:
		t.down = t.wrote
	case reading:
		climb(&t.up, t.read+t.reading, 12)
	case t.up < t.read+t.reading && (t.runes > 0 || t.up == 0):
		t.up = t.read + t.reading
	default:
		climb(&t.down, t.wrote+agent.ApproximateTokens(t.runes), 6)
	}
}

// tokens is what went up to the model and came back down this turn.
func (m *chatModel) tokens() string {
	t := m.transcript.tally
	if t.up+t.down == 0 {
		return ""
	}
	return "  ↑ " + formatInteger(t.up) + "  ↓ " + formatInteger(t.down) + " tokens"
}

func tookText(took time.Duration) string {
	seconds := max(1, int(took.Seconds()))
	switch {
	case seconds < 60:
		return fmt.Sprintf("%ds", seconds)
	case seconds < 3600:
		return fmt.Sprintf("%dm %ds", seconds/60, seconds%60)
	}
	return fmt.Sprintf("%dh %dm", seconds/3600, seconds/60%60)
}

// enqueue holds a message typed while Ollama works. It goes after the step in
// progress, or when a command ends.
func (m *chatModel) enqueue() {
	m.queued = append(m.queued, m.composer.draft)
	m.composer.reset()
}

// sendQueued starts what's waiting, in order. A command runs on its own.
func (m *chatModel) sendQueued() tea.Cmd {
	var cmds []tea.Cmd
	for m.turn == nil && len(m.queued) > 0 {
		if m.queuedCommand(m.queued[0]) == nil {
			in, print := m.takeQueued()
			cmds = append(cmds, print, m.start(in))
			break
		}
		typing := m.composer.draft
		m.composer.draft, m.queued = m.queued[0], m.queued[1:]
		cmds = append(cmds, m.dispatch(m.composer.submission(strings.TrimSpace(string(m.composer.input))), true))
		m.composer.draft = typing
	}
	return tea.Sequence(cmds...)
}

func (m *chatModel) queuedCommand(d draft) Invocation {
	if len(d.inputAttachments) > 0 {
		return nil
	}
	return m.state.Commands.Resolve(string(d.input))
}

// giveBack returns waiting messages to the box when an answer stops early. What
// the person asked of Ollama itself, like another model, still happens.
func (m *chatModel) giveBack() {
	var commands, messages []draft
	for _, d := range m.queued {
		if toModel(m.queuedCommand(d)) {
			messages = append(messages, d)
		} else {
			commands = append(commands, d)
		}
	}
	m.queued = messages
	if len(messages) > 0 {
		m.unqueue(true)
	}
	m.queued = commands
}

func (m *chatModel) takeQueued() (in Input, print tea.Cmd) {
	upTo := slices.IndexFunc(m.queued, func(d draft) bool { return m.queuedCommand(d) != nil })
	if upTo < 0 {
		upTo = len(m.queued)
	}
	ready, rest := m.queued[:upTo], m.queued[upTo:]
	typing, all := m.composer.draft, merged(ready)
	var shown, texts []string
	for _, d := range ready {
		m.composer.draft = d
		raw := strings.TrimSpace(string(d.input))
		part := m.composer.submission(raw)
		shown, texts = append(shown, raw), append(texts, part.Text)
		in.Images = append(in.Images, part.Images...)
	}
	m.queued, m.composer.draft = rest, typing
	in.Text = strings.Join(texts, "\n\n")
	if m.state.History {
		m.composer.remember(in.Text)
	}
	in.ID, print = m.send(all, strings.Join(shown, "\n\n"))
	return in, print
}

// unqueue puts held messages back in the box: the last one, or all of them.
func (m *chatModel) unqueue(all bool) {
	from := len(m.queued) - 1
	if all {
		from = 0
	}
	back := merged(append(slices.Clone(m.queued[from:]), m.composer.draft))
	m.queued, m.composer.draft = m.queued[:from], back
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
	for _, d := range m.queued {
		text := strings.Join(strings.Fields(tui.TerminalText(string(d.input))), " ")
		if m.queuedCommand(d) == nil {
			waiting = append(waiting, gray.Render(ansi.Truncate(text, width-gutter, "…")))
			continue
		}
		band()
		rows = append(rows, hang([]string{ansi.Truncate(text, width-gutter-len(note), "…") + gray.Render(note)})[0], "")
	}
	band()
	return rows
}
