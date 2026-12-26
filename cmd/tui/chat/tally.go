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

const tokensAfter = time.Second // A short wait needs no numbers.

// tally counts the tokens that go by while the person waits: up while the model
// reads for longer than a second, down while it writes. It moves as fast as the
// model does, so the speed shows, and it only grows.
type tally struct {
	wrote, runes int // settled, and in the step in progress
	sent         int // to read before the next word
	asked        time.Time
	up, before   int // read in sight, now and before this step
	down         int // written in sight

	model        string
	tokensPerSec float64 // how fast model reads, once it has read enough to tell
}

// start begins a new message. The same model still reads at the same speed.
func (t *tally) start() { *t = tally{model: t.model, tokensPerSec: t.tokensPerSec} }

func (t *tally) ask(model string, tokens int) {
	if model != t.model {
		t.model, t.tokensPerSec = model, 0
	}
	t.sent, t.asked, t.before = tokens, time.Now(), t.up
}

func (t *tally) settle(metrics *api.Metrics) {
	read := metrics.PromptEvalCount
	if cached := metrics.PromptEvalCachedCount; cached != nil {
		read -= *cached
	}
	if took := metrics.PromptEvalDuration.Seconds(); read >= 100 && took > 0 {
		t.tokensPerSec = float64(read) / took
	}
	t.wrote += metrics.EvalCount
	t.runes, t.asked = 0, time.Time{}
}

// reading is how long a slow read has been in sight.
func (t *tally) reading() time.Duration {
	if t.asked.IsZero() || t.runes > 0 {
		return 0
	}
	return max(0, time.Since(t.asked)-time.Second)
}

func (t *tally) roll() {
	climb := func(shown *int, to, ease int) {
		if to > *shown {
			*shown += (to - *shown + ease - 1) / ease
		}
	}
	reading := t.reading()
	switch {
	case reading > 0 && t.tokensPerSec > 0:
		t.up = max(t.up, t.before+min(t.sent, int(t.tokensPerSec*reading.Seconds())))
	case reading > 0:
		climb(&t.up, t.before+t.sent, 40) // Not measured yet, so take a while.
	default:
		climb(&t.down, t.wrote+agent.ApproximateTokens(t.runes), 12) // Trailing a little keeps it smooth.
	}
}

func (m *chatModel) tokens() string {
	t := &m.transcript.tally
	if t.up+t.down == 0 {
		return ""
	}
	arrow := "↓"
	if t.reading() > 0 {
		arrow = "↑"
	}
	return "  " + arrow + " " + formatInteger(t.up+t.down) + " tokens"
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
