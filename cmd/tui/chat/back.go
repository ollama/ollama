package chat

import (
	"slices"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

// sent is a message in the conversation, and what came before it.
type sent struct {
	id         int
	draft      draft
	blocks     int
	tokens     int
	lastAnswer string
}

// goingBack edits a sent message. It and everything after it are gray until the
// new one replaces them.
type goingBack struct {
	on bool
	at int
}

// send shows a message and remembers how to come back to it.
func (m *chatModel) send(d draft) tea.Cmd {
	t := &m.transcript
	t.settle()
	m.sent = append(m.sent, sent{
		id: m.sentID, draft: d,
		blocks: len(t.blocks), tokens: t.tokens, lastAnswer: t.lastAnswer,
	})
	t.waiting = true
	return t.user(strings.TrimSpace(string(d.input)), m.layout)
}

// goBack puts a sent message in the prompt.
func (m *chatModel) goBack(at int) tea.Cmd {
	m.back = goingBack{on: true, at: at}
	m.composer.reset()
	m.composer.draft = m.sent[at].draft
	m.composer.inputCursor, m.composer.inputCursorSet = len(m.composer.input), true
	return m.transcript.fade(m.sent[at].blocks)
}

func (m *chatModel) leaveBack() tea.Cmd {
	m.back = goingBack{}
	return m.transcript.fade(len(m.transcript.blocks))
}

// moveBack goes to the message before or after, unless this one was edited.
func (m *chatModel) moveBack(delta int) tea.Cmd {
	at := m.back.at + delta
	switch {
	case at < 0 || !slices.Equal(m.composer.input, m.sent[m.back.at].draft.input):
		return nil
	case at == len(m.sent):
		m.composer.reset()
		return m.leaveBack()
	}
	return m.goBack(at)
}

// Keep the original conversation until the worker reports its first request.
type replacement struct {
	at        int
	draft     draft
	compacted *agent.Event // Preflight can summarize the history before the first request.
}

func (m *chatModel) replaceSent() tea.Cmd {
	r := m.turn.replacing
	if r == nil {
		return nil
	}
	m.turn.replacing = nil
	m.transcript.cut(m.sent[r.at])
	m.sent = m.sent[:r.at]
	print := m.send(r.draft)
	if r.compacted != nil {
		return tea.Sequence(print, m.transcript.event(*r.compacted, m.state, m.layout))
	}
	return print
}

// loadSent finds the messages of a loaded conversation. They are numbered from
// one, as the session numbers them. Their size is a guess until the model replies.
func (m *chatModel) loadSent(messages []api.Message, starts []sent) {
	m.sent, m.back = nil, goingBack{}
	typing := m.composer.draft
	tokens, estimate := 0, agent.NewPromptBudget(0, 0, "", nil, "").Estimate
	for i, msg := range messages {
		before := tokens
		tokens += estimate(messages[i : i+1])
		if !SentByUser(msg) || len(m.sent) == len(starts) {
			continue
		}
		s := starts[len(m.sent)]
		m.composer.draft = draft{input: normalizeInputRunes([]rune(msg.Content))}
		for _, image := range msg.Images {
			m.composer.attach("image", image)
		}
		s.id, s.draft, s.tokens = len(m.sent)+1, m.composer.draft, before
		m.sent = append(m.sent, s)
	}
	m.composer.draft = typing
	m.sentID = len(m.sent)
	m.transcript.tokens, m.transcript.estimated = tokens, tokens > 0
}

// paint grays the rows of a block that is leaving the conversation.
func (b *block) paint(rows []string) []string {
	if !b.gone {
		return rows
	}
	rows = slices.Clone(rows)
	for i, row := range rows {
		rows[i] = ""
		if row = ansi.Strip(row); strings.Trim(row, " "+halfBlock) != "" {
			rows[i] = gray.Render(row)
		}
	}
	return rows
}

// fade grays every block from here on, and repaints the ones on screen in
// place. No row changes its height, so nothing moves.
func (t *transcript) fade(from int) tea.Cmd {
	changed := false
	for i := range t.blocks {
		if gone := i >= from; t.blocks[i].gone != gone {
			t.blocks[i].gone, changed = gone, true
		}
	}
	if !changed {
		return nil
	}
	return t.repaint()
}

// repaint draws the blocks on screen again, in place.
func (t *transcript) repaint() tea.Cmd {
	if t.reading() || t.history != nil {
		t.stale, t.resized = true, true
		return nil
	}
	room, up := t.room(), 0
	var rows []string
screen:
	for i := t.done - 1; i >= 0 && !t.blocks[i].past; i-- {
		painted := t.layOut(i)
		for j := len(painted) - 1; j >= 0; j-- {
			height := rowHeight(painted[j], t.size.width+1)
			if up+height > room {
				break screen
			}
			up += height
			rows = append(rows, painted[j])
		}
	}
	if up == 0 {
		return nil
	}
	slices.Reverse(rows)
	return tea.Println(ansi.CursorUp(up) + deleteView + strings.Join(rows, "\n"))
}

// cut drops a message and everything after it. The next print clears their
// rows, so the new message takes their place in one step.
func (t *transcript) cut(s sent) {
	for i := t.done - 1; i >= s.blocks && !t.blocks[i].past; i-- {
		t.erase += t.blocks[i].height(t.size.width + 1)
	}
	t.erase = min(t.erase, t.room())
	t.blocks, t.done = t.blocks[:s.blocks], min(t.done, s.blocks)
	t.tokens, t.lastAnswer = s.tokens, s.lastAnswer
}

// SentByUser tells the person's messages from the summaries that stand in for them.
func SentByUser(msg api.Message) bool { return msg.Role == "user" && !agent.IsCompactionSummary(msg) }
