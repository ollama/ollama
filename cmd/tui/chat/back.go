package chat

import (
	"slices"
	"strings"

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
func (m *chatModel) send(d draft) {
	t := &m.transcript
	t.settle()
	m.sent = append(m.sent, sent{
		id: m.sentID, draft: d,
		blocks: len(t.blocks), tokens: t.tokens, lastAnswer: t.lastAnswer,
	})
	t.waiting = true
	t.user(strings.TrimSpace(string(d.input)))
}

// goBack puts a sent message in the prompt.
func (m *chatModel) goBack(at int) {
	m.back = goingBack{on: true, at: at}
	m.composer.reset()
	m.composer.draft = m.sent[at].draft
	m.composer.inputCursor, m.composer.inputCursorSet = len(m.composer.input), true
	m.transcript.fade(m.sent[at].blocks)
}

func (m *chatModel) leaveBack() {
	m.back = goingBack{}
	m.transcript.fade(len(m.transcript.blocks))
}

// moveBack goes to the message before or after, unless this one was edited.
func (m *chatModel) moveBack(delta int) {
	at := m.back.at + delta
	switch {
	case at < 0 || !slices.Equal(m.composer.input, m.sent[m.back.at].draft.input):
	case at == len(m.sent):
		m.composer.reset()
		m.leaveBack()
	default:
		m.goBack(at)
	}
}

// Keep the original conversation until the worker reports its first request.
type replacement struct {
	at        int
	draft     draft
	compacted *agent.Event // Preflight can summarize the history before the first request.
}

func (m *chatModel) replaceSent() {
	r := m.turn.replacing
	if r == nil {
		return
	}
	m.turn.replacing = nil
	m.transcript.cut(m.sent[r.at])
	m.sent = m.sent[:r.at]
	m.send(r.draft)
	if r.compacted != nil {
		m.transcript.event(*r.compacted, m.state)
	}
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
func (t *transcript) fade(from int) {
	for i := range t.blocks {
		if gone := i >= from; t.blocks[i].gone != gone {
			t.blocks[i].gone, t.faded = gone, true
		}
	}
}

// cut drops a message and everything after it. The next print clears their
// rows, so the new message takes their place in one step.
func (t *transcript) cut(s sent) {
	t.print() // While what's on screen is still what the blocks say.
	for i := t.done - 1; i >= s.blocks && !t.blocks[i].past && !t.blocks[i].stays; i-- {
		_, rows := t.blocks[i].fits(t.room()-t.erase, t.size.columns)
		if t.erase += rows; t.blocks[i].cut {
			break
		}
	}
	t.blocks, t.done = t.blocks[:s.blocks], min(t.done, s.blocks)
	t.tokens, t.lastAnswer = s.tokens, s.lastAnswer
}

// SentByUser tells the person's messages from the summaries that stand in for them.
func SentByUser(msg api.Message) bool { return msg.Role == "user" && !agent.IsCompactionSummary(msg) }
