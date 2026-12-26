package cmd

import (
	"context"
	"errors"
	"slices"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
)

type taskConversation struct {
	prompt []api.Message
	sent   []sentMessage
}

// sentMessage is the conversation before one of the person's messages. Going
// back to it also undoes any compaction since.
type sentMessage struct {
	id     int
	prompt []api.Message
}

func (c *taskConversation) back(id int) {
	for i, s := range c.sent {
		if s.id >= id {
			c.prompt, c.sent = s.prompt, c.sent[:i]
			return
		}
	}
}

func (c *taskConversation) load(messages []api.Message) {
	c.prompt = slices.Clone(messages)
	c.sent = nil
	for i, msg := range messages {
		if chatui.SentByUser(msg) {
			c.sent = append(c.sent, sentMessage{len(c.sent) + 1, c.prompt[:i]})
		}
	}
}

func (c *taskConversation) compact(ctx context.Context, session *agent.Session, opts agent.RunOptions) (agent.CompactionResult, error) {
	if len(c.prompt) == 0 {
		return agent.CompactionResult{}, errors.New("no messages to compact")
	}
	keep := 0
	result, err := session.Compactor.MaybeCompact(ctx, agent.CompactionRequest{
		Model: opts.Model, Messages: c.prompt, Options: opts.Options, Force: true, KeepUserTurns: &keep,
		Budget: session.PromptBudget(opts),
	})
	if err == nil && result.Compacted {
		c.prompt = result.Messages
	}
	return result, err
}
