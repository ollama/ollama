package cmd

import (
	"context"
	"errors"
	"reflect"
	"slices"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
)

type taskConversation struct {
	prompt []api.Message
	sent   []sentMessage
}

// sentMessage remembers the context to use when editing a prompt, even if
// later turns have since been summarized.
type sentMessage struct {
	id     int
	prompt []api.Message
}

// Each run returns a new message array. Append just the new messages so
// earlier prompts can share the same array. Keep the new array when
// compaction or tool truncation changed the earlier messages.
func (c *taskConversation) record(id int, messages []api.Message) {
	c.sent = append(c.sent, sentMessage{id, c.prompt})
	n := len(c.prompt)
	if n > 0 && len(messages) >= n && reflect.DeepEqual(c.prompt, messages[:n]) {
		c.prompt = append(c.prompt, messages[n:]...)
		return
	}
	c.prompt = messages
}

func (c *taskConversation) back(id int) {
	for i, s := range c.sent {
		if s.id >= id {
			// The replacement must not overwrite the original turn while staged.
			c.prompt, c.sent = slices.Clip(s.prompt), slices.Clip(c.sent[:i])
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
