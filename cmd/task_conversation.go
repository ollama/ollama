package cmd

import (
	"context"
	"errors"
	"slices"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

// The model sees the working context, including tool messages and summaries.
// Model saves keep the original exchange even after compaction or model switches.
type taskConversation struct {
	prompt []api.Message
	saved  []api.Message
}

func (c *taskConversation) load(messages []api.Message) {
	c.prompt = slices.Clone(messages)
	c.saved = slices.Clone(messages)
}

func (c *taskConversation) applyTurn(result *agent.RunResult, user api.Message, answer string) {
	c.prompt = result.Messages
	c.saved = append(c.saved, user)
	if answer != "" {
		c.saved = append(c.saved, api.Message{Role: "assistant", Content: answer})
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

func (c *taskConversation) createRequest(name string, opts runOptions) (*api.CreateRequest, error) {
	// An empty create request would inherit the source model's conversation.
	if len(c.saved) == 0 {
		return nil, errors.New("no conversation to save")
	}
	opts.LoadedMessages = nil
	opts.Messages = c.saved
	return NewCreateRequest(name, opts), nil
}
