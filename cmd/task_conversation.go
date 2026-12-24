package cmd

import (
	"context"
	"errors"
	"slices"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
)

type taskConversation struct {
	prompt []api.Message
	files  tools.FileVersions
}

func (c *taskConversation) load(messages []api.Message) {
	c.prompt = slices.Clone(messages)
	c.files = nil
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
