//go:build windows || darwin

package ui

import (
	"context"
	"slices"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/internal/modelref"
)

// Usage is how full a model's window is with a chat, and with what. What isn't
// known is left out.
type Usage struct {
	Context
	// System and Tools are how much of what's used are Ollama's instructions
	// and its tools; the rest is the conversation. They're estimates.
	System int `json:"system,omitempty"`
	Tools  int `json:"tools,omitempty"`
}

// weigh notes how much of a model's window goes to what's there before the
// conversation. The lock is held.
func (v *view) weigh(s *agent.Session, opts agent.RunOptions) {
	estimate := func(system string, tools api.Tools) int {
		return agent.NewPromptBudget(0, 1, system, tools, "").Estimate(nil)
	}
	none := estimate("", nil)
	v.system, v.tools = estimate(opts.SystemPrompt, nil)-none, 0
	if s.Tools != nil && !s.DisableTools {
		v.tools = estimate("", s.Tools.Tools()) - none
	}
}

// usage tells how a chat and a model get on, the one picked if it isn't the
// chat's last. length is the context length models are loaded with, or 0 if
// it isn't known.
func (cs *chats) usage(ctx context.Context, id, model string, length int) Usage {
	var u Usage
	cs.mu.Lock()
	if v := cs.views[id]; v != nil {
		u.Used, u.System, u.Tools = v.used, v.system, v.tools
		if model == v.info.Model {
			u.Window = v.window
		}
		if u.Used == 0 && len(v.messages) > 0 {
			// A chat from before hasn't heard from its model yet.
			u.Used = agent.NewPromptBudget(0, 1, "", nil, "").Estimate(slices.Clone(v.messages))
		}
	}
	cs.mu.Unlock()

	name := agent.ModelID(model)
	cloud := catalog.IsCloud(model) || modelref.HasExplicitCloudSource(name)
	if show, err := cs.client.Show(ctx, &api.ShowRequest{Model: name}); err == nil {
		window, allocated := cs.window(ctx, show, name, cloud)
		switch {
		case cloud, allocated > 0:
			u.Window = window
		case u.Window == 0 && length > 0:
			u.Window = min(window, length)
		}
	}
	u.Context = newContext(u.Used, u.Window)
	return u
}
