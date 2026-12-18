//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"slices"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/internal/modelref"
)

// Usage is how full a model's window is with a chat, and with what, and what
// the model takes of this computer. What isn't known is left out.
type Usage struct {
	Context
	// System and Tools are how much of what's used are Ollama's instructions
	// and its tools; the rest is the conversation. They're estimates.
	System int `json:"system,omitempty"`
	Tools  int `json:"tools,omitempty"`
	// Speed is how many tokens a second the model wrote in its last reply.
	Speed float64 `json:"speed,omitempty"`
	// Cloud says the model runs in Ollama Cloud, so the rest is empty.
	Cloud bool `json:"cloud,omitempty"`
	// Quantization is how the model is stored. Size is the memory it takes
	// while it's loaded, and GPU how much of that the GPU has.
	Quantization string `json:"quantization,omitempty"`
	Size         int64  `json:"size,omitempty"`
	GPU          int64  `json:"gpu,omitempty"`
	// Machine and Memory are this computer's.
	Machine string `json:"machine,omitempty"`
	Memory  uint64 `json:"memory,omitempty"`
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
			u.Window, u.Speed = v.window, v.speed
		}
		if u.Used == 0 && len(v.messages) > 0 {
			// A chat from before hasn't heard from its model yet.
			u.Used = agent.NewPromptBudget(0, 1, "", nil, "").Estimate(slices.Clone(v.messages))
		}
	}
	cs.mu.Unlock()

	name := agent.ModelID(model)
	u.Cloud = catalog.IsCloud(model) || modelref.HasExplicitCloudSource(name)
	if show, err := cs.client.Show(ctx, &api.ShowRequest{Model: name}); err == nil {
		window, allocated := cs.window(ctx, show, name, u.Cloud)
		switch {
		case u.Cloud, allocated > 0:
			u.Window = window
		case u.Window == 0 && length > 0:
			u.Window = min(window, length)
		}
		u.Quantization = show.Details.QuantizationLevel
	}
	u.Context = newContext(u.Used, u.Window)
	if u.Cloud {
		u.Quantization = ""
		return u
	}
	u.Machine, u.Memory = catalog.Machine(), catalog.Memory()
	if ps, err := cs.client.ListRunning(ctx); err == nil {
		for _, m := range ps.Models {
			if agent.Allocation(name, []api.ProcessModelResponse{m}, time.Now()) > 0 {
				u.Size, u.GPU = m.Size, m.SizeVRAM
				u.Quantization = cmp.Or(u.Quantization, m.Details.QuantizationLevel)
			}
		}
	}
	return u
}
