package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

type acpSetup struct {
	Cwd                   string
	SessionID             string
	MCPServers            []acpMCPServer
	AdditionalDirectories []string
	SystemPrompt          json.RawMessage
	ConfigOptions         json.RawMessage
}

type acpSetting struct {
	ConfigID string
	Type     string
	Value    any
}

// Setup ignores unavailable choices, but malformed or duplicate entries
// invalidate the whole request before any client-supplied MCP server starts.
func (p acpSetup) settings() (map[string]string, error) {
	if p.ConfigOptions == nil {
		return nil, nil
	}
	var entries []acpSetting
	if json.Unmarshal(p.ConfigOptions, &entries) != nil || entries == nil {
		return nil, errors.New("expected an array of configOptions")
	}
	settings := make(map[string]string)
	for _, e := range entries {
		if _, seen := settings[e.ConfigID]; seen || e.ConfigID == "" {
			return nil, errors.New("expected a unique configId for each option")
		}
		value, text := e.Value.(string)
		_, boolean := e.Value.(bool)
		if !(text && (e.Type == "" || e.Type == "select") || boolean && e.Type == "boolean") {
			return nil, fmt.Errorf("invalid value for %s", e.ConfigID)
		}
		settings[e.ConfigID] = value
	}
	return settings, nil
}

type acpChoice struct {
	Value       string `json:"value"`
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	cloud       bool
}

var acpModes = []acpChoice{
	{Value: "ask", Name: "Ask", Description: "Ask before actions that require permission."},
	{Value: "auto", Name: "Auto", Description: "Use the reviewer and ask when it needs your decision or is unavailable."},
	{Value: "full", Name: "Full", Description: "Allow every tool, including shell commands and MCP tools, without review."},
}

const acpDefaultReviewer = "@default"

func (s *acpSession) modes() acpObject {
	var modes []acpObject
	for _, m := range acpModes {
		modes = append(modes, acpObject{"id": m.Value, "name": m.Name, "description": m.Description})
	}
	return acpObject{"currentModeId": s.task.approvals.Mode().String(), "availableModes": modes}
}

func (s *acpSession) options() []acpObject {
	t := &s.task
	opts := []acpObject{{
		"id": "model", "name": "Model", "category": "model", "type": "select",
		"currentValue": agent.InteractiveModelID(t.opts.Model, false), "options": s.models,
	}}
	if levels := t.efforts(); len(levels) > 0 {
		current := "auto"
		if t.opts.Think != nil {
			current = fmt.Sprint(t.opts.Think.Value)
		}
		opts = append(opts, acpObject{
			"id": "thought_level", "category": "thought_level", "name": "Thinking", "type": "select",
			"currentValue": current, "options": levels,
		})
	}
	if !t.enabled() {
		return opts
	}
	reviewer := t.override
	if reviewer == "" {
		reviewer = acpDefaultReviewer
	} else {
		reviewer = agent.InteractiveModelID(reviewer, false)
	}
	description := "Use the local chat model when at least 128K context is allocated. Otherwise ask."
	if t.cloud {
		description = "Use " + agent.DefaultCloudReviewer + " when cloud is available. Otherwise ask."
	}
	reviewers := []acpChoice{{Value: acpDefaultReviewer, Name: "Default reviewer", Description: description}}
	for _, m := range s.models {
		m.Name = "Review with " + m.Name
		if m.cloud {
			m.Description = "Sends your request and proposed actions to Ollama Cloud."
		}
		reviewers = append(reviewers, m)
	}
	return append(opts, acpObject{
		"id": "mode", "category": "mode", "name": "Permissions", "type": "select",
		"currentValue": t.approvals.Mode().String(), "options": acpModes,
	},
		acpObject{
			"id": "reviewer", "name": "Reviewer", "type": "select", "description": "Model used in Auto mode",
			"currentValue": reviewer, "options": reviewers,
		})
}

func (t *taskSession) efforts() []acpChoice {
	if t.opts.NoThinking {
		return nil
	}
	levels := []acpChoice{{Value: "auto", Name: "Model default"}}
	if !t.opts.ThinkingControls.Valid() {
		return append(levels, acpChoice{Value: "true", Name: "On"}, acpChoice{Value: "false", Name: "Off"})
	}
	for _, v := range t.opts.ThinkingControls.Values {
		value := fmt.Sprint(v)
		name := value
		switch value {
		case "on", "off":
			if t.opts.ThinkingControls.Supports(value == "on") {
				continue
			}
			name = strings.ToUpper(value[:1]) + value[1:]
		case "true":
			name = "On"
		case "false":
			name = "Off"
		case "auto":
			continue
		}
		levels = append(levels, acpChoice{Value: value, Name: name})
	}
	return levels
}

func hasChoice(choices []acpChoice, value string) bool {
	return slices.ContainsFunc(choices, func(c acpChoice) bool { return c.Value == value })
}

func (s *acpSession) configure(ctx context.Context, a *acpServer, settings map[string]string) error {
	t := &s.task
	t.setMode(a.mode)
	t.cloudEnabled = taskCloudEnabled(ctx, t.client)
	if t.cloud && !t.cloudEnabled {
		return errors.New("cloud is disabled or unavailable")
	}
	if a.reviewer != "" {
		if err := t.setReviewer(ctx, a.reviewer); err != nil {
			return fmt.Errorf("cannot use --review-model: %w", err)
		}
	}
	s.models = t.acpModels(ctx)
	if value := settings["model"]; hasChoice(s.models, value) && value != s.models[0].Value {
		if info, err := s.lookup(ctx, value); err == nil {
			t.opts.Think = nil
			t.configureModel(value, info, false)
		}
	}
	if hasChoice(t.efforts(), settings["thought_level"]) {
		_ = t.setThinkingEffort(settings["thought_level"])
	}
	if t.enabled() {
		if mode, ok := approvalMode(settings["mode"]); ok {
			t.approvals.SetMode(mode)
		}
		if v := settings["reviewer"]; v == acpDefaultReviewer {
			t.override, t.overrideRemote = "", false
		} else if hasChoice(s.models, v) {
			if info, err := s.lookup(ctx, v); err == nil {
				t.override, t.overrideRemote = v, info.RemoteHost != "" || info.RemoteModel != ""
			}
		}
	}
	return nil
}

func (t *taskSession) acpModels(ctx context.Context) []acpChoice {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	var choices []acpChoice
	add := func(name string, remote bool) {
		if name == "" {
			return
		}
		id := agent.InteractiveModelID(name, false)
		if hasChoice(choices, id) {
			return
		}
		opt := acpChoice{Name: id, Value: id, cloud: remote || modelref.HasExplicitCloudSource(id)}
		if opt.cloud {
			if !t.cloudEnabled {
				return
			}
			if !modelref.HasExplicitCloudSource(id) {
				opt.Name += " (cloud)"
			}
			opt.Description = "Your next message sends the conversation and tool results to Ollama Cloud."
		}
		choices = append(choices, opt)
	}
	add(t.opts.Model, t.cloud)
	add(t.override, t.overrideRemote)
	if list, err := t.client.List(ctx); err == nil {
		for _, m := range list.Models {
			if len(m.Capabilities) == 0 || slices.Contains(m.Capabilities, model.CapabilityCompletion) {
				add(m.Name, m.RemoteHost != "" || m.RemoteModel != "")
			}
		}
	}
	if t.cloudEnabled {
		add(agent.DefaultCloudReviewer, true)
		if recs, err := t.client.ModelRecommendationsExperimental(ctx); err == nil {
			for _, m := range recs.Recommendations {
				if modelref.HasExplicitCloudSource(m.Model) {
					add(m.Model, true)
				}
			}
		}
	}
	return choices
}

func (s *acpSession) lookup(ctx context.Context, value string) (*api.ShowResponse, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	info, id, err := showRunModel(ctx, s.task.client, value, "", s.task.cloudEnabled)
	if err != nil {
		return nil, err
	}
	if !slices.Contains(info.Capabilities, model.CapabilityCompletion) {
		return nil, fmt.Errorf("%s is not a chat model", id)
	}
	remote := info.RemoteHost != "" || info.RemoteModel != "" || modelref.HasExplicitCloudSource(id)
	if id != value || !slices.ContainsFunc(s.models, func(m acpChoice) bool {
		return m.Value == id && m.cloud == remote
	}) {
		return nil, errors.New("model changed since discovery, start a new session")
	}
	return info, nil
}

func (a *acpServer) setOption(ctx context.Context, msg acpMessage) error {
	var p struct {
		SessionID string
		ModeID    string
		acpSetting
	}
	if json.Unmarshal(msg.Params, &p) != nil || p.SessionID == "" {
		return a.fail(msg.ID, -32602, "Expected sessionId and a setting")
	}
	legacy := msg.Method == "session/set_mode"
	if legacy {
		p.acpSetting = acpSetting{ConfigID: "mode", Value: p.ModeID}
	}
	value, ok := p.Value.(string)
	if !ok || strings.TrimSpace(value) == "" || (p.Type != "" && p.Type != "select") {
		return a.fail(msg.ID, -32602, "Expected a select option")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.sessions[p.SessionID]
	if s == nil {
		return a.unknownSession(msg.ID, p.SessionID)
	}
	if s.discoveryOnly {
		return a.fail(msg.ID, -32602, "Open a project folder before changing settings")
	}
	if s.active != nil || s.configuring {
		return a.fail(msg.ID, -32600, "Change settings between turns")
	}
	t := &s.task
	switch p.ConfigID {
	case "mode":
		mode, ok := approvalMode(value)
		if !ok || !t.enabled() {
			return a.fail(msg.ID, -32602, "Unknown permission mode")
		}
		t.approvals.SetMode(mode)
		if legacy {
			return a.reply(msg.ID, acpObject{})
		}
	case "thought_level":
		previous := t.opts.Think
		if !hasChoice(t.efforts(), value) || t.setThinkingEffort(value) != nil {
			return a.fail(msg.ID, -32602, "Unsupported thinking effort")
		}
		a.saveOption(ctx, msg.ID, s, false, func() { t.opts.Think = previous })
		return nil
	case "reviewer", "model":
		if p.ConfigID == "reviewer" {
			if !t.enabled() {
				return a.fail(msg.ID, -32602, "This model does not support tools")
			}
			if value == acpDefaultReviewer {
				t.override, t.overrideRemote = "", false
				break
			}
		}
		if !hasChoice(s.models, value) {
			return a.fail(msg.ID, -32602, "Unknown model")
		}
		// A slow /api/show must not delay permission replies in other sessions.
		s.configuring = true
		a.workers.Go(func() {
			info, err := s.lookup(ctx, value)
			a.mu.Lock()
			defer a.mu.Unlock()
			s.configuring = false
			if a.sessions[s.id] != s {
				a.unknownSession(msg.ID, s.id)
				return
			}
			if err != nil {
				a.fail(msg.ID, -32602, err.Error())
				return
			}
			if p.ConfigID == "reviewer" {
				t.override, t.overrideRemote = value, info.RemoteHost != "" || info.RemoteModel != ""
			} else if value != agent.InteractiveModelID(t.opts.Model, false) {
				wasEnabled := t.enabled()
				model, previous, think := t.opts.Model, t.info, t.opts.Think
				t.opts.Think = nil
				t.configureModel(value, info, false)
				a.saveOption(ctx, msg.ID, s, wasEnabled != t.enabled(), func() {
					t.configureModel(model, previous, false)
					t.opts.Think = think
				})
				return
			}
			a.reply(msg.ID, acpObject{"configOptions": s.options()})
		})
		return nil
	default:
		return a.fail(msg.ID, -32602, "Unknown config option")
	}
	return a.reply(msg.ID, acpObject{"configOptions": s.options()})
}

// Called with a.mu held. Keep disk I/O off the reader and release the session
// only after its new settings have been checkpointed.
func (a *acpServer) saveOption(ctx context.Context, id json.RawMessage, s *acpSession, commandsChanged bool, rollback func()) {
	s.configuring = true
	a.workers.Go(func() {
		err := a.saveSession(ctx, s)
		a.mu.Lock()
		defer a.mu.Unlock()
		s.configuring = false
		if a.sessions[s.id] != s {
			a.unknownSession(id, s.id)
			return
		}
		if err != nil {
			rollback()
			a.fail(id, -32603, err.Error())
			return
		}
		a.reply(id, acpObject{"configOptions": s.options()})
		if commandsChanged {
			a.commands(s)
		}
	})
}
