package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"slices"

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/cloud"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
)

func (s *Server) thinkingInputError(ctx context.Context, name string, inputErr error) error {
	ref, err := parseAndValidateModelRef(name)
	if err != nil {
		return inputErr
	}
	var thinking *model.Thinking
	if ref.Source == modelSourceCloud {
		thinking = s.cloudModelThinking(ctx, ref.Base)
	} else if name, err := getExistingName(ref.Name); err == nil {
		if m, err := GetModel(name.String()); err == nil {
			thinking = m.Thinking()
		}
	}
	if !thinking.Valid() {
		return inputErr
	}
	values, _ := json.Marshal(thinking.Values)
	return fmt.Errorf("%w; supported values: %s", inputErr, values)
}

func (s *Server) cloudModelThinking(ctx context.Context, name string) *model.Thinking {
	if disabled, _ := cloud.Status(); disabled {
		return nil
	}
	cache := s.thinkingShowCache()
	key := modelShowCloudKeyForModel(name, false)
	if info, ok := cache.getCloud(key); ok {
		return info.Thinking
	}
	return cache.getRemoteThinking(ctx, remoteThinkingKey{Model: key.Model}, func(ctx context.Context) (*model.Thinking, error) {
		info, err := cache.fetchCloudShow(ctx, key.Model, false)
		if err != nil {
			return nil, err
		}
		cache.setCloud(key, info)
		return info.Thinking, nil
	})
}

func (s *Server) thinkingShowCache() *modelShowCache {
	if s.modelCaches != nil && s.modelCaches.show != nil {
		return s.modelCaches.show
	}
	return newModelShowCache()
}

// Exact template identities keep legacy metadata from leaking to custom templates.
// These entries describe the existing local endpoint behavior, without migrations.
var legacyThinking = map[string]model.Thinking{
	// Qwen3 template with explicit /think and /no_think controls.
	"sha256:ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4": {Values: []any{false, true}, Default: true},
	// Older Qwen3 template always opens a thinking block.
	"sha256:2d54db2b9bb29ce7db54fea63a891f5859603813c555b1f88b5e0994652897f9": {Values: []any{true}, Default: true},
	// Llama3.2 tool-use template.
	"sha256:966de95ca8a62200913e3f8bfbf84c8494536f1b94b49166851e76644e966396": {Values: []any{false}, Default: false},
}

// Thinking returns the effective local serving contract. Remote models obtain
// their current contract from the remote show response.
func (m *Model) Thinking() *model.Thinking {
	if m == nil || m.Config.RemoteHost != "" {
		return nil
	}
	if shouldUseHarmony(m) {
		return renderers.ThinkingForRenderer("harmony")
	}
	if name := resolveRendererName(m); name != "" {
		thinking := renderers.ThinkingForRenderer(name)
		if thinking == nil {
			return nil
		}
		// Discovery must match the controls accepted by the serving boundary.
		if !slices.Contains(m.Capabilities(), model.CapabilityThinking) {
			return &model.Thinking{Values: []any{false}, Default: false}
		}
		// Preserve the local endpoint's historical default-on behavior.
		if thinking.Default == false && thinking.Supports(true) {
			thinking.Default = true
		}
		// true currently reaches Qwen3.8 as medium via ThinkValue.String().
		if name == "qwen3.8" {
			thinking.Default = "medium"
		}
		return thinking
	}
	if shouldUseGoTemplate(m) {
		if thinking, ok := legacyThinking[m.templateDigest]; ok {
			return thinking.Clone()
		}
	}
	return nil
}

// genericThinking excludes Harmony and template-only paths from new fallback rules.
func (m *Model) genericThinking() *model.Thinking {
	if m == nil || m.Config.Renderer == "" || shouldUseHarmony(m) {
		return nil
	}
	return m.Thinking()
}

// lookupThinking lets compatibility middleware preserve named efforts only for
// local generic renderers. Other models keep the existing protocol conversions.
func lookupThinking(name string) *model.Thinking {
	ref, err := parseAndValidateModelRef(name)
	if err != nil || ref.Source == modelSourceCloud {
		return nil
	}
	return lookupThinkingModel(ref.Name).genericThinking()
}

func lookupThinkingModel(name model.Name) *Model {
	canonical, err := getExistingName(name)
	if err != nil {
		return nil
	}
	m, err := GetModel(canonical.String())
	if err != nil {
		return nil
	}
	return m
}

func (s *Server) lookupAnthropicThinking(ctx context.Context, req anthropic.MessagesRequest) *model.Thinking {
	if req.Thinking == nil || req.Thinking.Type != "enabled" || req.OutputConfig == nil || req.OutputConfig.Effort == "" {
		return lookupThinking(req.Model)
	}
	// Remote show responses omit Thinking.Disabled. These are the disabled
	// effort names advertised by Ollama renderers.
	switch req.OutputConfig.Effort {
	case "none", "off":
		return lookupThinking(req.Model)
	}

	ref, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		return nil
	}
	if ref.Source == modelSourceCloud {
		return s.cloudModelThinking(ctx, ref.Base)
	}
	m := lookupThinkingModel(ref.Name)
	if m == nil {
		return nil
	}
	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" && ref.Source != modelSourceLocal {
		return s.installedRemoteThinking(ctx, m)
	}
	if shouldUseHarmony(m) {
		return m.Thinking()
	}
	return m.genericThinking()
}

func (s *Server) installedRemoteThinking(ctx context.Context, m *Model) *model.Thinking {
	if disabled, _ := cloud.Status(); disabled {
		return nil
	}
	remoteURL, err := url.Parse(m.Config.RemoteHost)
	if err != nil || !slices.Contains(envconfig.Remotes(), remoteURL.Hostname()) {
		return nil
	}

	return s.thinkingShowCache().getRemoteThinking(ctx, remoteThinkingKey{Host: remoteURL.String(), Model: m.Config.RemoteModel}, func(ctx context.Context) (*model.Thinking, error) {
		info, err := api.NewClient(remoteURL, http.DefaultClient).Show(ctx, &api.ShowRequest{Model: m.Config.RemoteModel})
		if err != nil {
			return nil, err
		}
		return info.Thinking, nil
	})
}
