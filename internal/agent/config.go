package agent

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

func taskCloudAccess(ctx context.Context, client *api.Client) (enabled, signedIn bool) {
	if envconfig.NoCloud() {
		return false, false
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	if status, err := client.CloudStatusExperimental(ctx); err == nil && status.Cloud.Disabled {
		return false, false
	}
	if key := strings.TrimSpace(os.Getenv("OLLAMA_API_KEY")); key != "" && key != "ollama" {
		return true, true
	}
	user, err := client.Whoami(ctx)
	return true, err == nil && user != nil && (user.Name != "" || user.Email != "")
}

func hasContextLength(info map[string]any) bool {
	for key, v := range info {
		if n, ok := v.(float64); ok && n > 0 && strings.HasSuffix(key, ".context_length") {
			return true
		}
	}
	return false
}

func ModelID(name string) string {
	base, prefixed := strings.CutPrefix(name, "cloud/")
	ref, err := modelref.ParseRef(base)
	if err != nil || (!prefixed && ref.Source != modelref.ModelSourceCloud) || ref.Source == modelref.ModelSourceLocal {
		return name
	}
	return strings.TrimSuffix(ref.Base, ":latest") + ":cloud"
}

func interactiveModelID(name string, remote bool) string {
	ref, err := modelref.ParseRef(ModelID(name))
	if err != nil {
		return name
	}
	base := strings.TrimSuffix(ref.Base, ":latest")
	if remote || ref.Source == modelref.ModelSourceCloud {
		return base + ":cloud"
	}
	return base + ":local"
}

func SupportsTasks(caps []model.Capability) bool {
	return slices.Contains(caps, model.CapabilityCompletion) && slices.Contains(caps, model.CapabilityTools)
}

func Prepare(ctx context.Context, client *api.Client, modelName string, info *api.ShowResponse) (Options, error) {
	name := ModelID(modelName)
	list, listErr := client.List(ctx)
	if listErr == nil {
		for _, m := range list.Models {
			if m.Name == name || strings.TrimSuffix(m.Name, ":latest") == name {
				name = m.Name
				break
			}
		}
	}
	cloud, web := taskCloudAccess(ctx, client)
	// Older MLX models report context length only after loading.
	if info.RemoteHost == "" && !modelref.HasExplicitCloudSource(name) && !hasContextLength(info.ModelInfo) {
		if err := client.Generate(ctx, &api.GenerateRequest{Model: name}, func(api.GenerateResponse) error { return nil }); err != nil {
			return Options{}, err
		}
	}

	if !cloud && (info.RemoteHost != "" || modelref.HasExplicitCloudSource(name)) {
		return Options{}, errors.New("cloud is disabled")
	}

	opts := Options{Model: interactiveModelID(name, info.RemoteHost != "" || info.RemoteModel != ""), Cloud: cloud, Web: web, Host: envconfig.Host().String(), System: info.System}
	opts.ModelTools = SupportsTasks(info.Capabilities)
	if !includesProvider() {
		opts.Web = false
		entry := func(id, native string, caps []model.Capability, window int) map[string]any {
			input := []string{"text"}
			if slices.Contains(caps, model.CapabilityVision) {
				input = append(input, "image")
			}
			m := map[string]any{"id": id, "input": input, "reasoning": slices.Contains(caps, model.CapabilityThinking), "samplingParams": map[string]any{"model": native}}
			if window > 0 {
				m["contextWindow"] = window
			}
			return m
		}
		id := opts.Model
		window := 0
		for key, v := range info.ModelInfo {
			if n, ok := v.(float64); ok && strings.HasSuffix(key, ".context_length") {
				window = int(n)
				break
			}
		}
		opts.serverModels = append(opts.serverModels, entry(id, name, info.Capabilities, window))
		if listErr == nil {
			for _, m := range list.Models {
				native := m.Name
				remote := m.RemoteHost != "" || m.RemoteModel != ""
				if !remote && strings.HasPrefix(native, "cloud/") {
					native += ":local"
				}
				tag := interactiveModelID(native, remote)
				if tag != id && (cloud || !modelref.HasExplicitCloudSource(tag)) && slices.Contains(m.Capabilities, model.CapabilityCompletion) {
					opts.serverModels = append(opts.serverModels, entry(tag, m.Name, m.Capabilities, m.Details.ContextLength))
				}
			}
		}
	}
	return opts, nil
}
