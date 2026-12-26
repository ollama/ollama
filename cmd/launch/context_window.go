package launch

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/manifest"
)

type contextModelRef struct {
	name   string
	format string
	digest string
}

// LoadedContextWindow reports the context length model is currently running
// with, per the server's process list. On MLX this is the reported serving
// limit. Returns 0 when the length cannot be determined.
func LoadedContextWindow(ctx context.Context, client *api.Client, model string) int {
	return loadedContextWindow(ctx, client, contextModelRef{name: model})
}

func loadedContextWindow(ctx context.Context, client *api.Client, model contextModelRef) int {
	if client == nil || strings.TrimSpace(model.name) == "" {
		return 0
	}
	resp, err := client.ListRunning(ctx)
	if err != nil {
		return 0
	}
	return processContextWindow(model, resp)
}

// loadModelContextLength schedules the model with its default options and reads
// the context from the loaded runner. An empty request only loads the model.
func loadModelContextLength(ctx context.Context, client *api.Client, model contextModelRef) (int, error) {
	// A request with tools gets at least the context that agents need.
	tools := api.Tools{{Type: "function", Function: api.ToolFunction{Name: "load"}}}
	err := client.Chat(ctx, &api.ChatRequest{Model: model.name, Tools: tools}, func(api.ChatResponse) error { return nil })
	var status api.StatusError
	if errors.As(err, &status) && status.StatusCode == http.StatusBadRequest {
		// The model doesn't support tools.
		err = client.Generate(ctx, &api.GenerateRequest{Model: model.name}, func(api.GenerateResponse) error { return nil })
	}
	if err != nil {
		return 0, err
	}

	lookupCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	return loadedContextWindow(lookupCtx, client, model), nil
}

func processContextWindow(model contextModelRef, resp *api.ProcessResponse) int {
	if resp == nil {
		return 0
	}

	// Callers that specify a format need an unambiguous match even when the
	// selected manifest's digest was unavailable in the launcher inventory.
	requireUnique := model.format != "" && model.digest == ""
	found := false
	length := 0
	for _, running := range resp.Models {
		if model.format != "" && model.format != running.Details.Format {
			continue
		}
		if model.digest != "" && !manifest.SameDigest(model.digest, running.Digest) {
			continue
		}
		if !SameModelRef(model.name, running.Name) && !SameModelRef(model.name, running.Model) {
			continue
		}
		if !requireUnique && running.ContextLength > 0 {
			return running.ContextLength
		}
		if requireUnique {
			if found {
				return 0
			}
			found = true
			length = max(0, running.ContextLength)
		}
	}
	return length
}

// SameModelRef reports whether two references name the same model, tolerating
// an explicit ":latest" tag and an unspecified source on either side.
func SameModelRef(a, b string) bool {
	a = comparableModelRef(a)
	b = comparableModelRef(b)
	if strings.EqualFold(a, b) {
		return true
	}
	pa, errA := modelref.ParseRef(a)
	pb, errB := modelref.ParseRef(b)
	if errA != nil || errB != nil {
		return false
	}
	if !strings.EqualFold(comparableModelRef(pa.Base), comparableModelRef(pb.Base)) {
		return false
	}
	return pa.Source == pb.Source ||
		pa.Source == modelref.ModelSourceUnspecified ||
		pb.Source == modelref.ModelSourceUnspecified
}

func comparableModelRef(value string) string {
	value = strings.TrimSpace(value)
	if strings.HasSuffix(strings.ToLower(value), ":latest") {
		return strings.TrimSpace(value[:len(value)-len(":latest")])
	}
	return value
}
