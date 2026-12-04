package launch

import (
	"context"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/modelref"
)

// LoadedContextWindow reports the context length model is currently running
// with, per the server's process list. On MLX this is the reported serving
// limit. Returns 0 when the length cannot be determined.
func LoadedContextWindow(ctx context.Context, client *api.Client, model string) int {
	return loadedContextWindow(ctx, client, model, "")
}

func loadedContextWindow(ctx context.Context, client *api.Client, model, modelFormat string) int {
	if client == nil || strings.TrimSpace(model) == "" {
		return 0
	}
	resp, err := client.ListRunning(ctx)
	if err != nil {
		return 0
	}
	return processContextWindow(model, modelFormat, resp)
}

// loadModelContextLength schedules the model with its default options and reads
// the context from the loaded runner. An empty prompt only loads the model.
func loadModelContextLength(ctx context.Context, client *api.Client, model, modelFormat string) (int, error) {
	if err := client.Generate(ctx, &api.GenerateRequest{Model: model}, func(api.GenerateResponse) error { return nil }); err != nil {
		return 0, err
	}

	lookupCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	return loadedContextWindow(lookupCtx, client, model, modelFormat), nil
}

func processContextWindow(model, modelFormat string, resp *api.ProcessResponse) int {
	if resp == nil {
		return 0
	}
	for _, running := range resp.Models {
		// Different runner variants of the same tag can be loaded together.
		if running.ContextLength <= 0 || (modelFormat != "" && modelFormat != running.Details.Format) {
			continue
		}
		if SameModelRef(model, running.Name) || SameModelRef(model, running.Model) {
			return running.ContextLength
		}
	}
	return 0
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
