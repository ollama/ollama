//go:build windows || darwin

package ui

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
)

type installedAction struct {
	Model  string `json:"model"`
	Digest string `json:"digest"`
}

func localEngine() bool {
	host := envconfig.ConnectableHost().Hostname()
	return strings.EqualFold(host, "localhost") || net.ParseIP(host).IsLoopback()
}

func lookupInstalled(ctx context.Context, client *api.Client, name model.Name) (*api.ListModelResponse, error) {
	list, err := client.List(ctx)
	if err != nil {
		return nil, err
	}
	for i, item := range list.Models {
		if model.ParseName(item.Name).EqualFold(name) {
			return &list.Models[i], nil
		}
	}
	return nil, nil
}

func remoteTag(item *api.ListModelResponse) bool {
	return item.RemoteHost != "" || item.RemoteModel != "" || modelref.HasExplicitCloudSource(item.Name)
}

func decodeModelRequest(w http.ResponseWriter, r *http.Request, target any, maxBytes int64) int {
	if !localEngine() {
		return http.StatusForbidden
	}
	return decodeDesktopJSON(w, r, target, maxBytes)
}

func invalidModelRequest(w http.ResponseWriter, status int) error {
	switch status {
	case http.StatusForbidden:
		return desktopError(w, status, "This action requires a local Ollama server.")
	case http.StatusUnsupportedMediaType:
		return desktopError(w, status, "Expected a JSON request.")
	default:
		return desktopError(w, status, "Invalid model request.")
	}
}

// A pull without a digest installs a new tag. Replacing, removing and unloading
// require the same local tag and digest the user saw when choosing the action.
func (s *Server) modelAction(w http.ResponseWriter, r *http.Request) error {
	var action installedAction
	if status := decodeModelRequest(w, r, &action, 4096); status != 0 {
		return invalidModelRequest(w, status)
	}
	name := model.ParseName(action.Model)
	if !name.IsValid() || strings.Contains(action.Model, "://") {
		return desktopError(w, 400, "Invalid model name.")
	}
	pulling := r.URL.Path == "/api/v1/models/pull"
	if pulling && (!publicModelName(action.Model) || modelref.HasExplicitCloudSource(action.Model)) {
		return desktopError(w, 400, "Only local models from the Ollama catalog can be downloaded.")
	}
	key := strings.ToLower(name.String())
	if _, busy := s.modelActions.LoadOrStore(key, struct{}{}); busy {
		return desktopError(w, 409, "Another action for this model is in progress.")
	}
	defer s.modelActions.Delete(key)
	client := s.inferenceClient()
	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()
	existing, err := lookupInstalled(ctx, client, name)
	if err != nil {
		return desktopError(w, 502, "Couldn’t read installed models. Check that Ollama is running.")
	}
	if existing == nil && (!pulling || action.Digest != "") || existing != nil && (action.Digest == "" || action.Digest != existing.Digest) {
		return desktopError(w, 409, "Installed models changed. Refresh the list and try again.")
	}
	// A cloud tag can be removed from the device without modifying its remote model.
	if r.Method == http.MethodDelete {
		if err := client.Delete(ctx, &api.DeleteRequest{Model: existing.Name}); err != nil {
			return desktopError(w, 502, "Couldn’t remove the local model. "+err.Error())
		}
		w.WriteHeader(http.StatusNoContent)
		return nil
	}
	if existing != nil && remoteTag(existing) {
		return desktopError(w, 400, "Cloud models don’t run on this device.")
	}
	if pulling {
		return streamModelPull(w, r, client, action.Model)
	}
	running, err := client.ListRunning(ctx)
	if err != nil {
		return desktopError(w, 502, "Couldn’t check which models are loaded.")
	}
	for _, item := range running.Models {
		if item.Digest != action.Digest || !strings.EqualFold(model.ParseName(item.Name).String(), key) {
			continue
		}
		req := &api.GenerateRequest{Model: existing.Name, KeepAlive: &api.Duration{Duration: 0}}
		if err := client.Generate(ctx, req, func(api.GenerateResponse) error { return nil }); err != nil {
			return desktopError(w, 502, "Couldn’t unload this model. "+err.Error())
		}
		break
	}
	w.WriteHeader(http.StatusNoContent)
	return nil
}

func streamModelPull(w http.ResponseWriter, r *http.Request, client *api.Client, name string) error {
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-store")
	out := json.NewEncoder(w)
	var last time.Time
	var layer string
	complete := false
	err := client.Pull(r.Context(), &api.PullRequest{Model: name}, func(p api.ProgressResponse) error {
		// Throttle just intermediate byte counts, never phase transitions or
		// completed layers. Closing the webview request cancels the pull.
		if p.Digest != "" && p.Digest == layer && p.Completed < p.Total && time.Since(last) < 120*time.Millisecond {
			return nil
		}
		last, layer = time.Now(), p.Digest
		if err := out.Encode(p); err != nil {
			return err
		}
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		complete = p.Status == "success"
		return nil
	})
	if r.Context().Err() == nil && (err != nil || !complete) {
		message := "Download interrupted. Try again to resume."
		if err != nil {
			message = err.Error()
		}
		return out.Encode(map[string]string{"error": message})
	}
	return nil
}
