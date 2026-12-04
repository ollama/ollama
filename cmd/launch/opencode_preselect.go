package launch

import (
	"context"
	"encoding/json"
	"errors"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"time"
)

type openCodeLocation struct{ Directory string }

type openCodeCatalogModel struct {
	ProviderID, ID string
	Enabled        bool
}

// preselectOpenCodeSession opens fresh profiles directly on their Ollama model.
// If the project's plugin or catalog is still loading, the TUI can select it
// through the usual guarded startup path instead.
func preselectOpenCodeSession(ctx context.Context, oc *openCodeCommands) string {
	state := os.Getenv("XDG_STATE_HOME")
	if state == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return ""
		}
		state = filepath.Join(home, ".local", "state")
	}
	if !filepath.IsAbs(state) {
		return ""
	}
	preferences := filepath.Join(state, "opencode", "model.json")
	if !openCodeHasNoRecentModel(preferences) {
		return ""
	}

	directory, err := os.Getwd()
	if err != nil {
		return ""
	}
	directory, err = filepath.EvalSymlinks(directory)
	if err != nil {
		return ""
	}
	query := "?" + url.Values{"location[directory]": {directory}}.Encode()

	preflight, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	var documents []openCodeConfigDocument
	if oc.readJSON(preflight, &documents, "api", "GET", "/api/config"+query) != nil {
		return ""
	}
	for _, document := range documents {
		if len(document.Info.Model) != 0 {
			return ""
		}
	}

	model := openCodeInitialModel(preflight, oc, directory, query)
	if model == "" || !openCodeHasNoRecentModel(preferences) {
		return ""
	}
	// The payload contains only maps and strings, all supported by Marshal.
	payload, _ := json.Marshal(map[string]map[string]string{
		"location": {"directory": directory},
		"model":    {"providerID": "ollama", "id": model},
	})
	create, cancelCreate := context.WithTimeout(ctx, 2*time.Second)
	defer cancelCreate()
	var session struct {
		Data struct {
			ID       string
			Location openCodeLocation
			Model    openCodeCatalogModel
		}
	}
	if oc.readJSON(create, &session, "api", "session.create", "--data", string(payload)) != nil ||
		session.Data.Location.Directory != directory || session.Data.Model.ProviderID != "ollama" ||
		session.Data.Model.ID != model {
		return ""
	}
	return session.Data.ID
}

func openCodeInitialModel(ctx context.Context, oc *openCodeCommands, directory, query string) string {
	var model string
	// The catalog can return a snapshot before the plugin has registered or
	// Ollama discovery has completed, even after plugin add succeeds.
	for ctx.Err() == nil {
		if model == "" {
			var preferred struct{ Output struct{ State, Model string } }
			output, err := oc.output(ctx, "api", "POST", "/api/rpc/ollama.setup/defaultModel"+query, "--data", `{"input":{}}`)
			if err == nil {
				if json.Unmarshal(output, &preferred) != nil || preferred.Output.State != "installed" || preferred.Output.Model == "" {
					return ""
				}
				model = preferred.Output.Model
			}
		}
		if model != "" {
			var catalog struct {
				Location openCodeLocation
				Data     []openCodeCatalogModel
			}
			if oc.readJSON(ctx, &catalog, "api", "GET", "/api/model"+query) != nil || catalog.Location.Directory != directory {
				return ""
			}
			if slices.ContainsFunc(catalog.Data, func(entry openCodeCatalogModel) bool {
				return entry.ProviderID == "ollama" && entry.ID == model && entry.Enabled
			}) {
				return model
			}
		}
		if !waitForOpenCodeRetry(ctx, 150*time.Millisecond) {
			break
		}
	}
	return ""
}

func openCodeHasNoRecentModel(path string) bool {
	data, err := os.ReadFile(path)
	if err != nil {
		return errors.Is(err, os.ErrNotExist)
	}
	var preferences struct{ Recent []json.RawMessage }
	return json.Unmarshal(data, &preferences) == nil && len(preferences.Recent) == 0
}
