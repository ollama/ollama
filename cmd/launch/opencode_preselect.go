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
	output, err := oc.output(preflight, "api", "GET", "/api/config"+query)
	var documents []openCodeConfigDocument
	if err != nil || json.Unmarshal(output, &documents) != nil ||
		slices.ContainsFunc(documents, func(document openCodeConfigDocument) bool {
			return len(document.Info.Model) != 0
		}) {
		return ""
	}

	model := openCodeInitialModel(preflight, oc, directory, query)
	if model == "" || !openCodeHasNoRecentModel(preferences) {
		return ""
	}
	payload, err := json.Marshal(map[string]map[string]string{
		"location": {"directory": directory},
		"model":    {"providerID": "ollama", "id": model},
	})
	if err != nil {
		return ""
	}
	create, cancelCreate := context.WithTimeout(ctx, 2*time.Second)
	defer cancelCreate()
	output, err = oc.output(create, "api", "session.create", "--data", string(payload))
	var session struct {
		Data struct {
			ID       string
			Location struct{ Directory string }
			Model    struct{ ProviderID, ID string }
		}
	}
	if err != nil || json.Unmarshal(output, &session) != nil ||
		session.Data.Location.Directory != directory || session.Data.Model.ProviderID != "ollama" ||
		session.Data.Model.ID != model {
		return ""
	}
	return session.Data.ID
}

func openCodeInitialModel(ctx context.Context, oc *openCodeCommands, directory, query string) string {
	var preferred struct {
		Output struct{ State, Model string }
	}
	type catalogModel struct {
		ProviderID, ID string
		Enabled        bool
	}
	ticker := time.NewTicker(150 * time.Millisecond)
	defer ticker.Stop()
	// The catalog can return a snapshot before the plugin has registered or
	// Ollama discovery has completed, even after plugin add succeeds.
	for ctx.Err() == nil {
		if preferred.Output.Model == "" {
			output, err := oc.output(ctx, "api", "POST", "/api/rpc/ollama.setup/defaultModel"+query, "--data", `{"input":{}}`)
			if err == nil && (json.Unmarshal(output, &preferred) != nil ||
				preferred.Output.State != "installed" || preferred.Output.Model == "") {
				return ""
			}
		}
		if preferred.Output.Model != "" {
			var catalog struct {
				Location struct{ Directory string }
				Data     []catalogModel
			}
			output, err := oc.output(ctx, "api", "GET", "/api/model"+query)
			if err != nil || json.Unmarshal(output, &catalog) != nil || catalog.Location.Directory != directory {
				return ""
			}
			if slices.ContainsFunc(catalog.Data, func(entry catalogModel) bool {
				return entry.ProviderID == "ollama" && entry.ID == preferred.Output.Model && entry.Enabled
			}) {
				return preferred.Output.Model
			}
		}
		select {
		case <-ctx.Done():
			return ""
		case <-ticker.C:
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
