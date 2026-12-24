//go:build darwin

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/ollama/ollama/cmd/launch"
	"github.com/ollama/ollama/internal/proxy"
)

// desktop connects Claude Desktop and ChatGPT to Ollama for the page.
// Operations run off the main thread, so finding the models they can use
// doesn't hold up the window.
type desktop struct{}

func (desktop) List() []string { return []string{"claude", "chatgpt"} }

// State returns an app's state: the saved settings at once, or with
// catalog, the models it can use too, which takes longer.
func (desktop) State(ctx context.Context, app string, catalog bool) (any, error) {
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	switch app {
	case "claude":
		status := claudeDesktopSettingsSummary()
		if catalog && status.Installed && status.Used {
			status = claudeDesktopConnectionStatus(ctx)
		}
		return status, late(ctx)
	case "chatgpt":
		settings := codexDesktopSettingsSummary()
		result := codexDesktopModelsSettingsResult{Settings: settings}
		if catalog && settings.Installed {
			var err error
			result.Settings, err = codexDesktopSettingsWithInventory(ctx, settings)
			if err != nil {
				slog.Warn("failed to read ChatGPT's models", "error", err)
				result.Warning = codexDesktopModelRefreshError(result.Settings)
			}
		}
		return map[string]any{"status": getCodexDesktopStatus(), "models": result}, late(ctx)
	}
	return nil, fmt.Errorf("no app %q", app)
}

// late says a state took too long to read, in words for the page.
func late(ctx context.Context) error {
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return errors.New("Ollama is taking a while to answer. Try again in a moment")
	}
	return ctx.Err()
}

// Do runs an action on an app, such as connect, with its arguments.
func (desktop) Do(_ context.Context, app, action string, args json.RawMessage) (any, error) {
	var a struct {
		On       bool              `json:"on"`
		Restart  bool              `json:"restart"`
		Mappings map[string]string `json:"mappings"`
		Models   []string          `json:"models"`
	}
	if len(args) > 0 {
		if err := json.Unmarshal(args, &a); err != nil {
			return nil, err
		}
	}
	claude := func(applied bool, err error) claudeDesktopActionResult {
		r := claudeDesktopActionResult{Status: getClaudeDesktopConnectionStatus(), MappingsApplied: applied}
		if err != nil {
			r.Error = err.Error()
			r.RestartConfirmationRequired = errors.Is(err, launch.ErrClaudeDesktopRestartConfirmationRequired)
		}
		return r
	}
	chatgpt := func(err error) codexDesktopModelsSettingsResult {
		models, statusErr := getCodexDesktopModelsSettings()
		r := codexDesktopModelsSettingsResult{Settings: models}
		switch {
		case errors.Is(err, errCodexDesktopRestartConfirmationRequired):
			r.RestartConfirmationRequired = true
		case err != nil:
			r.Error = err.Error()
		case statusErr != nil:
			r.Warning = codexDesktopModelRefreshError(models)
		}
		return r
	}

	switch app + "." + action {
	case "claude.connect":
		return claude(false, setClaudeDesktopConnection(a.On, a.Restart)), nil
	case "claude.prepare":
		return claude(false, prepareClaudeDesktopConnection()), nil
	case "claude.open":
		return claude(false, openClaudeDesktopApplication()), nil
	case "claude.install":
		return requestClaudeDesktopInstall(), nil
	case "claude.mappings":
		return claude(applyClaudeDesktopMappings(a.Mappings, a.Restart)), nil
	case "claude.resetMappings":
		return claude(resetClaudeDesktopMappings(a.Restart)), nil
	case "claude.autoMode":
		return claude(false, setClaudeDesktopAutoMode(a.On, a.Restart)), nil
	case "claude.requests":
		return claudeDesktopRequestCount(), nil
	case "chatgpt.connect":
		return changeCodexDesktopConnection(a.On, a.Restart), nil
	case "chatgpt.install":
		return requestCodexDesktopInstall(), nil
	case "chatgpt.models":
		return chatgpt(applyCodexDesktopModels(a.Models, a.Restart)), nil
	case "chatgpt.resetModels":
		return chatgpt(resetCodexDesktopModels()), nil
	case "chatgpt.requests":
		return codexDesktop.OllamaRequestCount(), nil
	case "chatgpt.used":
		return nil, markCodexDesktopIntegrationUsed()
	}
	return nil, fmt.Errorf("%s can't %s", app, action)
}

func codexDesktopModelRefreshError(settings codexDesktopModelsSettings) string {
	if len(settings.Selected) > 0 {
		return "Couldn’t refresh available models. Your saved models are unchanged."
	}
	return "Couldn’t refresh available models. Try again."
}

func claudeDesktopSettingsSummary() claudeDesktopStatus {
	status := getClaudeDesktopConnectionSummary()
	selected := activeClaudeDesktopModels()
	mappings := proxy.ClaudeDesktopMappings(selected)
	if saved := launch.ClaudeDesktopModelMappings(); len(saved) > 0 {
		mappings = saved
	}
	for _, route := range proxy.ClaudeDesktopRoutes() {
		status.Mappings = append(status.Mappings, claudeDesktopMappingStatus{
			RouteID: route.ID, RouteName: route.DisplayName, Model: mappings[route.ID],
		})
	}
	for _, model := range selected {
		name := model.Name
		if model.Cloud {
			name = model.OllamaModel
		}
		status.Models = append(status.Models, claudeDesktopModelStatus{
			Name: name, DisplayName: name, Cloud: model.Cloud, Selected: true,
			Availability: "unknown", AutoMode: claudeDesktopModelSupportsAutoMode(model),
		})
	}
	for _, mapping := range status.Mappings {
		name := mapping.Model
		known := false
		for _, model := range status.Models {
			known = known || model.Name == name
		}
		if name != "" && !known {
			status.Models = append(status.Models, claudeDesktopModelStatus{
				Name: name, DisplayName: name, Selected: true, Availability: "unknown",
			})
		}
	}
	autoMode, err := launch.ClaudeDesktopAutoModeEnabled()
	status.AutoMode = autoMode
	if err != nil && status.Error == "" {
		status.Error = err.Error()
	}
	return status
}
