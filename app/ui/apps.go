//go:build windows || darwin || linux

package ui

import (
	"github.com/ollama/ollama/cmd/launch"
)

// Launched is an app the person starts from a terminal with Ollama's
// models, with a command such as ollama launch opencode.
type Launched struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Installed   bool   `json:"installed"`
	Command     string `json:"command"`
}

// launchOrder is the order the Ollama app lists them in. The rest follow.
var launchOrder = []string{"chatgpt", "claude", "codex", "openclaw", "opencode", "hermes", "hermes-desktop", "droid", "pi", "cline"}

// launched lists the apps started with ollama launch, and the terminal.
func launched() []Launched {
	infos := launch.ListIntegrationInfos()
	byName := make(map[string]launch.IntegrationInfo, len(infos))
	for _, info := range infos {
		byName[info.Name] = info
	}
	seen := map[string]bool{}
	var ordered []launch.IntegrationInfo
	for _, name := range launchOrder {
		if info, ok := byName[name]; ok {
			ordered = append(ordered, info)
			seen[name] = true
		}
	}
	for _, info := range infos {
		if !seen[info.Name] {
			ordered = append(ordered, info)
		}
	}
	list := make([]Launched, 0, len(ordered)+2)
	// ollama launch's own menu leaves it out.
	if c := (&launch.ClaudeDesktop{}); c.Supported() == nil {
		list = append(list, Launched{
			ID: "claude-desktop", Name: c.String(), Description: "Use Ollama models in Claude Desktop",
			Installed: launch.ClaudeDesktopInstalled(), Command: "ollama launch claude-desktop",
		})
	}
	for _, info := range ordered {
		list = append(list, Launched{
			ID: info.Name, Name: info.DisplayName, Description: info.Description,
			Installed: launch.IsIntegrationInstalled(info.Name), Command: "ollama launch " + info.Name,
		})
	}
	return append(list, Launched{ID: "terminal", Name: "Terminal", Description: "Run local models from your terminal", Installed: true, Command: "ollama"})
}
