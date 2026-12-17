//go:build windows || darwin

package ui

import (
	"context"
	"encoding/json"
	"errors"

	"github.com/ollama/ollama/cmd/launch"
)

// Apps connects apps on this computer, such as Claude Desktop, to Ollama.
// An app's state, and what an action returns, are JSON the page reads.
type Apps interface {
	// List names the apps it connects, such as claude and chatgpt.
	List() []string
	// State returns an app's state: its saved settings, or with catalog,
	// the models it can use too, which takes longer.
	State(ctx context.Context, app string, catalog bool) (any, error)
	// Do runs an action on an app, such as connect, with its arguments.
	Do(ctx context.Context, app, action string, args json.RawMessage) (any, error)
}

// Launched is an app the person starts from a terminal with Ollama's
// models, with a command such as ollama launch opencode.
type Launched struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Installed   bool   `json:"installed"`
	Command     string `json:"command"`
}

// AppList is the apps: the ones the app connects, such as claude, and the
// ones started from a terminal.
type AppList struct {
	Connected []string   `json:"connected"`
	Launched  []Launched `json:"launched"`
}

// launchOrder is the order the Ollama app lists them in. The rest follow.
var launchOrder = []string{"claude", "codex", "openclaw", "opencode", "hermes", "hermes-desktop", "droid", "pi", "cline"}

// launched lists the apps started with ollama launch, and the terminal.
// ChatGPT is left out: the native app connects it.
func launched() []Launched {
	infos := launch.ListIntegrationInfos()
	byName := make(map[string]launch.IntegrationInfo, len(infos))
	for _, info := range infos {
		byName[info.Name] = info
	}
	seen := map[string]bool{"chatgpt": true}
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
	list := make([]Launched, 0, len(ordered)+1)
	for _, info := range ordered {
		list = append(list, Launched{
			ID: info.Name, Name: info.DisplayName, Description: info.Description,
			Installed: launch.IsIntegrationInstalled(info.Name), Command: "ollama launch " + info.Name,
		})
	}
	return append(list, Launched{ID: "terminal", Name: "Terminal", Description: "Run local models from your terminal", Installed: true, Command: "ollama"})
}

// apps runs an apps operation: apps.list lists the apps, and the rest go to
// the native app, such as apps.state and apps.connect.
func (s *Server) apps(ctx context.Context, action string, args json.RawMessage) (any, error) {
	native := s.Host.Apps
	if action == "list" {
		list := AppList{Connected: []string{}, Launched: launched()}
		if native != nil {
			list.Connected = native.List()
		}
		return list, nil
	}
	var a struct {
		App     string          `json:"app"`
		Catalog bool            `json:"catalog"`
		Args    json.RawMessage `json:"args"`
	}
	if err := decode(args, &a); err != nil {
		return nil, err
	}
	if native == nil {
		return nil, errors.New("this app can't connect other apps yet")
	}
	if action == "state" {
		return native.State(ctx, a.App, a.Catalog)
	}
	return native.Do(ctx, a.App, action, a.Args)
}
