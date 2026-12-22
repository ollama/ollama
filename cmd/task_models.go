package cmd

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/internal/modelref"
)

func showRunModel(ctx context.Context, client *api.Client, name, runner string, allowCloud bool) (*api.ShowResponse, string, error) {
	if !allowCloud && modelref.HasExplicitCloudSource(name) {
		return nil, name, errors.New("cloud is disabled")
	}
	info, err := client.Show(ctx, &api.ShowRequest{Model: name, Runner: runner})
	// An installed model takes precedence over the legacy cloud/ alias.
	var status api.StatusError
	if allowCloud && strings.HasPrefix(name, "cloud/") && errors.As(err, &status) && status.StatusCode == 404 {
		if alias := agent.ModelID(name); alias != name {
			name = alias
			info, err = client.Show(ctx, &api.ShowRequest{Model: name, Runner: runner})
		}
	}
	return info, name, err
}

// The command loop owns the cache. A refresh publishes a separate snapshot
// by closing ready, so an open picker can keep using the previous rows.
type modelInventory struct {
	list            *api.ListResponse
	recommendations []api.ModelRecommendation
	expires         time.Time
}

type modelRefresh struct {
	ready     chan struct{}
	cancel    context.CancelFunc
	inventory modelInventory
	err       error
}

const modelInventoryTTL = 30 * time.Second

func (t *taskSession) replaceInventory(inv modelInventory) {
	if p := t.modelRefresh; p != nil {
		p.cancel()
		t.modelRefresh = nil
	}
	t.inventory = inv
}

func (t *taskSession) refreshModels(installed *api.ListResponse) {
	if installed != nil {
		inv := t.inventory
		inv.list = installed
		t.replaceInventory(inv)
		if !t.cloudEnabled {
			t.inventory.expires = time.Now().Add(modelInventoryTTL)
			return
		}
		if time.Now().Before(t.inventory.expires) {
			return
		}
	}
	ctx, cancel := context.WithTimeout(t.sessionCtx, 5*time.Second)
	pending := &modelRefresh{ready: make(chan struct{}), cancel: cancel, inventory: t.inventory}
	t.modelRefresh = pending
	client, cloud := t.client, t.cloudEnabled
	go func() {
		defer close(pending.ready)
		defer cancel()
		if installed == nil {
			list, err := client.List(ctx)
			if err != nil {
				pending.err = err
				return
			}
			pending.inventory.list = list
		}
		if cloud {
			if recs, err := client.ModelRecommendationsExperimental(ctx); err == nil {
				pending.inventory.recommendations = recs.Recommendations
			}
		}
		pending.inventory.expires = time.Now().Add(modelInventoryTTL)
	}()
}

func (t *taskSession) modelLabel() string {
	if t.cloud && t.info != nil && !modelref.HasExplicitCloudSource(t.opts.Model) {
		// A saved alias may have a different name from its remote model.
		id := agent.InteractiveModelID(t.opts.Model, false)
		if id != agent.InteractiveModelID(t.info.RemoteModel, false) {
			return id + " (cloud)"
		}
	}
	return agent.InteractiveModelID(t.opts.Model, t.cloud)
}

func (t *taskSession) reviewerPicker(cmd string) (chatui.Picker, error) {
	picker, err := t.modelPicker(cmd)
	picker.Title, picker.Current = "Select a reviewer", agent.InteractiveModelID(t.reviewer(), false)
	return picker, err
}

func (t *taskSession) modelPicker(cmd string) (chatui.Picker, error) {
	if p := t.modelRefresh; p != nil {
		select {
		case <-p.ready:
			t.replaceInventory(p.inventory)
		default:
		}
	}
	if t.modelRefresh == nil && !time.Now().Before(t.inventory.expires) {
		t.refreshModels(nil)
	}
	cloud := t.cloudEnabled
	items, err := t.inventory.items(cmd, cloud)
	picker := chatui.Picker{Command: cmd, Title: "Select a model", Current: agent.InteractiveModelID(t.opts.Model, false), Items: items}
	if p := t.modelRefresh; p != nil {
		picker.RefreshItems = func() ([]tui.SelectItem, error) {
			<-p.ready
			if p.err != nil {
				if len(items) > 0 {
					return items, nil
				}
				return nil, p.err
			}
			return p.inventory.items(cmd, cloud)
		}
	} else if err != nil {
		return chatui.Picker{}, err
	}
	return picker, nil
}

func (inv modelInventory) items(cmd string, cloudEnabled bool) ([]tui.SelectItem, error) {
	var items []tui.SelectItem
	seen := map[string]bool{}
	add := func(name, desc string, cloud bool) {
		if cloud && !cloudEnabled {
			return
		}
		id := agent.InteractiveModelID(name, false)
		value := ""
		if cloud && !modelref.HasExplicitCloudSource(name) {
			// A local manifest backed by a remote model has its own lookup name.
			value = name
			desc = strings.TrimSpace("cloud " + desc)
		}
		if !seen[id] {
			items = append(items, tui.SelectItem{Name: id, Value: value, Description: tui.TerminalText(desc)})
			seen[id] = true
		}
	}
	if inv.list != nil {
		for _, m := range inv.list.Models {
			add(m.Name, m.Details.ParameterSize, m.RemoteHost != "" || m.RemoteModel != "" || modelref.HasExplicitCloudSource(m.Name))
		}
	}
	if cloudEnabled && cmd != "/load" {
		for _, m := range inv.recommendations {
			if modelref.HasExplicitCloudSource(m.Model) {
				add(m.Model, m.Description, true)
			}
		}
	}
	if len(items) == 0 {
		return nil, errors.New("no matching models")
	}
	return items, nil
}
