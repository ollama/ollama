package cmd

import (
	"context"
	"errors"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/internal/modelref"
)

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

// A cloud-stub check or /list may already have fetched a fresh list.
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

func (t *taskSession) modelPicker(cmd string) (chatui.Reply, error) {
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
	reply := chatui.Reply{Picker: cmd, Items: items}
	if p := t.modelRefresh; p != nil {
		reply.RefreshItems = func() ([]tui.SelectItem, error) {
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
		return chatui.Reply{}, err
	}
	return reply, nil
}

func (inv modelInventory) items(cmd string, cloudEnabled bool) ([]tui.SelectItem, error) {
	var items []tui.SelectItem
	seen := map[string]bool{}
	add := func(name, desc string, cloud bool) {
		if cloud && (!cloudEnabled || cmd == "/local") || !cloud && cmd == "/cloud" {
			return
		}
		id := agent.InteractiveModelID(name, cloud)
		if !seen[id] {
			items = append(items, tui.SelectItem{Name: id, Description: terminalText(desc)})
			seen[id] = true
		}
	}
	if inv.list != nil {
		for _, m := range inv.list.Models {
			add(m.Name, m.Details.ParameterSize, m.RemoteHost != "" || modelref.HasExplicitCloudSource(m.Name))
		}
	}
	if cloudEnabled && cmd != "/local" && cmd != "/load" {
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
