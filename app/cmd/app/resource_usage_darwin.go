//go:build darwin

package main

// #include <stdbool.h>
// #include <stdlib.h>
import "C"

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"time"

	"golang.org/x/sys/unix"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
)

// resourceUsage is what the menubar shows: memory and disk split into model
// data and cache, plus each model's recent token use.
type resourceUsage struct {
	Memory usageSplit   `json:"memory"`
	Disk   usageSplit   `json:"disk"`
	Models []modelUsage `json:"models"`
	Error  string       `json:"error,omitempty"`
}

// usageSplit divides a resource between model data and cache.
type usageSplit struct {
	Models   int64 `json:"models"`
	Cache    int64 `json:"cache"`
	Capacity int64 `json:"capacity"`
	Free     int64 `json:"free,omitempty"`
}

// modelUsage is one row of the Tokens list: every local model on disk, plus
// cloud models with requests in the last 24 hours. Active rows (see active)
// draw in the label color and the rest are grayed out.
type modelUsage struct {
	Name        string `json:"name"`
	Loaded      bool   `json:"loaded"`
	Cloud       bool   `json:"cloud"`
	Requests1h  int    `json:"requests_1h"`
	Requests24h int    `json:"requests_24h"`
	// Tokens are prompt plus generated tokens.
	Tokens1h  int64 `json:"tokens_1h"`
	Tokens24h int64 `json:"tokens_24h"`

	// Per-model shares of the Memory and Disk bars.
	MemoryModel int64 `json:"memory_model,omitempty"`
	MemoryCache int64 `json:"memory_cache,omitempty"`
	DiskSize    int64 `json:"disk_size,omitempty"`

	// Color is the model's palette slot in the bars and list, or -1 for none:
	// cloud models, and local models grouped into "Other".
	Color int `json:"color"`
}

// modelPaletteSize matches the view's palette. With more local models than
// slots, the overflow shares one "Other" color.
const modelPaletteSize = 8

// assignModelColors gives each local model a palette slot from a hash of its
// name, so a model keeps its color across refreshes and restarts. Colliding
// models probe to the next free slot, visiting names in sorted order so the
// result depends only on the set of models. When there are more models than
// slots, loaded models and then the largest on disk get colors; the rest
// share "Other".
func assignModelColors(models []modelUsage) {
	var local []int
	for i := range models {
		models[i].Color = -1
		if !models[i].Cloud {
			local = append(local, i)
		}
	}
	if len(local) > modelPaletteSize {
		slices.SortStableFunc(local, func(a, b int) int {
			if models[a].Loaded != models[b].Loaded {
				if models[a].Loaded {
					return -1
				}
				return 1
			}
			return cmp.Compare(models[b].DiskSize, models[a].DiskSize)
		})
		// Seven colors plus the gray Other segment keeps hues distinguishable.
		local = local[:modelPaletteSize-1]
	}
	slices.SortFunc(local, func(a, b int) int { return cmp.Compare(models[a].Name, models[b].Name) })

	var used [modelPaletteSize]bool
	for _, i := range local {
		h := fnv.New32a()
		h.Write([]byte(models[i].Name))
		slot := int(h.Sum32() % modelPaletteSize)
		for used[slot] {
			slot = (slot + 1) % modelPaletteSize
		}
		used[slot] = true
		models[i].Color = slot
	}
}

// active reports whether the model is ready to answer now: loaded locally,
// or a cloud model (listed only while in recent use).
func (m modelUsage) active() bool {
	return m.Loaded || m.Cloud
}

// isCloudModelName matches cloud model references such as "gpt-oss:20b-cloud"
// or "glm:cloud".
func isCloudModelName(name string) bool {
	return strings.HasSuffix(name, ":cloud") || strings.HasSuffix(name, "-cloud")
}

type modelRequestCount struct {
	Name        string `json:"name"`
	Requests1h  int    `json:"requests_1h"`
	Requests24h int    `json:"requests_24h"`
	Tokens1h    int64  `json:"tokens_1h"`
	Tokens24h   int64  `json:"tokens_24h"`
}

type resourceUsageClient interface {
	ListRunning(context.Context) (*api.ProcessResponse, error)
	List(context.Context) (*api.ListResponse, error)
	// RequestCounts returns per-model requests and tokens over the last hour
	// and day.
	RequestCounts(context.Context) ([]modelRequestCount, error)
}

type ollamaResourceUsageClient struct {
	*api.Client
}

func (c ollamaResourceUsageClient) RequestCounts(ctx context.Context) ([]modelRequestCount, error) {
	url := envconfig.ConnectableHost().JoinPath("/api/experimental/usage")
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url.String(), nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("usage request failed: %s", resp.Status)
	}
	var body struct {
		Models []modelRequestCount `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		return nil, err
	}
	return body.Models, nil
}

var resourceUsageClientFactory = func() (resourceUsageClient, error) {
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return nil, err
	}
	return ollamaResourceUsageClient{client}, nil
}

func collectResourceUsage(ctx context.Context, client resourceUsageClient) resourceUsage {
	var usage resourceUsage
	if memsize, err := unix.SysctlUint64("hw.memsize"); err == nil {
		usage.Memory.Capacity = int64(memsize)
	}
	var fs unix.Statfs_t
	if err := unix.Statfs(envconfig.Models(), &fs); err == nil {
		usage.Disk.Capacity = int64(fs.Blocks) * int64(fs.Bsize)
		usage.Disk.Free = int64(fs.Bavail) * int64(fs.Bsize)
	}
	// Disk cache stays 0 until the runners page KV data to disk.

	running, err := client.ListRunning(ctx)
	if err != nil {
		usage.Error = "Ollama is not running"
		return usage
	}
	// Installed models and request counts are optional detail.
	installed, err := client.List(ctx)
	if err != nil {
		slog.Debug("resource usage: listing models failed", "error", err)
		installed = &api.ListResponse{}
	}
	counts, err := client.RequestCounts(ctx)
	if err != nil {
		slog.Debug("resource usage: request counts unavailable", "error", err)
	}

	// Index by position: appending can move the slice's backing array.
	byName := map[string]int{}
	add := func(name string) int {
		if i, ok := byName[name]; ok {
			return i
		}
		byName[name] = len(usage.Models)
		usage.Models = append(usage.Models, modelUsage{Name: name})
		return len(usage.Models) - 1
	}
	// Local models are listed while they're on disk. Cloud models are listed
	// only while they have requests in the last 24 hours (added below).
	cloudInstalled := map[string]bool{}
	for _, m := range installed.Models {
		if m.RemoteHost != "" {
			cloudInstalled[m.Name] = true
			continue
		}
		usage.Disk.Models += m.Size
		usage.Models[add(m.Name)].DiskSize = m.Size
	}

	for _, m := range running.Models {
		cache := int64(0)
		if mem := m.Memory; mem != nil {
			cache = mem.KVCache + mem.KVSnapshots
		}
		model := max(0, m.Size-cache)
		usage.Memory.Cache += cache
		usage.Memory.Models += model
		i := add(m.Name)
		usage.Models[i].Loaded = true
		usage.Models[i].MemoryModel = model
		usage.Models[i].MemoryCache = cache
	}

	for _, c := range counts {
		i, ok := byName[c.Name]
		if !ok {
			if (c.Requests24h == 0 && c.Tokens24h == 0) || !(cloudInstalled[c.Name] || isCloudModelName(c.Name)) {
				continue // a local model deleted since, or aged out
			}
			i = add(c.Name)
			usage.Models[i].Cloud = true
		}
		usage.Models[i].Requests1h = c.Requests1h
		usage.Models[i].Requests24h = c.Requests24h
		usage.Models[i].Tokens1h = c.Tokens1h
		usage.Models[i].Tokens24h = c.Tokens24h
	}

	slices.SortStableFunc(usage.Models, func(a, b modelUsage) int {
		if a.active() != b.active() {
			if a.active() {
				return -1
			}
			return 1
		}
		if c := cmp.Compare(b.Tokens24h, a.Tokens24h); c != 0 {
			return c
		}
		if c := cmp.Compare(b.Requests24h, a.Requests24h); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
	})
	assignModelColors(usage.Models)
	return usage
}

// unloadModel asks the server to unload name. Like `ollama stop`, the server
// waits for in-flight requests on the model to finish first.
func unloadModel(ctx context.Context, client *api.Client, name string) error {
	return client.Generate(ctx, &api.GenerateRequest{
		Model:     name,
		KeepAlive: &api.Duration{Duration: 0},
	}, func(api.GenerateResponse) error { return nil })
}

// UnloadModel asks the server to unload the named model and reports whether
// it accepted. It blocks on the local server, so call it off the main thread.
//
//export UnloadModel
func UnloadModel(name *C.char) C.bool {
	model := C.GoString(name)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	client, err := api.ClientFromEnvironment()
	if err == nil {
		err = unloadModel(ctx, client, model)
	}
	if err != nil {
		slog.Warn("unload from menu failed", "model", model, "error", err)
		return C._Bool(false)
	}
	slog.Info("unloaded model from menu", "model", model)
	return C._Bool(true)
}

// deleteModel removes name from disk, as `ollama rm` does.
func deleteModel(ctx context.Context, client *api.Client, name string) error {
	return client.Delete(ctx, &api.DeleteRequest{Model: name})
}

// DeleteModel deletes the named model and returns an empty string on success,
// or the error to show. It blocks on the local server, so call it off the main
// thread. The caller frees the result.
//
//export DeleteModel
func DeleteModel(name *C.char) *C.char {
	model := C.GoString(name)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	client, err := api.ClientFromEnvironment()
	if err == nil {
		err = deleteModel(ctx, client, model)
	}
	if err != nil {
		slog.Warn("delete from menu failed", "model", model, "error", err)
		return C.CString(err.Error())
	}
	slog.Info("deleted model from menu", "model", model)
	return C.CString("")
}

// ResourceUsageJSON returns the current resourceUsage as JSON. It blocks on the
// local server, so call it off the main thread. The caller frees the result.
//
//export ResourceUsageJSON
func ResourceUsageJSON() *C.char {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	var usage resourceUsage
	client, err := resourceUsageClientFactory()
	if err != nil {
		usage.Error = "Ollama is not running"
	} else {
		usage = collectResourceUsage(ctx, client)
	}
	data, err := json.Marshal(usage)
	if err != nil {
		return C.CString("{}")
	}
	return C.CString(string(data))
}
