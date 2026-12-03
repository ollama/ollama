//go:build darwin

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"github.com/ollama/ollama/api"
)

type fakeResourceUsageClient struct {
	running   *api.ProcessResponse
	runErr    error
	installed *api.ListResponse
	listErr   error
	counts    []modelRequestCount
	countErr  error
}

func (f fakeResourceUsageClient) ListRunning(context.Context) (*api.ProcessResponse, error) {
	return f.running, f.runErr
}

func (f fakeResourceUsageClient) List(context.Context) (*api.ListResponse, error) {
	return f.installed, f.listErr
}

func (f fakeResourceUsageClient) RequestCounts(context.Context) ([]modelRequestCount, error) {
	return f.counts, f.countErr
}

func TestCollectResourceUsage(t *testing.T) {
	client := fakeResourceUsageClient{
		running: &api.ProcessResponse{Models: []api.ProcessModelResponse{
			{Name: "mlx:latest", Size: 1000, Memory: &api.ProcessMemory{Weights: 600, KVCache: 250, KVSnapshots: 100}},
			{Name: "gguf:latest", Size: 400}, // total only: all counted as model memory
		}},
		installed: &api.ListResponse{Models: []api.ListModelResponse{
			{Name: "idle-b:latest", Size: 50},
			{Name: "mlx:latest", Size: 700},
			{Name: "gguf:latest", Size: 300},
			{Name: "idle-a:latest", Size: 2000},
			{Name: "idle-c:latest", Size: 10},
			{Name: "used-cloud:latest", Size: 400, RemoteHost: "https://ollama.com"},
			{Name: "unused-cloud:latest", Size: 400, RemoteHost: "https://ollama.com"},
		}},
		counts: []modelRequestCount{
			{Name: "idle-b:latest", Requests1h: 2, Requests24h: 7, Tokens1h: 900, Tokens24h: 4000},
			{Name: "gguf:latest", Requests24h: 3},
			{Name: "deleted:latest", Requests1h: 9, Requests24h: 9}, // local, deleted since
			{Name: "used-cloud:latest", Requests1h: 1, Requests24h: 4},
			{Name: "glm:cloud", Requests24h: 2}, // cloud by name, never pulled
		},
	}

	usage := collectResourceUsage(t.Context(), client)

	if usage.Memory.Models != 1050 || usage.Memory.Cache != 350 || usage.Memory.Capacity == 0 {
		t.Errorf("memory = %+v, want models 1050, cache 350, capacity set", usage.Memory)
	}
	if usage.Disk.Models != 3060 || usage.Disk.Cache != 0 {
		t.Errorf("disk = %+v, want models 3060, cache 0", usage.Disk)
	}
	// Active (loaded or recent cloud) first, then busiest, then by name.
	// Cloud models without recent requests and deleted local models are left out.
	want := []modelUsage{
		{Name: "used-cloud:latest", Cloud: true, Requests1h: 1, Requests24h: 4},
		{Name: "gguf:latest", Loaded: true, Requests24h: 3, MemoryModel: 400, DiskSize: 300},
		{Name: "glm:cloud", Cloud: true, Requests24h: 2},
		{Name: "mlx:latest", Loaded: true, MemoryModel: 650, MemoryCache: 350, DiskSize: 700},
		{Name: "idle-b:latest", Requests1h: 2, Requests24h: 7, Tokens1h: 900, Tokens24h: 4000, DiskSize: 50},
		{Name: "idle-a:latest", DiskSize: 2000},
		{Name: "idle-c:latest", DiskSize: 10},
	}
	// Colors are covered by TestAssignModelColors.
	if diff := cmp.Diff(want, usage.Models, cmpopts.IgnoreFields(modelUsage{}, "Color")); diff != "" {
		t.Errorf("models mismatch (-want +got):\n%s", diff)
	}
}

func TestCollectResourceUsageDegrades(t *testing.T) {
	usage := collectResourceUsage(t.Context(), fakeResourceUsageClient{runErr: errors.New("refused")})
	if usage.Error == "" || len(usage.Models) != 0 {
		t.Errorf("server down: got %+v, want an error and no models", usage)
	}

	// An older server without the usage endpoint still lists models.
	usage = collectResourceUsage(t.Context(), fakeResourceUsageClient{
		running:   &api.ProcessResponse{},
		installed: &api.ListResponse{Models: []api.ListModelResponse{{Name: "a:latest", Size: 1}}},
		countErr:  errors.New("404 Not Found"),
	})
	if diff := cmp.Diff([]modelUsage{{Name: "a:latest", DiskSize: 1}}, usage.Models,
		cmpopts.IgnoreFields(modelUsage{}, "Color")); diff != "" {
		t.Errorf("without counts (-want +got):\n%s", diff)
	}
}

func TestUnloadModelRequest(t *testing.T) {
	var got map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/generate" {
			t.Errorf("path = %s, want /api/generate", r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Error(err)
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		fmt.Fprintln(w, `{"model":"m","done":true,"done_reason":"unload"}`)
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)

	if err := unloadModel(t.Context(), api.NewClient(base, server.Client()), "qwen3:8b"); err != nil {
		t.Fatal(err)
	}
	// An empty prompt with keep_alive 0 is the server's unload request.
	if got["model"] != "qwen3:8b" || got["keep_alive"] != "0s" || got["prompt"] != "" {
		t.Errorf("request = %v, want model qwen3:8b, keep_alive 0s, empty prompt", got)
	}
}

func TestAssignModelColors(t *testing.T) {
	colors := func(models []modelUsage) map[string]int {
		assignModelColors(models)
		out := map[string]int{}
		for _, m := range models {
			out[m.Name] = m.Color
		}
		return out
	}

	names := []string{"a:latest", "b:latest", "c:latest", "d:latest", "e:latest"}
	var forward, reverse []modelUsage
	for i, n := range names {
		forward = append(forward, modelUsage{Name: n})
		reverse = append(reverse, modelUsage{Name: names[len(names)-1-i]})
	}
	forward = append(forward, modelUsage{Name: "x:cloud", Cloud: true})
	got := colors(forward)

	// Stable regardless of list order, distinct, and cloud models uncolored.
	if diff := cmp.Diff(got, colors(append(reverse, modelUsage{Name: "x:cloud", Cloud: true}))); diff != "" {
		t.Errorf("colors depend on order (-forward +reverse):\n%s", diff)
	}
	seen := map[int]string{}
	for _, n := range names {
		c := got[n]
		if c < 0 || c >= modelPaletteSize {
			t.Errorf("%s color = %d, want a palette slot", n, c)
		}
		if other, dup := seen[c]; dup {
			t.Errorf("%s and %s share color %d", n, other, c)
		}
		seen[c] = n
	}
	if got["x:cloud"] != -1 {
		t.Errorf("cloud color = %d, want -1", got["x:cloud"])
	}

	// With more models than slots, loaded models and the largest get colors.
	var many []modelUsage
	for i := range 12 {
		many = append(many, modelUsage{Name: fmt.Sprintf("m%02d:latest", i), DiskSize: int64(i)})
	}
	many[0].Loaded = true // smallest, but loaded
	got = colors(many)
	colored := 0
	for _, m := range many {
		if got[m.Name] >= 0 {
			colored++
		}
	}
	if colored != modelPaletteSize-1 {
		t.Errorf("colored %d models, want %d", colored, modelPaletteSize-1)
	}
	if got["m00:latest"] < 0 || got["m11:latest"] < 0 || got["m01:latest"] >= 0 {
		t.Errorf("want loaded m00 and largest m11 colored and small m01 in Other, got %v", got)
	}
}

func TestDeleteModelRequest(t *testing.T) {
	var method, path string
	var got map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		method, path = r.Method, r.URL.Path
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Error(err)
		}
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)

	if err := deleteModel(t.Context(), api.NewClient(base, server.Client()), "llama3.2:3b"); err != nil {
		t.Fatal(err)
	}
	if method != http.MethodDelete || path != "/api/delete" || got["model"] != "llama3.2:3b" {
		t.Errorf("got %s %s %v, want DELETE /api/delete with model llama3.2:3b", method, path, got)
	}
}
