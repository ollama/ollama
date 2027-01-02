//go:build integration

package integration

import (
	"context"
	"errors"
	"log/slog"
	"maps"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

// These tests don't set num_ctx, so Ollama picks the context: the most that
// fits in memory, up to the model's maximum.

const (
	minAutoContext      = 4096
	minAutoContextTools = 16384
)

func autoContextClient(t *testing.T, models ...string) (context.Context, *api.Client) {
	t.Helper()
	_, hardTimeout := getTimeouts(t)
	ctx, cancel := context.WithTimeout(context.Background(), min(hardTimeout, 20*time.Minute))
	t.Cleanup(cancel)
	client, _, cleanup := InitServerConnection(ctx, t)
	t.Cleanup(cleanup)
	for _, model := range models {
		skipRegisteredMinVRAM(t, model)
		pullOrSkip(ctx, t, client, model)
	}
	unloadModels(ctx, t, client)
	t.Cleanup(func() { unloadModels(ctx, t, client) })
	return ctx, client
}

func unloadModels(ctx context.Context, t *testing.T, client *api.Client) {
	t.Helper()
	for range 120 {
		running, err := client.ListRunning(ctx)
		if err != nil {
			t.Fatalf("failed to list running models: %s", err)
		}
		if len(running.Models) == 0 {
			return
		}
		for _, m := range running.Models {
			_ = client.Generate(ctx, &api.GenerateRequest{Model: m.Name, KeepAlive: &api.Duration{}}, func(api.GenerateResponse) error { return nil })
		}
		time.Sleep(500 * time.Millisecond)
	}
	t.Fatal("models did not unload")
}

func autoContextRequest(model string) api.ChatRequest {
	return api.ChatRequest{
		Model:    model,
		Messages: []api.Message{{Role: "user", Content: "What is the capital of France? Answer in one word."}},
	}
}

func autoContextReply(ctx context.Context, client *api.Client, req api.ChatRequest, onChunk func()) (api.ChatResponse, error) {
	options := map[string]any{"temperature": 0, "seed": 1, "num_predict": 48}
	maps.Copy(options, req.Options)
	req.Options = options

	var last api.ChatResponse
	err := client.Chat(ctx, &req, func(resp api.ChatResponse) error {
		onChunk()
		last = resp
		return nil
	})
	if err == nil && !last.Done {
		err = errors.New("the reply stopped early")
	}
	return last, err
}

func findRunning(ctx context.Context, t *testing.T, client *api.Client, model string) (found *api.ProcessModelResponse, others []string) {
	t.Helper()
	running, err := client.ListRunning(ctx)
	if err != nil {
		t.Fatalf("failed to list running models: %s", err)
	}
	for _, m := range running.Models {
		if sameModelName(m.Name, model) {
			found = &m
		} else {
			others = append(others, m.Name)
		}
	}
	return found, others
}

func maxContextLength(ctx context.Context, t *testing.T, client *api.Client, model string) int {
	t.Helper()
	resp, err := client.Show(ctx, &api.ShowRequest{Model: model})
	if err != nil {
		t.Fatalf("failed to show %s: %s", model, err)
	}
	arch, _ := resp.ModelInfo["general.architecture"].(string)
	length, _ := resp.ModelInfo[arch+".context_length"].(float64)
	if length == 0 {
		t.Fatalf("%s has no context length", model)
	}
	return int(length)
}

func partlyOnCPU(m *api.ProcessModelResponse) bool {
	return m.SizeVRAM > 0 && m.SizeVRAM < m.Size*9/10
}

// checkAutoContext sends a request, checks the context it was loaded with, and
// returns that context.
func checkAutoContext(ctx context.Context, t *testing.T, client *api.Client, req api.ChatRequest) int {
	t.Helper()
	before, _ := findRunning(ctx, t, client, req.Model)
	resp, err := autoContextReply(ctx, client, req, func() {})
	if err != nil {
		skipIfMLXUnsupported(t, err)
		t.Fatalf("%s: %s", req.Model, err)
	}
	m, others := findRunning(ctx, t, client, req.Model)
	if m == nil {
		t.Fatalf("%s isn't loaded after a reply, running: %v", req.Model, others)
	}

	limit := maxContextLength(ctx, t, client, req.Model)
	minimum := min(minAutoContext, limit)
	if len(req.Tools) > 0 || m.Runner == "mlx" {
		minimum = min(minAutoContextTools, limit)
	}
	slog.Info("loaded", "model", m.Name, "context", m.ContextLength, "max", limit, "minimum", minimum, "vram", m.SizeVRAM, "size", m.Size, "others", others, "load", resp.LoadDuration)

	if m.ContextLength < minimum || m.ContextLength > limit {
		t.Errorf("%s: context is %d, want %d to %d", req.Model, m.ContextLength, minimum, limit)
	}
	if before != nil && before.ContextLength == m.ContextLength {
		return m.ContextLength // already loaded
	}
	if partlyOnCPU(m) && m.ContextLength > minimum {
		t.Errorf("%s: a context of %d moved layers to the CPU, %d of %d bytes are on the GPU", req.Model, m.ContextLength, m.SizeVRAM, m.Size)
	}
	return m.ContextLength
}

func runAutoContext(t *testing.T, model string) {
	ctx, client := autoContextClient(t, model)
	req := autoContextRequest(model)
	numCtx := checkAutoContext(ctx, t, client, req)
	if again := checkAutoContext(ctx, t, client, req); again != numCtx {
		t.Errorf("context changed from %d to %d between two requests", numCtx, again)
	}

	// Capped so that slow machines can read it in time
	words := min(numCtx*6/10, 6000)
	req.Messages[0].Content = strings.Repeat("The quick brown fox jumps over the lazy dog near the old stone bridge. ", words/14) + req.Messages[0].Content
	resp, err := autoContextReply(ctx, client, req, func() {})
	if err != nil {
		t.Fatalf("long prompt with a context of %d: %s", numCtx, err)
	}
	if resp.PromptEvalCount < words {
		t.Errorf("read %d tokens of a prompt with %d words", resp.PromptEvalCount, words)
	}
}

func runAutoContextTools(t *testing.T, model string) {
	ctx, client := autoContextClient(t, model)
	req := autoContextRequest(model)
	checkAutoContext(ctx, t, client, req)

	req.Tools = api.Tools{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "get_weather",
			Description: "Get the current weather in a city",
			Parameters: api.ToolFunctionParameters{
				Type:       "object",
				Required:   []string{"city"},
				Properties: testPropsMap(map[string]api.ToolProperty{"city": {Type: api.PropertyType{"string"}, Description: "The city"}}),
			},
		},
	}}
	numCtx := checkAutoContext(ctx, t, client, req)

	req.Tools = nil
	if after := checkAutoContext(ctx, t, client, req); after != numCtx {
		t.Errorf("context changed from %d to %d after a request with tools", numCtx, after)
	}
}

func runExplicitContext(t *testing.T, model string) {
	ctx, client := autoContextClient(t, model)
	req := autoContextRequest(model)
	auto := checkAutoContext(ctx, t, client, req)

	const want = 4096
	req.Options = map[string]any{"num_ctx": want}
	if _, err := autoContextReply(ctx, client, req, func() {}); err != nil {
		t.Fatal(err)
	}
	m, _ := findRunning(ctx, t, client, model)
	expected := want
	if m != nil && m.Runner == "mlx" {
		expected = auto // per-request num_ctx doesn't reload or change reported context on MLX
	}
	if m == nil || m.ContextLength != expected {
		t.Fatalf("got %+v, want a context of %d", m, expected)
	}

	// The next request that doesn't set one gets the most that fits again.
	req.Options = nil
	if got := checkAutoContext(ctx, t, client, req); got < auto*9/10 {
		t.Errorf("context is %d after one of %d was set, and was %d before", got, want, auto)
	}
}

// With the first model already loaded, check whether the second fits beside it
// at 4k. If it does, Auto should keep both on the GPU too.
func runAutoContextSharing(t *testing.T, model string) {
	const second = "llama3.2"
	if sameModelName(model, second) {
		t.Skip("sharing needs two different models")
	}
	ctx, client := autoContextClient(t, model, second)
	alone := make(map[string]int)
	req := autoContextRequest(second)
	alone[second] = checkAutoContext(ctx, t, client, req)
	unloadModels(ctx, t, client)
	alone[model] = checkAutoContext(ctx, t, client, autoContextRequest(model))

	req.Options = map[string]any{"num_ctx": minAutoContext}
	if _, err := autoContextReply(ctx, client, req, func() {}); err != nil {
		t.Fatal(err)
	}
	m, others := findRunning(ctx, t, client, second)
	canShare := m != nil && m.Runner != "mlx" && m.SizeVRAM > 0 && !partlyOnCPU(m) && len(others) == 1

	for _, name := range []string{second, model} {
		got := checkAutoContext(ctx, t, client, autoContextRequest(name))
		m, others := findRunning(ctx, t, client, name)
		if canShare && len(others) == 0 {
			t.Fatalf("%s and %s fit together at 4k but did not stay loaded with automatic context", model, second)
		}
		if m != nil && m.Runner != "mlx" && m.SizeVRAM > 0 && len(others) > 0 {
			if partlyOnCPU(m) {
				t.Errorf("%s moved layers to the CPU while sharing with %v", name, others)
			}
		} else if got < alone[name]*9/10 {
			t.Errorf("%s: context is %d after other models were loaded, and %d alone", name, got, alone[name])
		}
	}
}

// An embedding model gets the most that fits too, and reads that much of an input. With
// a shorter context it leaves room for a chat model.
func runAutoContextEmbed(t *testing.T) {
	chatModel, embedModel := "llama3.2", "qwen3-embedding:0.6b" // it takes 4.6 GB with its full context
	ctx, client := autoContextClient(t, chatModel, embedModel)
	embed := func(words int, options map[string]any) int {
		t.Helper()
		resp, err := client.Embed(ctx, &api.EmbedRequest{Model: embedModel, Input: strings.Repeat("word ", words), Options: options})
		if err != nil {
			t.Fatalf("%s: %s", embedModel, err)
		}
		return resp.PromptEvalCount
	}
	for range 2 {
		n := embed(10000, nil)
		m, others := findRunning(ctx, t, client, embedModel)
		if m == nil {
			t.Fatalf("%s isn't loaded after a request, running: %v", embedModel, others)
		}
		if n < min(10000, m.ContextLength-1) { // llama-server keeps one token free
			t.Errorf("%s read %d of 10000 tokens with a context of %d", embedModel, n, m.ContextLength)
		}
		checkAutoContext(ctx, t, client, autoContextRequest(chatModel))
	}

	short := map[string]any{"num_ctx": minAutoContext}
	stayLoaded := func(chatOptions map[string]any) bool {
		t.Helper()
		unloadModels(ctx, t, client)
		req := autoContextRequest(chatModel)
		req.Options = chatOptions
		for range 2 {
			embed(5, short)
			if _, err := autoContextReply(ctx, client, req, func() {}); err != nil {
				t.Fatalf("%s: %s", chatModel, err)
			}
		}
		m, others := findRunning(ctx, t, client, chatModel)
		return m != nil && !partlyOnCPU(m) && len(others) == 1
	}
	if stayLoaded(short) && !stayLoaded(nil) {
		t.Errorf("%s and %s fit together at %d tokens, but not when %s has an automatic context", embedModel, chatModel, minAutoContext, chatModel)
	}
}

// Loading a second model must not cut off a reply that's already running.
func runAutoContextBusy(t *testing.T) {
	models := []string{"llama3.2", "llama3.2:1b"}
	ctx, client := autoContextClient(t, models...)
	checkAutoContext(ctx, t, client, autoContextRequest(models[0]))

	started := make(chan struct{})
	start := sync.OnceFunc(func() { close(started) })
	var wg sync.WaitGroup
	wg.Go(func() {
		defer start()
		req := autoContextRequest(models[0])
		req.Messages[0].Content = "Write a long story about a lighthouse."
		req.Options = map[string]any{"num_predict": 400}
		if _, err := autoContextReply(ctx, client, req, start); err != nil {
			t.Errorf("%s: %s", models[0], err)
		}
	})
	<-started
	if _, err := autoContextReply(ctx, client, autoContextRequest(models[1]), func() {}); err != nil {
		t.Errorf("%s: %s", models[1], err)
	}
	wg.Wait()
}

func runAutoContextCancel(t *testing.T, model string) {
	ctx, client := autoContextClient(t, model)
	stream, cancel := context.WithCancel(ctx)
	defer cancel()
	req := autoContextRequest(model)
	req.Messages[0].Content = "Write a long story about a lighthouse."
	if _, err := autoContextReply(stream, client, req, cancel); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel after the first chunk: got %v, want context.Canceled", err)
	}
	checkAutoContext(ctx, t, client, autoContextRequest(model))
}
