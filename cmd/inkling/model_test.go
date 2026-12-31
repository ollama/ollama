//go:build cgo && (darwin || ((linux || windows) && cuda))

package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// Set INKLING_TEST_MODEL to exercise the real device with local weights.
func TestInkling(t *testing.T) {
	name := os.Getenv("INKLING_TEST_MODEL")
	if name == "" {
		t.Skip("set INKLING_TEST_MODEL to a local Inkling 2 Mini model")
	}
	r := newRunner(name)
	defer r.close()
	if err := r.load(name, 512, 1); err != nil {
		t.Fatal(err)
	}
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		r.run(1)
	}()
	defer func() { close(r.queue); <-stopped }()

	stream := false
	check := func(prompt, want string, limit int64) int {
		t.Helper()
		q := api.ChatRequest{
			Model: name, Stream: &stream, Think: &api.ThinkValue{Value: false},
			Options:  map[string]any{"num_ctx": limit, "num_predict": int64(32)},
			Messages: []api.Message{{Role: "user", Content: prompt}},
		}
		var got api.ChatResponse
		err := r.chat(context.Background(), q, func(v api.ChatResponse) error { got = v; return nil })
		if err != nil {
			t.Fatal(err)
		}
		if got.DoneReason != "stop" || !strings.Contains(got.Message.Content, want) {
			t.Fatalf("got %q (%s), wanted %q", got.Message.Content, got.DoneReason, want)
		}
		return *got.PromptEvalCachedCount
	}
	check("What is 17 times 23? Answer in one sentence.", "391", 128)
	prefix := strings.Repeat(" red green white", 70)
	check(prefix+"\nReply only with a lowercase \"yes\".", "yes", 512)
	if reused := check(prefix+"\nReply only with a lowercase \"no\".", "no", 512); reused <= 128 {
		t.Fatalf("only reused %d tokens after a smaller request", reused)
	}
}

func TestModelFiles(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "[snapshot]")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	add := func(name string) string {
		t.Helper()
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	add("config.json")
	add("mmproj-F16.gguf")
	if _, _, err := modelFiles(dir); err == nil {
		t.Fatal("accepted projector as decoder")
	}
	model := add("model.gguf")
	if path, _, err := modelFiles(dir); err != nil || path != model {
		t.Fatalf("GGUF path = %q, %v", path, err)
	}
	shard := add("model-00001.safetensors")
	if _, _, err := modelFiles(dir); err == nil {
		t.Fatal("accepted ambiguous directory")
	}
	if err := os.Remove(model); err != nil {
		t.Fatal(err)
	}
	if _, shards, err := modelFiles(dir); err != nil || len(shards) != 1 || shards[0] != shard {
		t.Fatalf("shards = %v, %v", shards, err)
	}
}
