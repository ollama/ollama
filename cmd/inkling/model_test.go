//go:build cgo && (darwin || (linux && cuda))

package main

import (
	"context"
	"os"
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
		schedule(r.queue, 1, r.step, r.tok.IsEOS)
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
