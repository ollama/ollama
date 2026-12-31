//go:build cgo && (darwin || ((linux || windows) && cuda))

package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/safetensors"
)

// Set INKLING_TEST_MODEL to exercise the real device with local weights.
func TestInkling(t *testing.T) {
	name := os.Getenv("INKLING_TEST_MODEL")
	if name == "" {
		t.Skip("set INKLING_TEST_MODEL to a local Inkling 2 Mini model")
	}
	r := newRunner(name)
	defer r.close()
	r.draft = os.Getenv("INKLING_TEST_DRAFT")
	ctx := 512
	if os.Getenv("INKLING_TEST_LONG") != "" {
		ctx = 8192
	}
	if err := r.load(name, ctx, 1); err != nil {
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
	if ctx == 8192 {
		// The first lookup catches clipping the query before applying
		// its learned scale. The second rewinds across a draft suffix.
		hash := func(i int) [32]byte { return sha256.Sum256(fmt.Appendf(nil, "parallel-1-%d", i)) }
		var dir strings.Builder
		fmt.Fprintf(&dir, "%.4x Service directory. Respond with only the five digit port for the named service.\n", hash(1))
		for i := range 460 {
			key := hash(i)
			port := 10000 + (binary.BigEndian.Uint32(key[4:])>>12)%40000
			fmt.Fprintf(&dir, "svc-%07x.internal.example.com = %d\n", binary.BigEndian.Uint32(key[:])>>4, port)
		}
		prompt := dir.String() + "Port for svc-"
		check(prompt+"7fa4203.internal.example.com?", "41308", 8192)
		if reused := check(prompt+"f1f981c.internal.example.com?", "37612", 8192); reused < 7500 {
			t.Fatalf("reused only %d tokens of the directory", reused)
		}
	}
}

func TestDSparkDirectory(t *testing.T) {
	dir := t.TempDir()
	cfg := `{"architectures":["Inkling2ForConditionalGenerationMTP"],"block_size":8,
		"target_layer_ids":[5,23,41,48],"local_layer_ids":[0,2],"sliding_window_size":1024,
		"markov_rank":256,"markov_head_type":"rnn_hidden","rope_theta":1000000}`
	w := safetensors.NewTensorDataFromBytes("fuse_weight", "BF16", []int32{4, 4}, make([]byte, 32))
	b, err := io.ReadAll(safetensors.BuildPackedSafetensorsReader([]*safetensors.TensorData{w}))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "mtp.safetensors"), b, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, config := range []string{cfg, strings.Replace(cfg, "256", "128", 1), strings.Replace(cfg, "41", "42", 1)} {
		if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o600); err != nil {
			t.Fatal(err)
		}
		r := newRunner("test")
		r.draft = dir
		err := r.loadDraft(nil)
		r.close()
		if (err == nil) != (config == cfg) {
			t.Fatalf("unexpected result for %s with error %v", config, err)
		}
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
