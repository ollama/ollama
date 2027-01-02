package server

import (
	"cmp"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

func TestEmbedSpecialTokens(t *testing.T) {
	for _, tt := range []struct {
		bos, eos bool
		want     int
	}{
		{false, false, 0},
		{true, false, 1},
		{false, true, 1},
		{true, true, 2},
	} {
		e := embedder{model: &Model{}}
		e.model.metadata.KV = map[string]any{
			"tokenizer.ggml.add_bos_token": tt.bos,
			"tokenizer.ggml.add_eos_token": tt.eos,
		}
		if got := e.specialTokens([]int{1, 2}); got != tt.want {
			t.Errorf("bos=%t eos=%t: counted %d extra tokens, want %d", tt.bos, tt.eos, got, tt.want)
		}
	}
}

// An embedding model is loaded once per request, and reads as much as it was loaded with.
func TestEmbedCutsAtLoadedContext(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "")
	writeShowManifestVariant(t, "embed", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{
		"general.architecture": "bert", "bert.pooling_type": uint32(2), "bert.context_length": uint32(8192),
	})
	text := func(words int) string { return strings.Repeat("word ", words) }
	picture := func(words int) any { return map[string]any{"text": text(words), "image": "aGk="} }
	with := func(option string, n int) map[string]any { return map[string]any{option: n} }

	for _, tt := range []struct {
		name    string
		input   any
		options map[string]any
		fits    int // context it gets if num_ctx isn't set
		most    int // tokens that the runner takes, if that's less
		want    int // tokens
		uncut   int // status with truncate=false
	}{
		{"short", text(100), nil, 8192, 0, 102, 200},
		{"long", text(5000), nil, 8192, 0, 5002, 200},
		{"too long", text(10000), nil, 8192, 0, 8192, 400},
		{"too long for what fits", text(6000), nil, 4608, 0, 4608, 400},
		{"too long for num_ctx", text(5000), with("num_ctx", 512), 8192, 0, 512, 400},
		{"too long for num_batch", text(5000), with("num_batch", 1024), 8192, 1024, 1024, 400},
		{"runner keeps one token free", text(5000), nil, 4096, 4095, 4095, 400},
		{"several", []any{text(10), text(5000), text(20), text(6000)}, nil, 8192, 0, 11038, 200},
		{"picture", picture(4000), nil, 8192, 0, 4282, 200},
		{"too long with a picture", picture(8100), nil, 8192, 0, 8192, 400},
	} {
		t.Run(tt.name, func(t *testing.T) {
			loads := 0
			s := newServerWithMockRunner(t, &mockRunner{})
			s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				loads++
				numCtx := req.opts.NumCtx
				if req.numCtxAuto {
					numCtx = tt.fits
				}
				req.successCh <- &runnerRef{llama: &wordEmbedder{mockRunner: mockRunner{contextLength: numCtx}, limit: cmp.Or(tt.most, numCtx), picture: 280}}
				return false
			}
			w := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embed", Input: tt.input, Options: tt.options})
			var resp api.EmbedResponse
			if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil || w.Code != http.StatusOK {
				t.Fatalf("%d %s", w.Code, w.Body)
			}
			if resp.PromptEvalCount != tt.want {
				t.Errorf("read %d tokens, want %d", resp.PromptEvalCount, tt.want)
			}
			if loads != 1 {
				t.Errorf("loaded %d times, want 1", loads)
			}

			truncate := false
			w = createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embed", Input: tt.input, Options: tt.options, Truncate: &truncate})
			if w.Code != tt.uncut {
				t.Errorf("with truncate=false: %d %s, want %d", w.Code, w.Body, tt.uncut)
			}

			prompt, ok := tt.input.(string)
			if !ok {
				return
			}
			// The older endpoint never cuts.
			want := http.StatusOK
			if tt.uncut != http.StatusOK {
				want = http.StatusInternalServerError
			}
			w = createRequest(t, s.EmbeddingsHandler, api.EmbeddingRequest{Model: "embed", Prompt: prompt, Options: tt.options})
			if w.Code != want {
				t.Errorf("/api/embeddings: %d %s, want %d", w.Code, w.Body, want)
			}
		})
	}
}
