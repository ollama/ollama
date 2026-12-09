package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"math"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

type batchMockRunner struct {
	mockRunner
	tokenizeCalls atomic.Int32
	singleCalls   atomic.Int32
	batchCalls    atomic.Int32
	validDims     []int
	embedBatchFn  func(ctx context.Context, inputs []string) ([][]float32, int, error)
	embedSingleFn func(ctx context.Context, input string, media [][]byte) ([]float32, int, error)
}

func (b *batchMockRunner) Tokenize(_ context.Context, s string) ([]int, error) {
	b.tokenizeCalls.Add(1)
	tokens := make([]int, len(s))
	for i := range s {
		tokens[i] = int(s[i])
	}
	return tokens, nil
}

func (b *batchMockRunner) Detokenize(_ context.Context, tokens []int) (string, error) {
	out := make([]byte, len(tokens))
	for i, tok := range tokens {
		out[i] = byte(tok)
	}
	return string(out), nil
}

func (b *batchMockRunner) EmbeddingDimensions() []int {
	return b.validDims
}

func (b *batchMockRunner) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	b.singleCalls.Add(1)
	if b.embedSingleFn != nil {
		return b.embedSingleFn(ctx, input, media)
	}
	return deterministicVec(input), len(input) + 2, nil
}

func (b *batchMockRunner) EmbeddingBatch(ctx context.Context, inputs []string) ([][]float32, int, error) {
	b.batchCalls.Add(1)
	if b.embedBatchFn != nil {
		return b.embedBatchFn(ctx, inputs)
	}
	out := make([][]float32, len(inputs))
	total := 0
	for i, s := range inputs {
		out[i] = deterministicVec(s)
		total += len(s) + 2
	}
	return out, total, nil
}

func deterministicVec(s string) []float32 {
	var h uint32 = 2166136261
	for i := range len(s) {
		h ^= uint32(s[i])
		h *= 16777619
	}
	return []float32{
		float32(h%97+1) / 10.0,
		float32((h>>8)%89+1) / 10.0,
		float32((h>>16)%83+1) / 10.0,
		float32((h>>24)%79+1) / 10.0,
	}
}

func newEmbedTestServer(t *testing.T, mock *batchMockRunner, ctxLen uint32) (*Server, string) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	writeShowManifestVariant(t, "embed-model", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat:  manifest.FormatGGUF,
		Capabilities: []string{string(model.CapabilityEmbedding)},
	}, map[string]any{
		"general.architecture": "bert",
		"bert.context_length":  ctxLen,
	})

	s := &Server{
		sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 4),
			finishedReqCh:   make(chan *LlmRequest, 4),
			expiredCh:       make(chan *runnerRef, 4),
			unloadedCh:      make(chan any, 4),
			loaded:          make(map[string]*runnerRef),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			waitForRecovery: 10 * time.Millisecond,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: mock}
				return false
			},
		},
	}
	go s.sched.Run(t.Context())
	return s, "embed-model"
}

func TestEmbedHandlerBatchingEquivalenceAndSemantics(t *testing.T) {
	t.Run("batches plain text array and matches single-item output order, values, and token count", func(t *testing.T) {
		inputs := []string{"alpha", "beta", "gamma", "delta", "", "epsilon", "zeta", "eta"}

		// Compute baseline expectations using a non-batch runner (plain mockRunner behavior).
		singleMock := &batchMockRunner{}
		singleSrv, modelName := newEmbedTestServer(t, singleMock, 64)
		var wantEmbeds [][]float32
		wantTokens := 0
		for _, text := range inputs {
			w := createRequest(t, singleSrv.EmbedHandler, api.EmbedRequest{Model: modelName, Input: []any{text}})
			if w.Code != http.StatusOK {
				t.Fatalf("single status=%d body=%s", w.Code, w.Body.String())
			}
			var r api.EmbedResponse
			if err := json.Unmarshal(w.Body.Bytes(), &r); err != nil {
				t.Fatal(err)
			}
			wantEmbeds = append(wantEmbeds, r.Embeddings[0])
			wantTokens += r.PromptEvalCount
		}

		batchMock := &batchMockRunner{}
		batchSrv, modelName := newEmbedTestServer(t, batchMock, 64)
		rawInputs := make([]any, len(inputs))
		for i, s := range inputs {
			rawInputs[i] = s
		}
		w := createRequest(t, batchSrv.EmbedHandler, api.EmbedRequest{Model: modelName, Input: rawInputs})
		if w.Code != http.StatusOK {
			t.Fatalf("batch status=%d body=%s", w.Code, w.Body.String())
		}
		var got api.EmbedResponse
		if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}

		if batchMock.batchCalls.Load() == 0 {
			t.Fatalf("expected EmbeddingBatch to be used for multi-item plain text request, got batchCalls=0 singleCalls=%d", batchMock.singleCalls.Load())
		}
		if batchMock.singleCalls.Load() != 0 {
			t.Fatalf("expected 0 single Embedding calls on batch fast-path, got %d", batchMock.singleCalls.Load())
		}
		if batchMock.tokenizeCalls.Load() != int32(len(inputs)) {
			t.Fatalf("expected every input to be tokenized without heuristic skipping, got %d want %d", batchMock.tokenizeCalls.Load(), len(inputs))
		}
		if got.PromptEvalCount != wantTokens {
			t.Fatalf("PromptEvalCount = %d, want %d", got.PromptEvalCount, wantTokens)
		}
		if len(got.Embeddings) != len(wantEmbeds) {
			t.Fatalf("len(Embeddings) = %d, want %d", len(got.Embeddings), len(wantEmbeds))
		}
		for i := range wantEmbeds {
			for j := range wantEmbeds[i] {
				if math.Abs(float64(got.Embeddings[i][j]-wantEmbeds[i][j])) > 1e-6 {
					t.Fatalf("embedding[%d][%d] = %v, want %v", i, j, got.Embeddings[i][j], wantEmbeds[i][j])
				}
			}
		}
	})

	t.Run("preserves dimensions truncation and matryoshka validation", func(t *testing.T) {
		mock := &batchMockRunner{validDims: []int{2, 4}}
		srv, modelName := newEmbedTestServer(t, mock, 64)

		w := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model:      modelName,
			Input:      []any{"one", "two"},
			Dimensions: 2,
		})
		if w.Code != http.StatusOK {
			t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
		}
		var got api.EmbedResponse
		if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		if len(got.Embeddings) != 2 || len(got.Embeddings[0]) != 2 || len(got.Embeddings[1]) != 2 {
			t.Fatalf("unexpected dimensions: %#v", got.Embeddings)
		}

		// Invalid matryoshka dimension must still fail with 400.
		wBad := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model:      modelName,
			Input:      []any{"one", "two"},
			Dimensions: 3,
		})
		if wBad.Code != http.StatusBadRequest {
			t.Fatalf("invalid matryoshka status = %d, want 400 (body=%s)", wBad.Code, wBad.Body.String())
		}
	})

	t.Run("preserves truncate=true and truncate=false semantics including non-ASCII", func(t *testing.T) {
		mock := &batchMockRunner{}
		srv, modelName := newEmbedTestServer(t, mock, 16)

		// Long ASCII item exceeds ctxLen(16): truncate=false must return 400.
		f := false
		wErr := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model:    modelName,
			Input:    []any{"short", "01234567890123456789"},
			Truncate: &f,
		})
		if wErr.Code != http.StatusBadRequest {
			t.Fatalf("truncate=false oversize status = %d, want 400 (body=%s)", wErr.Code, wErr.Body.String())
		}

		// Default truncate=true truncates long item before batching.
		var seenInputs []string
		mock.embedBatchFn = func(_ context.Context, inputs []string) ([][]float32, int, error) {
			seenInputs = append([]string(nil), inputs...)
			out := make([][]float32, len(inputs))
			for i, s := range inputs {
				out[i] = deterministicVec(s)
			}
			return out, 10, nil
		}
		wOK := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model: modelName,
			Input: []any{"short", "01234567890123456789", "üğişçö"},
		})
		if wOK.Code != http.StatusOK {
			t.Fatalf("truncate=true status = %d, want 200 (body=%s)", wOK.Code, wOK.Body.String())
		}
		if len(seenInputs) != 3 || len(seenInputs[1]) > 16 {
			t.Fatalf("expected truncated input in batch, got %#v", seenInputs)
		}
	})

	t.Run("falls back to per-item retry on batch 413 without losing error semantics", func(t *testing.T) {
		mock := &batchMockRunner{
			embedBatchFn: func(_ context.Context, _ []string) ([][]float32, int, error) {
				return nil, 0, api.StatusError{StatusCode: http.StatusRequestEntityTooLarge, ErrorMessage: "the input length exceeds the context length"}
			},
		}
		srv, modelName := newEmbedTestServer(t, mock, 64)
		w := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model: modelName,
			Input: []any{"alpha", "beta"},
		})
		if w.Code != http.StatusOK {
			t.Fatalf("413 fallback status = %d, want 200 (body=%s)", w.Code, w.Body.String())
		}
		if mock.singleCalls.Load() != 2 {
			t.Fatalf("expected 2 per-item fallback calls after 413, got %d", mock.singleCalls.Load())
		}
	})

	t.Run("propagates cancellation and non-413 errors immediately", func(t *testing.T) {
		mock := &batchMockRunner{
			embedBatchFn: func(_ context.Context, _ []string) ([][]float32, int, error) {
				return nil, 0, context.Canceled
			},
		}
		srv, modelName := newEmbedTestServer(t, mock, 64)
		w := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model: modelName,
			Input: []any{"alpha", "beta"},
		})
		if w.Code == http.StatusOK {
			t.Fatalf("expected error status on canceled batch, got 200")
		}
		if mock.singleCalls.Load() != 0 {
			t.Fatalf("canceled batch must not retry per-item, got %d single calls", mock.singleCalls.Load())
		}

		mock.embedBatchFn = func(_ context.Context, _ []string) ([][]float32, int, error) {
			return nil, 0, api.StatusError{StatusCode: http.StatusInternalServerError, ErrorMessage: "backend exploded"}
		}
		w500 := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model: modelName,
			Input: []any{"alpha", "beta"},
		})
		if w500.Code != http.StatusInternalServerError {
			t.Fatalf("non-413 status = %d, want 500", w500.Code)
		}
		if mock.singleCalls.Load() != 0 {
			t.Fatalf("non-413 error must not retry per-item, got %d single calls", mock.singleCalls.Load())
		}
	})

	t.Run("multimodal items stay on single-item path", func(t *testing.T) {
		mock := &batchMockRunner{}
		srv, modelName := newEmbedTestServer(t, mock, 64)
		img := base64.StdEncoding.EncodeToString([]byte("fake-image"))
		w := createRequest(t, srv.EmbedHandler, api.EmbedRequest{
			Model: modelName,
			Input: []any{"plain", map[string]any{"text": "with image", "image": img}},
		})
		if w.Code != http.StatusOK {
			t.Fatalf("multimodal status = %d, want 200 (body=%s)", w.Code, w.Body.String())
		}
		if mock.batchCalls.Load() != 0 || mock.singleCalls.Load() != 2 {
			t.Fatalf("multimodal batchCalls=%d singleCalls=%d, want 0 and 2", mock.batchCalls.Load(), mock.singleCalls.Load())
		}
	})
}
