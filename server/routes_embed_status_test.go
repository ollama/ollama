package server

import (
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

// Failures caused by the request must be 4xx and failures on the server side
// must be 5xx, so clients know whether retrying can help.
func TestEmbedHandlerErrorStatus(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	writeShowManifestVariant(t, "embed-status", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat:  manifest.FormatGGUF,
		Capabilities: []string{string(model.CapabilityEmbedding)},
	}, map[string]any{
		"general.architecture": "llama",
		"llama.context_length": uint32(64),
	})

	noTruncate := false

	type embedFn = func(context.Context, string, [][]byte) ([]float32, int, error)
	returns := func(vec []float32, err error) embedFn {
		return func(context.Context, string, [][]byte) ([]float32, int, error) { return vec, len(vec), err }
	}

	tests := []struct {
		name  string
		embed embedFn
		req   api.EmbedRequest
		want  int
	}{
		{
			name:  "ok",
			embed: returns([]float32{3, 4}, nil),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world"},
			want:  http.StatusOK,
		},
		{
			name:  "runner connection lost",
			embed: returns(nil, fmt.Errorf("do embedding request: %w", io.ErrUnexpectedEOF)),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world"},
			want:  http.StatusInternalServerError,
		},
		{
			name:  "model returned NaN",
			embed: returns([]float32{float32(math.NaN()), 1}, nil),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world"},
			want:  http.StatusInternalServerError,
		},
		{
			name:  "runner status passed through",
			embed: returns(nil, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "bad media"}),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world"},
			want:  http.StatusBadRequest,
		},
		{
			name:  "dimensions larger than the embedding",
			embed: returns([]float32{3, 4}, nil),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world", Dimensions: 3},
			want:  http.StatusBadRequest,
		},
		{
			name:  "runner over context and nothing left to truncate",
			embed: returns(nil, api.StatusError{StatusCode: http.StatusRequestEntityTooLarge, ErrorMessage: "too large"}),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world"},
			want:  http.StatusBadRequest,
		},
		{
			name:  "no context left after BOS/EOS",
			embed: returns([]float32{3, 4}, nil),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world", Options: map[string]any{"num_ctx": 1}},
			want:  http.StatusBadRequest,
		},
		{
			name:  "no context left after BOS/EOS, truncation off",
			embed: returns([]float32{3, 4}, nil),
			req:   api.EmbedRequest{Model: "embed-status", Input: "hello world", Truncate: &noTruncate, Options: map[string]any{"num_ctx": 1}},
			want:  http.StatusBadRequest,
		},
		{
			name: "client canceled",
			embed: returns(nil, fmt.Errorf("do embedding request: %w",
				&url.Error{Op: "Post", URL: "http://127.0.0.1/embedding", Err: context.Canceled})),
			req:  api.EmbedRequest{Model: "embed-status", Input: "hello world"},
			want: 499,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := &mockRunner{EmbeddingFn: tt.embed}
			s := &Server{
				sched: &Scheduler{
					pendingReqCh:    make(chan *LlmRequest, 1),
					finishedReqCh:   make(chan *LlmRequest, 1),
					expiredCh:       make(chan *runnerRef, 1),
					unloadedCh:      make(chan any, 1),
					loaded:          make(map[string]*runnerRef),
					newServerFn:     newMockServer(mock),
					getGpuFn:        getGpuFn,
					getSystemInfoFn: getSystemInfoFn,
					waitForRecovery: 250 * time.Millisecond,
					loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
						req.successCh <- &runnerRef{llama: mock}
						return false
					},
				},
			}
			go s.sched.Run(t.Context())

			w := createRequest(t, s.EmbedHandler, tt.req)
			if w.Code != tt.want {
				t.Fatalf("status = %d, want %d: %s", w.Code, tt.want, w.Body.String())
			}
		})
	}
}
