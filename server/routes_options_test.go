package server

import (
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/types/model"
)

func TestModelOptionsNumCtxPriority(t *testing.T) {
	tests := []struct {
		name           string
		envContextLen  string // empty means not set (uses 0 sentinel)
		modelNumCtx    int    // 0 means not set in model
		requestNumCtx  int    // 0 means not set in request
		expectedNumCtx int
	}{
		{
			name:           "left to the scheduler when nothing is set",
			envContextLen:  "",
			modelNumCtx:    0,
			requestNumCtx:  0,
			expectedNumCtx: 0,
		},
		{
			name:           "env var overrides the automatic context",
			envContextLen:  "8192",
			modelNumCtx:    0,
			requestNumCtx:  0,
			expectedNumCtx: 8192,
		},
		{
			name:           "model overrides the automatic context",
			envContextLen:  "",
			modelNumCtx:    16384,
			requestNumCtx:  0,
			expectedNumCtx: 16384,
		},
		{
			name:           "model overrides env var",
			envContextLen:  "8192",
			modelNumCtx:    16384,
			requestNumCtx:  0,
			expectedNumCtx: 16384,
		},
		{
			name:           "request overrides everything",
			envContextLen:  "8192",
			modelNumCtx:    16384,
			requestNumCtx:  4096,
			expectedNumCtx: 4096,
		},
		{
			name:           "request overrides the automatic context",
			envContextLen:  "",
			modelNumCtx:    0,
			requestNumCtx:  4096,
			expectedNumCtx: 4096,
		},
		{
			name:           "request overrides model",
			envContextLen:  "",
			modelNumCtx:    16384,
			requestNumCtx:  4096,
			expectedNumCtx: 4096,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Set or clear environment variable
			if tt.envContextLen != "" {
				t.Setenv("OLLAMA_CONTEXT_LENGTH", tt.envContextLen)
			}

			s := &Server{}

			// Create model options (use float64 as FromMap expects JSON-style numbers)
			var modelOpts map[string]any
			if tt.modelNumCtx != 0 {
				modelOpts = map[string]any{"num_ctx": float64(tt.modelNumCtx)}
			}
			model := &Model{
				Options: modelOpts,
			}

			// Create request options (use float64 as FromMap expects JSON-style numbers)
			var requestOpts map[string]any
			if tt.requestNumCtx != 0 {
				requestOpts = map[string]any{"num_ctx": float64(tt.requestNumCtx)}
			}

			opts, err := s.modelOptions(model, requestOpts)
			if err != nil {
				t.Fatalf("modelOptions failed: %v", err)
			}

			if opts.NumCtx != tt.expectedNumCtx {
				t.Errorf("NumCtx = %d, want %d", opts.NumCtx, tt.expectedNumCtx)
			}
		})
	}
}

func TestNumCtxIsAutomaticUnlessSet(t *testing.T) {
	set := map[string]any{"num_ctx": float64(8192)}
	null := map[string]any{"num_ctx": nil} // some clients send this for options that aren't set
	zero := map[string]any{"num_ctx": float64(0)}
	for _, tt := range []struct {
		name           string
		model, request map[string]any
		wantAuto       bool
		want           int
	}{
		{"not set", nil, nil, true, minAutoContext},
		{"null", nil, null, true, minAutoContext},
		{"zero", nil, zero, true, minAutoContext},
		{"null in the model", null, nil, true, minAutoContext},
		{"set", nil, set, false, 8192},
		{"set in the model", set, null, false, 8192},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := &Server{sched: InitScheduler(t.Context())}
			go s.scheduleRunnerForModel(t.Context(), &Model{ModelPath: "model.gguf", Options: tt.model}, nil, tt.request, nil, nil)
			req := <-s.sched.pendingReqCh
			if req.numCtxAuto != tt.wantAuto || req.opts.NumCtx != tt.want {
				t.Fatalf("automatic = %v with %d tokens, want %v with %d", req.numCtxAuto, req.opts.NumCtx, tt.wantAuto, tt.want)
			}
		})
	}
}

func TestMLXLoadsWithDefaultContext(t *testing.T) {
	request := map[string]any{"num_ctx": float64(512)}
	for _, tt := range []struct {
		name     string
		env      string
		model    map[string]any
		caps     []model.Capability
		wantAuto bool
		want     int
	}{
		{"most that fits", "", nil, nil, true, minAutoContext},
		{"most that fits, with tools", "", nil, []model.Capability{model.CapabilityTools}, true, minAutoContextTools},
		{"set for the server", "32768", nil, nil, false, 32768},
		{"set in the model", "32768", map[string]any{"num_ctx": float64(8192)}, nil, false, 8192},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_CONTEXT_LENGTH", tt.env)
			s := &Server{sched: InitScheduler(t.Context())}
			m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors", Capabilities: []string{"tools"}}, Options: tt.model}
			loaded := make(chan *LlmRequest, 1)
			go func() {
				req := <-s.sched.pendingReqCh
				loaded <- req
				req.successCh <- &runnerRef{llama: &mockLlm{}}
			}()
			_, _, opts, err := s.scheduleRunnerForModel(t.Context(), m, tt.caps, request, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if req := <-loaded; req.numCtxAuto != tt.wantAuto || req.opts.NumCtx != tt.want {
				t.Errorf("loaded with automatic = %v and %d tokens, want %v and %d", req.numCtxAuto, req.opts.NumCtx, tt.wantAuto, tt.want)
			}
			if opts.NumCtx != 512 {
				t.Errorf("the request has %d tokens, want 512", opts.NumCtx)
			}
		})
	}
}

func TestModelOptionsGenerationDefaultsPriority(t *testing.T) {
	m := &Model{
		GenerationDefaults: model.GenerationDefaults{
			"top_k":          int64(12),
			"top_p":          float64(0.7),
			"min_p":          float64(0.05),
			"temperature":    float64(0.4),
			"repeat_last_n":  int64(128),
			"repeat_penalty": float64(1.2),
		},
		Options: map[string]any{
			"top_p":         float64(0.5),
			"min_p":         float64(0),
			"repeat_last_n": float64(0),
		},
	}
	requestOpts := map[string]any{
		"temperature":    float64(0),
		"repeat_penalty": float64(1.5),
	}

	opts, err := (&Server{}).modelOptions(m, requestOpts)
	if err != nil {
		t.Fatal(err)
	}

	if opts.TopK != 12 {
		t.Fatalf("TopK = %d, want 12", opts.TopK)
	}
	if opts.TopP != 0.5 {
		t.Fatalf("TopP = %v, want 0.5", opts.TopP)
	}
	if opts.MinP != 0 {
		t.Fatalf("MinP = %v, want 0", opts.MinP)
	}
	if opts.Temperature != 0 {
		t.Fatalf("Temperature = %v, want 0", opts.Temperature)
	}
	if opts.RepeatLastN != 0 {
		t.Fatalf("RepeatLastN = %d, want 0", opts.RepeatLastN)
	}
	if opts.RepeatPenalty != 1.5 {
		t.Fatalf("RepeatPenalty = %v, want 1.5", opts.RepeatPenalty)
	}
}

func TestModelOptionsEmbeddingNumBatchDefault(t *testing.T) {
	tests := []struct {
		name             string
		capabilities     []string
		modelOpts        map[string]any
		requestOpts      map[string]any
		expectedNumBatch int
	}{
		{
			name:             "embedding model defaults to embedding batch size",
			capabilities:     []string{string(model.CapabilityEmbedding)},
			expectedNumBatch: llm.DefaultEmbeddingNumBatch,
		},
		{
			name:             "embedding default is capped at launch, not by num_ctx",
			capabilities:     []string{string(model.CapabilityEmbedding)},
			requestOpts:      map[string]any{"num_ctx": float64(30)},
			expectedNumBatch: llm.DefaultEmbeddingNumBatch,
		},
		{
			name:             "model num_batch overrides embedding default",
			capabilities:     []string{string(model.CapabilityEmbedding)},
			modelOpts:        map[string]any{"num_batch": float64(1024)},
			expectedNumBatch: 1024,
		},
		{
			name:             "request num_batch overrides embedding default",
			capabilities:     []string{string(model.CapabilityEmbedding)},
			requestOpts:      map[string]any{"num_batch": float64(4096)},
			expectedNumBatch: 4096,
		},
		{
			name:         "non embedding model is automatic",
			capabilities: []string{string(model.CapabilityCompletion)},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := &Server{}
			m := &Model{
				Options: tt.modelOpts,
			}
			m.Config.Capabilities = tt.capabilities

			opts, err := s.modelOptions(m, tt.requestOpts)
			if err != nil {
				t.Fatalf("modelOptions failed: %v", err)
			}

			if opts.NumBatch != tt.expectedNumBatch {
				t.Fatalf("NumBatch = %d, want %d", opts.NumBatch, tt.expectedNumBatch)
			}
		})
	}
}

func TestModelOptionsDraftNumPredictDefault(t *testing.T) {
	tests := []struct {
		name        string
		model       *Model
		requestOpts map[string]any
		want        int
	}{
		{
			name:  "separate draft model keeps default enabled",
			model: &Model{DraftPath: "draft.gguf"},
			want:  4,
		},
		{
			name:  "embedded draft requires explicit parameter",
			model: &Model{},
			want:  0,
		},
		{
			name:  "model parameter enables embedded draft",
			model: &Model{Options: map[string]any{"draft_num_predict": float64(4)}},
			want:  4,
		},
		{
			name:        "request parameter enables embedded draft",
			model:       &Model{},
			requestOpts: map[string]any{"draft_num_predict": float64(8)},
			want:        8,
		},
		{
			name:        "request can disable separate draft model",
			model:       &Model{DraftPath: "draft.gguf"},
			requestOpts: map[string]any{"draft_num_predict": float64(0)},
			want:        0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts, err := (&Server{}).modelOptions(tt.model, tt.requestOpts)
			if err != nil {
				t.Fatal(err)
			}
			if opts.DraftNumPredict != tt.want {
				t.Fatalf("DraftNumPredict = %d, want %d", opts.DraftNumPredict, tt.want)
			}
		})
	}
}

func TestModelOptionsNumBatch(t *testing.T) {
	fixed := map[string]any{"num_batch": float64(512)}
	null := map[string]any{"num_batch": nil}
	for _, tt := range []struct {
		name           string
		model, request map[string]any
		want           int
	}{
		{"automatic", nil, nil, 0},
		{"null", null, null, 0},
		{"model", fixed, null, 512},
		{"request", nil, fixed, 512},
		{"override", fixed, map[string]any{"num_batch": float64(1024)}, 1024},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := &Model{ModelPath: "model.gguf", Options: tt.model}
			opts, err := (&Server{}).modelOptions(m, tt.request)
			if err != nil || opts.NumBatch != tt.want {
				t.Fatalf("num_batch = %d, err = %v, want %d", opts.NumBatch, err, tt.want)
			}
		})
	}
}
