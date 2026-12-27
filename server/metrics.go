package server

import (
	"context"
	"log/slog"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/metrics"
	"github.com/ollama/ollama/llm"
)

func (s *Server) MetricsHandler(c *gin.Context) {
	c.Header("Content-Type", metrics.ContentType)
	if err := s.metrics.Write(c.Writer); err != nil {
		slog.Debug("failed to write metrics", "error", err)
	}
}

func isInferenceRoute(method, path string) bool {
	switch path {
	case "/api/generate", "/api/chat", "/api/embed", "/api/embeddings":
		return true
	default:
		return method == http.MethodPost && strings.HasPrefix(path, "/v1/")
	}
}

func (s *Server) measureRequest(c *gin.Context) {
	if !isInferenceRoute(c.Request.Method, c.FullPath()) {
		return
	}
	ctx, req := s.metrics.Start(c.Request.Context())
	// net/http only deletes uploaded files from the original request.
	*c.Request = *c.Request.WithContext(ctx)
	status := http.StatusInternalServerError
	defer func() { req.Finish(status) }()
	c.Next()
	status = c.Writer.Status()
}

func measureResponse(ctx context.Context, done bool, m api.Metrics) {
	req := metrics.FromContext(ctx)
	if !done {
		req.FirstToken()
		return
	}
	var cached int
	if m.PromptEvalCachedCount != nil {
		cached = *m.PromptEvalCachedCount
	}
	req.Done(m.PromptEvalCount, cached, m.EvalCount, m.EvalDuration)
}

// measureModel records a complete response under the name the client used for
// the model. Embeddings have no reason.
func (s *Server) measureModel(model, reason string, m api.Metrics) {
	s.metrics.AddModelUsage(model, reason, metrics.ModelUsage{
		PromptTokens:     m.PromptEvalCount,
		CompletionTokens: m.EvalCount,
		Total:            m.TotalDuration,
		Load:             m.LoadDuration,
		Prompt:           m.PromptEvalDuration,
		Completion:       m.EvalDuration,
	})
}

// lastMemorySize returns a function that never waits for the runner.
func lastMemorySize(runner llm.LlamaServer) func() (total, vram uint64) {
	if r, ok := runner.(interface{ LastMemorySize() (total, vram uint64) }); ok {
		return r.LastMemorySize
	}
	total, vram := runner.MemorySize()
	return func() (uint64, uint64) { return total, vram }
}
