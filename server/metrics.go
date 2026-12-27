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

// countHTTP counts requests to every route, not only those for inference.
func (s *Server) countHTTP(c *gin.Context) {
	c.Next()
	status := c.Writer.Status()
	s.metrics.CountHTTP("all", status)
	if route := c.FullPath(); route != "" {
		s.metrics.CountHTTP(routeAction(route), status)
	}
}

// routeAction names a route by its last part, so /api/pull is "pull".
func routeAction(route string) string {
	switch route {
	case "/v1/chat/completions":
		return "chat"
	case "/v1/embeddings":
		return "embed"
	}
	if strings.Count(route, "/") < 2 {
		return "head"
	}
	return route[strings.LastIndex(route, "/")+1:]
}

func measureResponse(ctx context.Context, done bool, m api.Metrics) {
	req := metrics.FromContext(ctx)
	if !done {
		req.FirstToken()
		return
	}
	req.Done(m.PromptEvalCount, cachedTokens(m), m.EvalCount, m.EvalDuration)
}

func cachedTokens(m api.Metrics) int {
	if m.PromptEvalCachedCount == nil {
		return 0
	}
	return *m.PromptEvalCachedCount
}

// measureModel records a complete response under the full name of the model, so
// that it doesn't depend on how clients write it. Embeddings have no reason.
func (s *Server) measureModel(model *Model, reason string, m api.Metrics) {
	s.metrics.AddModelUsage(model.ShortName, reason, metrics.ModelUsage{
		PromptTokens:     m.PromptEvalCount,
		CachedTokens:     cachedTokens(m),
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
