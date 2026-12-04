package middleware

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/apicompattest"
)

func TestCompatScenarios(t *testing.T) {
	gin.SetMode(gin.TestMode)

	middlewares := map[string]func() gin.HandlerFunc{
		apicompattest.AnthropicMessages.Name: func() gin.HandlerFunc { return AnthropicMessagesMiddleware() },
		apicompattest.ChatCompletions.Name:   func() gin.HandlerFunc { return ChatMiddleware() },
		apicompattest.Responses.Name:         func() gin.HandlerFunc { return ResponsesMiddleware() },
	}

	for _, format := range apicompattest.Formats() {
		middleware, ok := middlewares[format.Name]
		if !ok {
			t.Fatalf("no middleware for format %s", format.Name)
		}
		for _, scenario := range apicompattest.Scenarios() {
			for _, stream := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s/%s/stream=%t", format.Name, scenario.Name, stream), func(t *testing.T) {
					t.Parallel()

					router := gin.New()
					router.Use(middleware())
					router.POST(format.Path, scenarioBackend(t, scenario, stream))

					req := httptest.NewRequest(http.MethodPost, format.Path, bytes.NewReader(format.Request(stream)))
					req.Header.Set("Content-Type", "application/json")
					recorder := httptest.NewRecorder()
					router.ServeHTTP(recorder, req)

					err := format.Check(scenario, stream, apicompattest.Response{
						Status:      recorder.Code,
						ContentType: recorder.Header().Get("Content-Type"),
						Body:        recorder.Body.Bytes(),
					})
					issues := strings.Join(knownScenarioFailures(format, scenario, stream), ", ")
					switch {
					case issues != "" && err == nil:
						t.Errorf("passes now; remove it from knownScenarioFailures for %s", issues)
					case issues != "":
						t.Skipf("known failure: %s", issues)
					case format.Name == apicompattest.Responses.Name && onlyCreatedAtChanged(err):
						// Fails only when the stream crosses a second boundary.
						t.Skip("known failure: https://github.com/ollama/ollama/issues/19105")
					case err != nil:
						t.Errorf("%v\n\nresponse body:\n%s", err, recorder.Body.String())
					}
				})
			}
		}
	}
}

// scenarioBackend answers like the native chat handler, which can only report
// a streaming failure in-band once the first chunk has sent HTTP 200.
func scenarioBackend(t *testing.T, scenario apicompattest.Scenario, stream bool) gin.HandlerFunc {
	return func(c *gin.Context) {
		if !stream {
			if scenario.Ending == apicompattest.Error {
				c.JSON(http.StatusInternalServerError, gin.H{"error": apicompattest.ErrorMessage})
				return
			}
			c.JSON(http.StatusOK, scenario.Final())
			return
		}

		c.Header("Content-Type", "application/x-ndjson")
		encoder := json.NewEncoder(c.Writer)
		for _, chunk := range scenario.Stream() {
			if err := encoder.Encode(chunk); err != nil {
				t.Error(err)
				return
			}
		}
		if scenario.Ending == apicompattest.Error {
			if err := encoder.Encode(gin.H{"error": apicompattest.ErrorMessage}); err != nil {
				t.Error(err)
			}
		}
	}
}

// knownScenarioFailures returns the issues for bugs that make this case fail.
// A listed case that passes fails the test, so a fix must remove its entry.
func knownScenarioFailures(format apicompattest.Format, scenario apicompattest.Scenario, stream bool) []string {
	if !stream && scenario.Ending == apicompattest.Error {
		return nil
	}
	var issues []string
	switch format.Name {
	case apicompattest.AnthropicMessages.Name:
		if stream && countKind(scenario, apicompattest.Thinking) > 1 {
			issues = append(issues, "https://github.com/ollama/ollama/issues/19109")
		}
	case apicompattest.Responses.Name:
		textInToolChunk := scenario.Chunking == apicompattest.Merged && scenario.Follows(apicompattest.Text, apicompattest.ToolCall)
		textAfterTool := hasAfter(scenario, apicompattest.ToolCall, apicompattest.Text)
		if scenario.Has(apicompattest.ToolCall) && scenario.Has(apicompattest.Text) && (!stream || textInToolChunk || textAfterTool) {
			issues = append(issues, "https://github.com/ollama/ollama/issues/20181")
		}
		if stream && scenario.Follows(apicompattest.Text, apicompattest.Thinking) {
			issues = append(issues, "https://github.com/ollama/ollama/issues/19958")
		}
	}
	return issues
}

func onlyCreatedAtChanged(err error) bool {
	if err == nil {
		return false
	}
	for _, problem := range strings.Split(err.Error(), "\n") {
		if !strings.Contains(problem, "created_at") {
			return false
		}
	}
	return true
}

func countKind(scenario apicompattest.Scenario, kind apicompattest.Kind) int {
	n := 0
	for _, segment := range scenario.Segments {
		if segment.Kind == kind {
			n++
		}
	}
	return n
}

func hasAfter(scenario apicompattest.Scenario, first, later apicompattest.Kind) bool {
	seenFirst := false
	for _, segment := range scenario.Segments {
		if seenFirst && segment.Kind == later {
			return true
		}
		if segment.Kind == first {
			seenFirst = true
		}
	}
	return false
}
