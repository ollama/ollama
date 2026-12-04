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

	"github.com/ollama/ollama/compattest"
)

// TestCompatScenarios replays every compattest scenario through each
// compatible endpoint, streamed and not, and checks the response against the
// rules of that endpoint's API.
func TestCompatScenarios(t *testing.T) {
	gin.SetMode(gin.TestMode)

	middlewares := map[string]func() gin.HandlerFunc{
		compattest.AnthropicMessages.Name: func() gin.HandlerFunc { return AnthropicMessagesMiddleware() },
		compattest.ChatCompletions.Name:   func() gin.HandlerFunc { return ChatMiddleware() },
		compattest.Responses.Name:         func() gin.HandlerFunc { return ResponsesMiddleware() },
	}

	for _, format := range compattest.Formats() {
		middleware, ok := middlewares[format.Name]
		if !ok {
			t.Fatalf("no middleware for format %s", format.Name)
		}
		for _, s := range compattest.Scenarios() {
			for _, stream := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s/%s/stream=%t", format.Name, s.Name, stream), func(t *testing.T) {
					t.Parallel()

					router := gin.New()
					router.Use(middleware())
					router.POST(format.Path, scenarioBackend(t, s, stream))

					req := httptest.NewRequest(http.MethodPost, format.Path, bytes.NewReader(format.Request(stream)))
					req.Header.Set("Content-Type", "application/json")
					resp := httptest.NewRecorder()
					router.ServeHTTP(resp, req)

					err := format.Check(s, stream, compattest.Response{
						Status:      resp.Code,
						ContentType: resp.Header().Get("Content-Type"),
						Body:        resp.Body.Bytes(),
					})
					issues := strings.Join(knownScenarioFailures(format, s, stream), ", ")
					switch {
					case issues != "" && err == nil:
						t.Errorf("passes now; remove it from knownScenarioFailures for %s", issues)
					case issues != "":
						t.Skipf("known failure: %s", issues)
					case err != nil:
						t.Errorf("%v\n\nresponse body:\n%s", err, resp.Body.String())
					}
				})
			}
		}
	}
}

// scenarioBackend answers like the native chat handler: a streaming request
// gets NDJSON chunks, with a failure written in-band once the first chunk has
// committed HTTP 200; a non-streaming request gets one response, or an HTTP
// 500 error.
func scenarioBackend(t *testing.T, s compattest.Scenario, stream bool) gin.HandlerFunc {
	return func(c *gin.Context) {
		if !stream {
			if s.Ending == compattest.Error {
				c.JSON(http.StatusInternalServerError, gin.H{"error": compattest.ErrorMessage})
				return
			}
			c.JSON(http.StatusOK, s.Final())
			return
		}

		c.Header("Content-Type", "application/x-ndjson")
		enc := json.NewEncoder(c.Writer)
		for _, chunk := range s.Chunks() {
			if err := enc.Encode(chunk); err != nil {
				t.Error(err)
				return
			}
		}
		if s.Ending == compattest.Error {
			if err := enc.Encode(gin.H{"error": compattest.ErrorMessage}); err != nil {
				t.Error(err)
			}
		}
	}
}

// knownScenarioFailures returns the issues tracking the bugs that make this
// case fail, or nothing if the case should pass. A case that passes while
// listed fails the test, so the change that fixes a bug must remove it here.
func knownScenarioFailures(format compattest.Format, s compattest.Scenario, stream bool) []string {
	if !stream && s.Ending == compattest.Error {
		// The request fails with HTTP 500 before any output is converted.
		return nil
	}
	var issues []string
	switch format.Name {
	case compattest.AnthropicMessages.Name:
		// The stream closes the thinking block for good once text or a tool
		// call follows it, so later thinking is dropped.
		if stream && count(s, compattest.Thinking) > 1 {
			issues = append(issues, "https://github.com/ollama/ollama/issues/19109")
		}
	case compattest.Responses.Name:
		// Text is dropped from a turn with tool calls: all of it when not
		// streaming; when streaming, the text after the first call and any
		// text sent in the same chunk as a call.
		merged := s.Chunking == compattest.Merged && s.Follows(compattest.Text, compattest.ToolCall)
		if s.Has(compattest.ToolCall) && s.Has(compattest.Text) && (!stream || merged || hasAfter(s, compattest.ToolCall, compattest.Text)) {
			issues = append(issues, "https://github.com/ollama/ollama/issues/20181")
		}
		// Reasoning after text is added at the open message's output_index.
		if stream && s.Follows(compattest.Text, compattest.Thinking) {
			issues = append(issues, "https://github.com/ollama/ollama/issues/19958")
		}
	}
	return issues
}

func count(s compattest.Scenario, k compattest.Kind) int {
	n := 0
	for _, seg := range s.Segments {
		if seg.Kind == k {
			n++
		}
	}
	return n
}

// hasAfter reports whether a segment of kind b comes anywhere after a segment
// of kind a.
func hasAfter(s compattest.Scenario, a, b compattest.Kind) bool {
	seenA := false
	for _, seg := range s.Segments {
		if seenA && seg.Kind == b {
			return true
		}
		if seg.Kind == a {
			seenA = true
		}
	}
	return false
}
