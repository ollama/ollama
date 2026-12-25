package middleware

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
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
					if err != nil {
						t.Fatalf("%v\n\nresponse body:\n%s", err, recorder.Body.String())
					}

					// Replay one complete stream per ordering. Chunk boundaries
					// no longer matter once the client has assembled the reply.
					if stream && scenario.Ending == apicompattest.Stop && scenario.Chunking == apicompattest.Separate && len(scenario.Segments) > 0 {
						checkReplay(t, middleware(), format, scenario, recorder.Body.Bytes())
					}
				})
			}
		}
	}
}

func checkReplay(t *testing.T, middleware gin.HandlerFunc, format apicompattest.Format, scenario apicompattest.Scenario, body []byte) {
	t.Helper()
	next, err := format.Replay(scenario, body)
	if err != nil {
		t.Fatal(err)
	}
	var chat api.ChatRequest
	router := gin.New()
	router.POST(format.Path, middleware, func(c *gin.Context) {
		if err := json.NewDecoder(c.Request.Body).Decode(&chat); err != nil {
			t.Fatal(err)
		}
	})
	req := httptest.NewRequest(http.MethodPost, format.Path, bytes.NewReader(next))
	req.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	router.ServeHTTP(recorder, req)
	if recorder.Code != http.StatusOK {
		t.Fatalf("replay returned %d: %s\nrequest: %s", recorder.Code, recorder.Body.String(), next)
	}
	if err := format.CheckReplay(scenario, chat.Messages); err != nil {
		t.Fatalf("%v\nreplay request: %s", err, next)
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
