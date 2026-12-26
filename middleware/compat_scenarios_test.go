package middleware

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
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
					if err != nil {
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
