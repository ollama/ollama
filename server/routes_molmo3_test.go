package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/types/model"
)

func TestChatMolmo3OpenAIUserFragments(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "molmo3-parts", manifest.RunnerMLX, manifest.FormatSafetensors, model.ConfigV2{
		ModelFormat: manifest.FormatSafetensors, Renderer: "molmo3", Capabilities: []string{"completion", "vision"},
	}, nil)
	for _, tc := range []struct {
		name           string
		responseFormat string
		wantFormat     string
	}{
		{name: "ordinary"},
		{name: "schema", responseFormat: `,"response_format":{"type":"json_schema","json_schema":{"name":"color","schema":{"type":"object"}}}`, wantFormat: `{"type":"object"}`},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tc.name, stream), func(t *testing.T) {
				// Exercise the adapter, prompt and transport; inference is mocked.
				const output = `{"color":"red"}`
				requests := make(chan llm.CompletionRequest, 1)
				mock := &mockRunner{CompletionFn: func(_ context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
					requests <- req
					fn(llm.CompletionResponse{Content: output[:9]})
					fn(llm.CompletionResponse{Content: output[9:], Done: true, DoneReason: llm.DoneReasonStop})
					return nil
				}}
				s := newServerWithMockRunner(t, mock)
				router := gin.New()
				router.POST("/v1/chat/completions", middleware.ChatMiddleware(), s.ChatHandler)
				body := fmt.Sprintf(`{"model":"molmo3-parts","stream":%t%s,"messages":[{"role":"user","content":[{"type":"text","text":"Compare "},{"type":"image_url","image_url":{"url":"data:image/png;base64,Zmlyc3Q="}},{"type":"text","text":"these."},{"type":"image_url","image_url":{"url":"data:image/png;base64,c2Vjb25k"}}]}]}`, stream, tc.responseFormat)
				w := NewRecorder()
				router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
				if w.Code != http.StatusOK {
					t.Fatalf("status = %d: %s", w.Code, w.Body.String())
				}
				select {
				case req := <-requests:
					want := "<|im_start|>user\nImage 1[img-0]Image 2[img-1]Compare these.<|im_end|>\n<|im_start|>assistant\n"
					if req.Prompt != want || string(req.Format) != tc.wantFormat {
						t.Fatalf("prompt/format = %q/%s, want %q/%s", req.Prompt, req.Format, want, tc.wantFormat)
					}
					if len(req.Media) != 2 || req.Media[0].ID != 0 || req.Media[1].ID != 1 || !bytes.Equal(req.Media[0].Data, []byte("first")) || !bytes.Equal(req.Media[1].Data, []byte("second")) {
						t.Fatalf("media order changed: %+v", req.Media)
					}
				default:
					t.Fatal("completion was not called")
				}
				var content strings.Builder
				done := false
				for _, line := range strings.Split(strings.TrimSpace(w.Body.String()), "\n") {
					if line == "" {
						continue
					}
					if stream {
						if !strings.HasPrefix(line, "data: ") {
							t.Fatalf("invalid SSE line: %q", line)
						}
						line = strings.TrimPrefix(line, "data: ")
						if line == "[DONE]" {
							done = true
							continue
						}
					}
					if done {
						t.Fatal("response after stream completion")
					}
					var response struct {
						Choices []struct {
							Message struct{ Content string }
							Delta   struct{ Content string }
						}
					}
					if err := json.Unmarshal([]byte(line), &response); err != nil {
						t.Fatal(err)
					}
					if len(response.Choices) != 1 {
						t.Fatalf("expected one choice: %s", line)
					}
					if stream {
						content.WriteString(response.Choices[0].Delta.Content)
					} else {
						content.WriteString(response.Choices[0].Message.Content)
					}
				}
				if content.String() != output || stream && !done {
					t.Fatalf("content = %q, stream done = %t", content.String(), done)
				}
			})
		}
	}
}
