package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/types/model"
)

func TestChatGroundingJSON(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, tt := range []struct {
		name        string
		family      string
		renderer    string
		format      string
		stream      bool
		logprobs    bool
		topLogprobs int
		gguf        bool
		generate    bool
		jsonObject  bool
		want        bool
		wantStatus  int
	}{
		{name: "document", family: "molmo3", format: `"json"`, want: true},
		{name: "packaged model without family", renderer: "molmo3", format: `"json"`, want: true},
		{name: "document ignores unused top logprobs", family: "molmo3", format: `"json"`, topLogprobs: 5, want: true},
		{name: "non MLX", family: "molmo3", format: `"json"`, gguf: true},
		{name: "streaming document", family: "molmo3", format: `"json"`, stream: true, want: true},
		{name: "json_object mapping", family: "molmo3", jsonObject: true, want: true},
		{name: "plain", family: "molmo3"},
		{name: "schema", family: "molmo3", format: `{"type":"object"}`},
		{name: "other model", family: "qwen3", format: `"json"`},
		{name: "generate", family: "molmo3", format: `"json"`, generate: true},
		{name: "reject document logprobs", family: "molmo3", format: `"json"`, logprobs: true, wantStatus: http.StatusBadRequest},
		{name: "plain logprobs", family: "molmo3", logprobs: true},
		{name: "schema logprobs", family: "molmo3", format: `{"type":"object"}`, logprobs: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			const name = "grounding-test"
			renderer := "molmo3"
			if tt.family != "molmo3" {
				renderer = "qwen3-coder"
			}
			if tt.renderer != "" {
				renderer = tt.renderer
			}
			runner, format := manifest.RunnerMLX, manifest.FormatSafetensors
			if tt.gguf {
				runner, format = manifest.RunnerLlamaCPP, manifest.FormatGGUF
			}
			writeShowManifestVariant(t, name, runner, format, model.ConfigV2{
				ModelFormat: format, ModelFamily: tt.family, Renderer: renderer,
				Capabilities: []string{"completion"},
			}, map[string]any{"general.architecture": "llama"})
			// This fixture checks transport, not model inference or decoding.
			const document = `{"text":"猫 <&>","multi_modal":[],"type":"text"}`
			requests := make(chan llm.CompletionRequest, 1)
			mock := &mockRunner{CompletionFn: func(_ context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
				requests <- req
				split := strings.Index(document, `,"multi_modal"`)
				fn(llm.CompletionResponse{Content: document[:split]})
				fn(llm.CompletionResponse{Content: document[split:], Done: true, DoneReason: llm.DoneReasonStop})
				return nil
			}}
			s := newServerWithMockRunner(t, mock)
			req := api.ChatRequest{
				Model: name, Messages: []api.Message{{Role: "user", Content: "Say hello."}},
				Format: json.RawMessage(tt.format), Stream: &tt.stream, Logprobs: tt.logprobs, TopLogprobs: tt.topLogprobs,
			}
			if tt.jsonObject {
				mapped, err := openai.FromChatRequest(openai.ChatCompletionRequest{
					ResponseFormat: &openai.ResponseFormat{Type: "json_object"},
				})
				if err != nil {
					t.Fatal(err)
				}
				req.Format = mapped.Format
			}
			var w *httptest.ResponseRecorder
			if tt.generate {
				w = createRequest(t, s.GenerateHandler, api.GenerateRequest{
					Model: name, Prompt: "Say hello.", Format: req.Format, Stream: &tt.stream,
				})
			} else {
				w = createRequest(t, s.ChatHandler, req)
			}
			status := tt.wantStatus
			if status == 0 {
				status = http.StatusOK
			}
			if w.Code != status {
				t.Fatalf("status = %d, want %d: %s", w.Code, status, w.Body.String())
			}
			if status != http.StatusOK {
				select {
				case <-requests:
					t.Fatal("rejected request reached completion")
				default:
				}
				return
			}
			select {
			case got := <-requests:
				if got.JSONDocument != tt.want || string(got.Format) != string(req.Format) || got.Logprobs != tt.logprobs {
					t.Fatalf("completion mode/format/logprobs = %t/%s/%t, want %t/%s/%t", got.JSONDocument, got.Format, got.Logprobs, tt.want, req.Format, tt.logprobs)
				}
			default:
				t.Fatal("completion was not called")
			}
			if tt.generate {
				return
			}
			var content strings.Builder
			decoder := json.NewDecoder(w.Body)
			done := false
			for {
				var response api.ChatResponse
				if err := decoder.Decode(&response); err == io.EOF {
					break
				} else if err != nil {
					t.Fatal(err)
				}
				if done {
					t.Fatal("response after Done")
				}
				content.WriteString(response.Message.Content)
				done = response.Done
			}
			if !done || content.String() != document {
				t.Fatalf("content = %q, done = %t", content.String(), done)
			}
		})
	}
}

func TestChatGroundingOpenAIImageParts(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "grounding-parts", manifest.RunnerMLX, manifest.FormatSafetensors, model.ConfigV2{
		ModelFormat: manifest.FormatSafetensors, Renderer: "molmo3", Capabilities: []string{"completion", "vision"},
	}, nil)
	requests := make(chan llm.CompletionRequest, 1)
	const document = `{"text":"result","multi_modal":[],"type":"text"}`
	mock := &mockRunner{CompletionFn: func(_ context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
		requests <- req
		fn(llm.CompletionResponse{Content: document, Done: true})
		return nil
	}}
	s := newServerWithMockRunner(t, mock)
	router := gin.New()
	router.POST("/v1/chat/completions", middleware.ChatMiddleware(), s.ChatHandler)
	// The adapter emits a separate user message for each text/image part.
	body := `{"model":"grounding-parts","stream":false,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":[{"type":"text","text":"Point to "},{"type":"image_url","image_url":{"url":"data:image/png;base64,Zmlyc3Q="}},{"type":"text","text":"the red region."},{"type":"image_url","image_url":{"url":"data:image/png;base64,c2Vjb25k"}}]}]}`
	w := NewRecorder()
	router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", w.Code, w.Body.String())
	}
	select {
	case req := <-requests:
		want := "<|im_start|>user\nImage 1[img-0]Image 2[img-1]Point to the red region.<|im_end|>\n<|im_start|>assistant\n"
		if !req.JSONDocument || req.Prompt != want {
			t.Fatalf("document=%t, prompt=%q, want %q", req.JSONDocument, req.Prompt, want)
		}
		if len(req.Media) != 2 || !bytes.Equal(req.Media[0].Data, []byte("first")) || !bytes.Equal(req.Media[1].Data, []byte("second")) {
			t.Fatalf("media order changed: %+v", req.Media)
		}
	default:
		t.Fatal("completion was not called")
	}
	var response struct {
		Choices []struct{ Message struct{ Content string } }
	}
	if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if len(response.Choices) != 1 || response.Choices[0].Message.Content != document {
		t.Fatalf("document content changed: %s", w.Body.String())
	}
}
