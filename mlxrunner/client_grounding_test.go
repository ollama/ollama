package mlxrunner

import (
	"bufio"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestCompletionJSONDocumentRequest(t *testing.T) {
	for _, document := range []bool{false, true} {
		name := "grammar"
		if document {
			name = "document"
		}
		t.Run(name, func(t *testing.T) {
			requests := make(chan CompletionRequest, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req CompletionRequest
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				requests <- req
				if err := json.NewEncoder(w).Encode(CompletionResponse{Content: "result", Done: true}); err != nil {
					t.Error(err)
				}
			}))
			defer server.Close()
			client := &Client{port: server.Listener.Addr().(*net.TCPAddr).Port, client: server.Client()}
			var output llm.CompletionResponse
			err := client.Completion(t.Context(), llm.CompletionRequest{
				Prompt: "prompt", Format: json.RawMessage(`"json"`), JSONDocument: document,
			}, func(response llm.CompletionResponse) { output = response })
			if err != nil {
				t.Fatal(err)
			}
			got := <-requests
			wantGrammar := `{"type":"structural_tag","format":{"type":"json_schema","json_schema":{"type":"object"},"max_whitespace_cnt":32}}`
			if document {
				wantGrammar = "null"
				if grammar := requestGrammar(llm.CompletionRequest{Format: json.RawMessage(`"json"`), JSONDocument: true}); grammar != nil {
					t.Fatalf("document sampling grammar = %s", grammar)
				}
			}
			if got.JSONDocument != document || string(got.Format) != wantGrammar || got.Prompt != "prompt" {
				t.Fatalf("request = %+v, want document=%t, grammar=%s", got, document, wantGrammar)
			}
			if output.Content != "result" || !output.Done {
				t.Fatalf("response = %+v", output)
			}
		})
	}
}

func TestDocumentRLEClientReaders(t *testing.T) {
	// A synthetic one-column alternating mask has an initial zero run,
	// followed by one-pixel runs; the fourth and later counts encode deltas.
	const pixels = 128 << 10
	data, err := json.Marshal(map[string]any{
		"text": `<seg id="1">猫</seg>`, "type": "text",
		"multi_modal": []any{map[string]any{
			"type": "segmentation", "label": "猫", "grounding_id": 1,
			"annotation_image_size": nil, "mm_ids": nil, "confidence": nil,
			"text":  `<seg coords="<|PATCH_1|><|MASK|><|PATCH_32768|>">猫</seg>`,
			"masks": []any{map[string]any{"size": []int{pixels, 1}, "counts": "011" + strings.Repeat("0", pixels-2)}},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(data) <= bufio.MaxScanTokenSize {
		t.Fatal("fixture does not exceed the internal frame limit")
	}
	frames, err := documentResponses(string(data), CompletionResponse{Done: true, EvalCount: 19})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		enc := json.NewEncoder(w)
		if r.URL.Path == "/completion" {
			for _, frame := range frames {
				if err := enc.Encode(frame); err != nil {
					t.Error(err)
					return
				}
			}
			return
		}
		var req api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if req.Stream != nil && !*req.Stream {
			if err := enc.Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Content: string(data)}, Done: true}); err != nil {
				t.Error(err)
			}
			return
		}
		for _, frame := range frames {
			if err := enc.Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Content: frame.Content}, Done: frame.Done}); err != nil {
				t.Error(err)
				return
			}
		}
	}))
	defer server.Close()
	client := &Client{port: server.Listener.Addr().(*net.TCPAddr).Port, client: server.Client()}
	var content strings.Builder
	done := false
	if err := client.Completion(t.Context(), llm.CompletionRequest{JSONDocument: true}, func(response llm.CompletionResponse) {
		if done {
			t.Error("internal response after Done")
		}
		content.WriteString(response.Content)
		done = response.Done
	}); err != nil {
		t.Fatal(err)
	}
	if !done || content.String() != string(data) {
		t.Fatal("internal client changed the document")
	}
	base, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	apiClient := api.NewClient(base, server.Client())
	for _, stream := range []bool{false, true} {
		content.Reset()
		done = false
		if err := apiClient.Chat(t.Context(), &api.ChatRequest{Stream: &stream}, func(response api.ChatResponse) error {
			if done {
				t.Error("public response after Done")
			}
			content.WriteString(response.Message.Content)
			done = response.Done
			return nil
		}); err != nil {
			t.Fatalf("stream=%t: %v", stream, err)
		}
		if !done || content.String() != string(data) {
			t.Fatalf("public client changed the document with stream=%t", stream)
		}
	}
}
