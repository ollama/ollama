package server

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// resetAfter writes body as a streaming response and then resets the
// connection, the way a dropped network path looks to the proxy.
func resetAfter(t *testing.T, contentType, encoding, body string) *httptest.Server {
	t.Helper()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", contentType)
		if encoding != "" {
			w.Header().Set("Content-Encoding", encoding)
		}
		w.WriteHeader(http.StatusOK)
		fmt.Fprint(w, body)
		w.(http.Flusher).Flush()

		conn, _, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Errorf("hijack: %v", err)
			return
		}
		if tcp, ok := conn.(*net.TCPConn); ok {
			_ = tcp.SetLinger(0)
		}
		conn.Close()
	}))
	t.Cleanup(upstream.Close)
	return upstream
}

func TestCloudProxyReportsInterruptedStream(t *testing.T) {
	const (
		ndjson = "application/x-ndjson"
		sse    = "text/event-stream"
	)
	chatRecord := `{"model":"test-model","message":{"role":"assistant","content":"Hel"},"done":false}` + "\n"
	openAIChunk := `data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hel"}}]}` + "\n\n"

	cases := []struct {
		name        string
		path        string
		body        string
		contentType string
		upstream    string
		check       func(t *testing.T, got string)
	}{
		{
			name:        "api chat",
			path:        "/api/chat",
			body:        `{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`,
			contentType: ndjson,
			upstream:    chatRecord,
			check:       checkNDJSONError(chatRecord),
		},
		{
			name:        "api chat partial record",
			path:        "/api/chat",
			body:        `{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`,
			contentType: ndjson,
			upstream:    chatRecord + `{"model":"test-model","mess`,
			check:       checkNDJSONError(chatRecord + `{"model":"test-model","mess` + "\n"),
		},
		{
			name:        "api generate",
			path:        "/api/generate",
			body:        `{"model":"test-model:cloud","prompt":"hi"}`,
			contentType: ndjson,
			upstream:    `{"model":"test-model","response":"Hel","done":false}` + "\n",
			check:       checkNDJSONError(`{"model":"test-model","response":"Hel","done":false}` + "\n"),
		},
		{
			name:        "openai chat completions",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    openAIChunk,
			check:       checkOpenAIError(openAIChunk),
		},
		{
			name:        "openai chat completions partial frame",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    openAIChunk + `data: {"id":"c1"`,
			check:       checkOpenAIError(openAIChunk + `data: {"id":"c1"` + "\n\n"),
		},
		{
			name:        "openai completions",
			path:        "/v1/completions",
			body:        `{"model":"test-model:cloud","stream":true,"prompt":"hi"}`,
			contentType: sse,
			upstream:    `data: {"id":"c1","object":"text_completion","choices":[{"index":0,"text":"Hel"}]}` + "\n\n",
			check:       checkOpenAIError(`data: {"id":"c1","object":"text_completion","choices":[{"index":0,"text":"Hel"}]}` + "\n\n"),
		},
		{
			name:        "anthropic messages",
			path:        "/v1/messages",
			body:        `{"model":"test-model:cloud","stream":true,"max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    "event: message_start\ndata: {\"type\":\"message_start\"}\n\n",
			check: checkSSEErrorEvent("event: message_start\ndata: {\"type\":\"message_start\"}\n\n", func(t *testing.T, data map[string]any) {
				errObj, _ := data["error"].(map[string]any)
				if data["type"] != "error" || errObj["type"] != "api_error" || !strings.HasPrefix(fmt.Sprint(errObj["message"]), "failed to read cloud response: ") {
					t.Errorf("unexpected anthropic error event: %v", data)
				}
			}),
		},
		{
			name:        "openai responses",
			path:        "/v1/responses",
			body:        `{"model":"test-model:cloud","stream":true,"input":"hi"}`,
			contentType: sse,
			upstream:    "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0}\n\n",
			check: checkSSEErrorEvent("event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0}\n\n", func(t *testing.T, data map[string]any) {
				if data["type"] != "error" || data["code"] != "server_error" || !strings.HasPrefix(fmt.Sprint(data["message"]), "failed to read cloud response: ") {
					t.Errorf("unexpected responses error event: %v", data)
				}
			}),
		},
		{
			// A plain-text record cannot be appended to an encoded body.
			name:        "encoded body left alone",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    "\x1f\x8b\x08\x00partial",
			check: func(t *testing.T, got string) {
				if got != "\x1f\x8b\x08\x00partial" {
					t.Errorf("encoded body changed: %q", got)
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			encoding := ""
			if strings.HasPrefix(tc.upstream, "\x1f\x8b") {
				encoding = "gzip"
			}
			upstream := resetAfter(t, tc.contentType, encoding, tc.upstream)
			local := cloudAnthropicServer(t, upstream.URL)

			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, local.URL+tc.path, strings.NewReader(tc.body))
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Content-Type", "application/json")
			if encoding != "" {
				req.Header.Set("Accept-Encoding", encoding)
			}
			resp, err := local.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			got, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatalf("local response did not end cleanly: %v (body %q)", err, got)
			}
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("expected status 200, got %d: %s", resp.StatusCode, got)
			}
			tc.check(t, string(got))
		})
	}
}

func checkNDJSONError(prefix string) func(*testing.T, string) {
	return func(t *testing.T, got string) {
		t.Helper()
		rest, ok := strings.CutPrefix(got, prefix)
		if !ok {
			t.Fatalf("expected upstream output %q to be relayed, got %q", prefix, got)
		}
		line, ok := strings.CutSuffix(rest, "\n")
		if !ok || strings.Contains(line, "\n") {
			t.Fatalf("expected exactly one trailing record, got %q", rest)
		}
		var record map[string]any
		if err := json.Unmarshal([]byte(line), &record); err != nil {
			t.Fatalf("trailing record is not JSON: %q", line)
		}
		if msg, _ := record["error"].(string); !strings.HasPrefix(msg, "failed to read cloud response: ") || len(record) != 1 {
			t.Errorf("unexpected error record: %q", line)
		}
	}
}

func checkOpenAIError(prefix string) func(*testing.T, string) {
	return func(t *testing.T, got string) {
		t.Helper()
		rest, ok := strings.CutPrefix(got, prefix)
		if !ok {
			t.Fatalf("expected upstream output %q to be relayed, got %q", prefix, got)
		}
		frame, ok := strings.CutSuffix(rest, "data: [DONE]\n\n")
		if !ok {
			t.Fatalf("expected stream to end with [DONE], got %q", rest)
		}
		data, ok := strings.CutPrefix(frame, "data: ")
		if !ok {
			t.Fatalf("expected an SSE error frame, got %q", frame)
		}
		data, ok = strings.CutSuffix(data, "\n\n")
		if !ok {
			t.Fatalf("expected one SSE error frame, got %q", frame)
		}
		var payload struct {
			Error struct {
				Message string `json:"message"`
				Type    string `json:"type"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &payload); err != nil {
			t.Fatalf("error frame is not JSON: %q", data)
		}
		if payload.Error.Type != "api_error" || !strings.HasPrefix(payload.Error.Message, "failed to read cloud response: ") {
			t.Errorf("unexpected error frame: %q", data)
		}
	}
}

func checkSSEErrorEvent(prefix string, check func(*testing.T, map[string]any)) func(*testing.T, string) {
	return func(t *testing.T, got string) {
		t.Helper()
		rest, ok := strings.CutPrefix(got, prefix)
		if !ok {
			t.Fatalf("expected upstream output %q to be relayed, got %q", prefix, got)
		}
		data, ok := strings.CutPrefix(rest, "event: error\ndata: ")
		if !ok {
			t.Fatalf("expected an error event, got %q", rest)
		}
		data, ok = strings.CutSuffix(data, "\n\n")
		if !ok || strings.Contains(data, "\n") {
			t.Fatalf("expected the error event to end the stream, got %q", rest)
		}
		var payload map[string]any
		if err := json.Unmarshal([]byte(data), &payload); err != nil {
			t.Fatalf("error event is not JSON: %q", data)
		}
		check(t, payload)
	}
}
