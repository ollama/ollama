package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"
)

type cloudProxyTestTransport func(*http.Request) (*http.Response, error)

func (f cloudProxyTestTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func TestCloudProxyReportsInterruptedStream(t *testing.T) {
	const (
		ndjson = "application/x-ndjson"
		sse    = "text/event-stream"
	)
	chatRecord := `{"model":"test-model","message":{"role":"assistant","content":"Hel"},"done":false}` + "\n"
	openAIChunk := `data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hel"}}]}` + "\n\n"
	openAICompletion := `data: {"id":"c1","object":"text_completion","choices":[{"index":0,"text":"Hel"}]}` + "\n\n"
	openAIDone := "data: [DONE]\n\n"
	messageStart := "event: message_start\ndata: {\"type\":\"message_start\"}\n\n"
	messageStop := "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	responseCreated := "event: response.created\n" +
		`data: {"type":"response.created","sequence_number":0,"response":{"id":"resp_cloud","object":"response","status":"in_progress","model":"test-model","output":[]}}` + "\n\n"

	cases := []struct {
		name        string
		path        string
		body        string
		contentType string
		encoding    string
		upstream    string
		check       func(t *testing.T, got string)
	}{
		{
			name:        "native stream left alone",
			path:        "/api/chat",
			body:        `{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`,
			contentType: ndjson,
			upstream:    chatRecord + `{"model":"test-model","mess`,
			check:       checkProxyBody(chatRecord + `{"model":"test-model","mess`),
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
			check:       checkOpenAIError(openAIChunk),
		},
		{
			name:        "openai chat completions partial done frame",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    openAIChunk + strings.TrimSuffix(openAIDone, "\n"),
			check:       checkOpenAIError(openAIChunk),
		},
		{
			name:        "openai chat completions after completion",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    openAIChunk + "data: [DONE]\r\n\r\n",
			check:       checkProxyBody(openAIChunk + "data: [DONE]\r\n\r\n"),
		},
		{
			name:        "openai chat completions with split CRLF",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    strings.ReplaceAll(openAIChunk, "\n", "\r\n") + "event: message\r\ndata: {",
			check:       checkOpenAIError(strings.ReplaceAll(openAIChunk, "\n", "\r\n")),
		},
		{
			name:        "openai chat completions after a heartbeat",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    ": heartbeat\n" + openAIChunk + `data: {"id":"c1"`,
			check:       checkOpenAIError(": heartbeat\n" + openAIChunk),
		},
		{
			name:        "openai completions",
			path:        "/v1/completions",
			body:        `{"model":"test-model:cloud","stream":true,"prompt":"hi"}`,
			contentType: sse,
			upstream:    openAICompletion,
			check:       checkOpenAIError(openAICompletion),
		},
		{
			name:        "openai completions after completion",
			path:        "/v1/completions",
			body:        `{"model":"test-model:cloud","stream":true,"prompt":"hi"}`,
			contentType: sse,
			upstream:    openAICompletion + openAIDone,
			check:       checkProxyBody(openAICompletion + openAIDone),
		},
		{
			name:        "anthropic messages",
			path:        "/v1/messages",
			body:        `{"model":"test-model:cloud","stream":true,"max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    messageStart,
			check: checkSSEErrorEvent(messageStart, "error", func(t *testing.T, data map[string]any) {
				errObj, _ := data["error"].(map[string]any)
				if data["type"] != "error" || errObj["type"] != "api_error" || !isCloudReadError(errObj["message"]) {
					t.Errorf("unexpected anthropic error event: %v", data)
				}
			}),
		},
		{
			name:        "anthropic messages after completion",
			path:        "/v1/messages",
			body:        `{"model":"test-model:cloud","stream":true,"max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    messageStart + messageStop,
			check:       checkProxyBody(messageStart + messageStop),
		},
		{
			name:        "openai responses left alone",
			path:        "/v1/responses",
			body:        `{"model":"test-model:cloud","stream":true,"input":"hi"}`,
			contentType: sse,
			upstream:    responseCreated + "event: response.output_text.delta\ndata: {",
			check:       checkProxyBody(responseCreated + "event: response.output_text.delta\ndata: {"),
		},
		{
			name:        "encoded body left alone",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			encoding:    "gzip",
			upstream:    "\x1f\x8b\x08\x00partial",
			check:       checkProxyBody("\x1f\x8b\x08\x00partial"),
		},
	}

	setTestHome(t, t.TempDir())
	t.Setenv("OLLAMA_NO_CLOUD", "0")
	t.Setenv("OLLAMA_AUTH", "0")
	withCloudProxyBaseURL(t, "http://upstream.test")
	router, err := (&Server{}).GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	originalClient := http.DefaultClient
	t.Cleanup(func() { http.DefaultClient = originalClient })

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			http.DefaultClient = &http.Client{Transport: cloudProxyTestTransport(func(*http.Request) (*http.Response, error) {
				header := http.Header{"Content-Type": {tc.contentType}}
				if tc.encoding != "" {
					header.Set("Content-Encoding", tc.encoding)
				}
				// Deliver the same read error as an interrupted HTTP response.
				body := io.MultiReader(iotest.OneByteReader(strings.NewReader(tc.upstream)), iotest.ErrReader(io.ErrUnexpectedEOF))
				return &http.Response{StatusCode: http.StatusOK, Header: header, Body: io.NopCloser(body)}, nil
			})}
			req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, tc.path, strings.NewReader(tc.body))
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			router.ServeHTTP(w, req)
			if w.Code != http.StatusOK {
				t.Fatalf("expected status %d, got %d: %s", http.StatusOK, w.Code, w.Body)
			}
			tc.check(t, w.Body.String())
		})
	}
}

func checkOpenAIError(prefix string) func(*testing.T, string) {
	return func(t *testing.T, got string) {
		t.Helper()
		if !strings.HasPrefix(got, prefix) {
			t.Fatalf("expected upstream output %q to be relayed, got %q", prefix, got)
		}
		events := parseProxyTestEvents(t, got)
		if len(events) != 3 || !events[2].done {
			t.Fatalf("expected the upstream event, an error, and [DONE], got %q", got)
		}
		errObj, _ := events[1].data["error"].(map[string]any)
		if errObj["type"] != "api_error" || !isCloudReadError(errObj["message"]) {
			t.Errorf("unexpected error frame: %v", events[1])
		}
	}
}

func checkSSEErrorEvent(prefix, eventName string, check func(*testing.T, map[string]any)) func(*testing.T, string) {
	return func(t *testing.T, got string) {
		t.Helper()
		if !strings.HasPrefix(got, prefix) {
			t.Fatalf("expected upstream output %q to be relayed, got %q", prefix, got)
		}
		events := parseProxyTestEvents(t, got)
		if len(events) != len(parseProxyTestEvents(t, prefix))+1 || events[len(events)-1].name != eventName {
			t.Fatalf("expected a final %s event, got %q", eventName, got)
		}
		check(t, events[len(events)-1].data)
	}
}

func checkProxyBody(want string) func(*testing.T, string) {
	return func(t *testing.T, got string) {
		t.Helper()
		if got != want {
			t.Errorf("expected body %q, got %q", want, got)
		}
	}
}

func isCloudReadError(value any) bool {
	message, _ := value.(string)
	return strings.HasPrefix(message, "failed to read cloud response: ")
}

type proxyTestEvent struct {
	name string
	data map[string]any
	done bool
}

func parseProxyTestEvents(t *testing.T, body string) []proxyTestEvent {
	t.Helper()
	body = strings.ReplaceAll(strings.ReplaceAll(body, "\r\n", "\n"), "\r", "\n")
	var events []proxyTestEvent
	for frame := range strings.SplitSeq(body, "\n\n") {
		var event proxyTestEvent
		var data []string
		for line := range strings.SplitSeq(frame, "\n") {
			field, value, _ := strings.Cut(line, ":")
			value = strings.TrimPrefix(value, " ")
			switch field {
			case "event":
				event.name = value
			case "data":
				data = append(data, value)
			}
		}
		if len(data) == 0 {
			continue
		}
		payload := strings.Join(data, "\n")
		event.done = payload == "[DONE]"
		if !event.done {
			if err := json.Unmarshal([]byte(payload), &event.data); err != nil {
				t.Fatalf("can't decode event %q: %v", frame, err)
			}
		}
		events = append(events, event)
	}
	return events
}
