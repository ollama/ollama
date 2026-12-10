package server

import (
	"bufio"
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
	chatDone := `{"model":"test-model","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}` + "\n"
	generateRecord := `{"model":"test-model","response":"Hel","done":false}` + "\n"
	generateDone := `{"model":"test-model","response":"","done":true,"done_reason":"stop"}` + "\n"
	openAIChunk := `data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hel"}}]}` + "\n\n"
	openAICompletion := `data: {"id":"c1","object":"text_completion","choices":[{"index":0,"text":"Hel"}]}` + "\n\n"
	openAIDone := "data: [DONE]\n\n"
	messageStart := "event: message_start\ndata: {\"type\":\"message_start\"}\n\n"
	messageStop := "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	responseCreated := "event: response.created\n" +
		`data: {"type":"response.created","sequence_number":3,"response":{"id":"resp_cloud","object":"response","status":"in_progress","model":"test-model","output":[]}}` + "\n\n"
	responseItemDone := "event: response.output_item.done\n" +
		`data: {"type":"response.output_item.done","sequence_number":8,"output_index":0,"item":{"id":"msg_cloud","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hel","annotations":[]}]}}` + "\n\n"
	responseCompleted := "event: response.completed\n" +
		`data: {"type":"response.completed","sequence_number":4,"response":{"id":"resp_cloud","status":"completed"}}` + "\n\n"
	nativeJSON := `{"model":"test-model","message":{"role":"assistant","content":"Hello"},"done":true}`

	cases := []struct {
		name        string
		path        string
		body        string
		contentType string
		encoding    string
		upstream    string
		wantStatus  int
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
			check:       checkNDJSONError(chatRecord),
		},
		{
			name:        "api chat partial done record",
			path:        "/api/chat",
			body:        `{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`,
			contentType: ndjson,
			upstream:    chatRecord + strings.TrimSuffix(chatDone, "\n"),
			check:       checkNDJSONError(chatRecord),
		},
		{
			name:        "api chat after completion",
			path:        "/api/chat",
			body:        `{"model":"test-model:cloud","messages":[{"role":"user","content":"hi"}]}`,
			contentType: ndjson,
			upstream:    chatRecord + chatDone,
			check:       checkProxyBody(chatRecord + chatDone),
		},
		{
			name:        "api generate",
			path:        "/api/generate",
			body:        `{"model":"test-model:cloud","prompt":"hi"}`,
			contentType: ndjson,
			upstream:    generateRecord,
			check:       checkNDJSONError(generateRecord),
		},
		{
			name:        "api generate after completion",
			path:        "/api/generate",
			body:        `{"model":"test-model:cloud","prompt":"hi"}`,
			contentType: ndjson,
			upstream:    generateRecord + generateDone,
			check:       checkProxyBody(generateRecord + generateDone),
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
			name:        "openai chat completions with bare CR",
			path:        "/v1/chat/completions",
			body:        `{"model":"test-model:cloud","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: sse,
			upstream:    strings.ReplaceAll(openAIChunk, "\n", "\r") + "data: {",
			check:       checkOpenAIError(strings.ReplaceAll(openAIChunk, "\n", "\r")),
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
			name:        "openai responses",
			path:        "/v1/responses",
			body:        `{"model":"test-model:cloud","stream":true,"input":"hi"}`,
			contentType: sse,
			upstream:    responseCreated + responseItemDone + "event: response.output_text.delta\ndata: {\"sequence_number\":9",
			check: checkSSEErrorEvent(responseCreated+responseItemDone, "response.failed", func(t *testing.T, data map[string]any) {
				response, _ := data["response"].(map[string]any)
				errObj, _ := response["error"].(map[string]any)
				if data["type"] != "response.failed" || data["sequence_number"] != float64(9) ||
					response["id"] != "resp_cloud" || response["status"] != "failed" ||
					errObj["code"] != "server_error" || !isCloudReadError(errObj["message"]) {
					t.Fatalf("unexpected failed response: %v", data)
				}
				output, _ := response["output"].([]any)
				if len(output) != 1 {
					t.Fatalf("expected the completed item in the failed response: %v", response)
				}
				item, _ := output[0].(map[string]any)
				if item["id"] != "msg_cloud" {
					t.Errorf("unexpected completed item: %v", item)
				}
			}),
		},
		{
			name:        "openai responses after completion",
			path:        "/v1/responses",
			body:        `{"model":"test-model:cloud","stream":true,"input":"hi"}`,
			contentType: sse,
			upstream:    responseCreated + responseCompleted,
			check:       checkProxyBody(responseCreated + responseCompleted),
		},
		{
			name:        "openai responses before a complete frame",
			path:        "/v1/responses",
			body:        `{"model":"test-model:cloud","stream":true,"input":"hi"}`,
			contentType: sse,
			upstream:    "event: response.created\ndata: {",
			wantStatus:  http.StatusBadGateway,
			check: func(t *testing.T, got string) {
				var data map[string]map[string]any
				if err := json.Unmarshal([]byte(got), &data); err != nil || !isCloudReadError(data["error"]["message"]) {
					t.Fatalf("expected a JSON error response, got %q", got)
				}
			},
		},
		{
			name:        "openai responses after a heartbeat",
			path:        "/v1/responses",
			body:        `{"model":"test-model:cloud","stream":true,"input":"hi"}`,
			contentType: sse,
			upstream:    ": heartbeat\n",
			check: checkSSEErrorEvent(": heartbeat\n", "error", func(t *testing.T, data map[string]any) {
				if data["type"] != "error" || data["sequence_number"] != float64(0) ||
					data["code"] != "server_error" || !isCloudReadError(data["message"]) {
					t.Errorf("unexpected responses error event: %v", data)
				}
			}),
		},
		{
			name:        "non-streaming native response",
			path:        "/api/chat",
			body:        `{"model":"test-model:cloud","stream":false,"messages":[{"role":"user","content":"hi"}]}`,
			contentType: "application/json; charset=utf-8",
			upstream:    nativeJSON,
			check:       checkProxyBody(nativeJSON),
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
			wantStatus := tc.wantStatus
			if wantStatus == 0 {
				wantStatus = http.StatusOK
			}
			if w.Code != wantStatus {
				t.Fatalf("expected status %d, got %d: %s", wantStatus, w.Code, w.Body)
			}
			tc.check(t, w.Body.String())
		})
	}
}

func checkNDJSONError(prefix string) func(*testing.T, string) {
	return func(t *testing.T, got string) {
		t.Helper()
		if !strings.HasPrefix(got, prefix) {
			t.Fatalf("expected upstream output %q to be relayed, got %q", prefix, got)
		}
		scanner := bufio.NewScanner(strings.NewReader(got))
		var records []map[string]any
		for scanner.Scan() {
			var record map[string]any
			if err := json.Unmarshal(scanner.Bytes(), &record); err != nil {
				t.Fatalf("can't decode record %q: %v", scanner.Text(), err)
			}
			records = append(records, record)
		}
		if err := scanner.Err(); err != nil {
			t.Fatal(err)
		}
		if len(records) != 2 || !isCloudReadError(records[1]["error"]) || len(records[1]) != 1 {
			t.Errorf("expected the upstream record followed by a read error, got %v", records)
		}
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
