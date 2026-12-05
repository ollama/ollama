package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

func fillTestToolCall(id, name string) api.ToolCall {
	return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: name}}
}

func TestFillMissingToolNames(t *testing.T) {
	cases := []struct {
		name string
		msgs []api.Message
		want []string // ToolName of each message, in order
	}{
		{
			name: "fills name from matching call id",
			msgs: []api.Message{
				{Role: "user", Content: "weather in Tokyo, and the time?"},
				{Role: "assistant", ToolCalls: []api.ToolCall{
					fillTestToolCall("call_1", "get_weather"),
					fillTestToolCall("call_2", "get_time"),
				}},
				{Role: "tool", Content: "noon", ToolCallID: "call_2"},
				{Role: "tool", Content: "sunny", ToolCallID: "call_1"},
			},
			want: []string{"", "", "get_time", "get_weather"},
		},
		{
			name: "fills name by position when results have no id",
			msgs: []api.Message{
				{Role: "user", Content: "weather in Tokyo, and the time?"},
				{Role: "assistant", ToolCalls: []api.ToolCall{
					fillTestToolCall("call_1", "get_weather"),
					fillTestToolCall("", "get_time"),
				}},
				{Role: "tool", Content: "sunny"},
				{Role: "tool", Content: "noon"},
			},
			want: []string{"", "", "get_weather", "get_time"},
		},
		{
			name: "keeps explicit name",
			msgs: []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("call_1", "get_weather")}},
				{Role: "tool", Content: "sunny", ToolCallID: "call_1", ToolName: "custom"},
				{Role: "tool", Content: "extra", ToolName: "other"},
			},
			want: []string{"", "custom", "other"},
		},
		{
			name: "unknown id is left empty and does not fall back to position",
			msgs: []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("call_1", "get_weather")}},
				{Role: "tool", Content: "sunny", ToolCallID: "call_9"},
			},
			want: []string{"", ""},
		},
		{
			name: "more results than calls leaves the extras empty",
			msgs: []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("", "get_weather")}},
				{Role: "tool", Content: "sunny"},
				{Role: "tool", Content: "unexpected"},
			},
			want: []string{"", "get_weather", ""},
		},
		{
			name: "result without preceding calls is left empty",
			msgs: []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("", "get_weather")}},
				{Role: "user", Content: "never mind"},
				{Role: "tool", Content: "sunny"},
			},
			want: []string{"", "", ""},
		},
		{
			name: "result before its call is not filled",
			msgs: []api.Message{
				{Role: "tool", Content: "sunny", ToolCallID: "call_1"},
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("call_1", "get_weather")}},
			},
			want: []string{"", ""},
		},
		{
			name: "reused id matches the most recent earlier call",
			msgs: []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("call_1", "get_weather")}},
				{Role: "tool", Content: "sunny", ToolCallID: "call_1"},
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("call_1", "get_time")}},
				{Role: "tool", Content: "noon", ToolCallID: "call_1"},
			},
			want: []string{"", "get_weather", "", "get_time"},
		},
		{
			name: "position restarts at each new set of calls",
			msgs: []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("", "get_weather")}},
				{Role: "tool", Content: "sunny"},
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("", "get_time")}},
				{Role: "tool", Content: "noon"},
			},
			want: []string{"", "get_weather", "", "get_time"},
		},
		{
			name: "non-tool messages are untouched",
			msgs: []api.Message{
				{Role: "assistant", ToolCalls: []api.ToolCall{fillTestToolCall("call_1", "get_weather")}},
				{Role: "user", Content: "hi", ToolCallID: "call_1"},
			},
			want: []string{"", ""},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fillMissingToolNames(tc.msgs)
			got := make([]string, len(tc.msgs))
			for i, m := range tc.msgs {
				got[i] = m.ToolName
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("tool names mismatch (-want +got):\n%s", diff)
			}
		})
	}

	// must not panic on empty input
	fillMissingToolNames(nil)
}

// Native /api/chat requests whose tool results lack tool_name must reach the
// cloud with it filled in; Gemini rejects tool results without a name
// (https://github.com/ollama/ollama/issues/14214).
func TestCloudChatFillsMissingToolName(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())

	var upstreamBody []byte
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"message":{"role":"assistant","content":"ok"},"done":true}`))
	}))
	defer upstream.Close()

	original := cloudProxyBaseURL
	cloudProxyBaseURL = upstream.URL
	t.Cleanup(func() { cloudProxyBaseURL = original })

	s := &Server{}
	router, err := s.GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	local := httptest.NewServer(router)
	defer local.Close()

	cases := []struct {
		name       string
		toolResult string
	}{
		{"with tool_call_id", `{"role": "tool", "content": "sunny", "tool_call_id": "call_1"}`},
		// e.g. LangChain.js and ollama-js, used by n8n, send neither field
		{"without tool_call_id", `{"role": "tool", "content": "sunny"}`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			upstreamBody = nil
			reqBody := `{
				"model": "gemini-3-flash-preview:cloud",
				"stream": false,
				"messages": [
					{"role": "user", "content": "weather in Tokyo?"},
					{"role": "assistant", "content": "", "tool_calls": [
						{"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}
					]},
					` + tc.toolResult + `
				]
			}`
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, local.URL+"/api/chat", bytes.NewBufferString(reqBody))
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Content-Type", "application/json")

			resp, err := local.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			body, _ := io.ReadAll(resp.Body)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("expected status 200, got %d (%s)", resp.StatusCode, body)
			}

			var forwarded api.ChatRequest
			if err := json.Unmarshal(upstreamBody, &forwarded); err != nil {
				t.Fatalf("decode upstream body %q: %v", upstreamBody, err)
			}
			if len(forwarded.Messages) != 3 {
				t.Fatalf("expected 3 forwarded messages, got %d", len(forwarded.Messages))
			}
			if got := forwarded.Messages[2].ToolName; got != "get_weather" {
				t.Errorf("forwarded tool_name = %q, want %q", got, "get_weather")
			}
		})
	}
}
