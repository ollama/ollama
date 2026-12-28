package middleware

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

func parallelSearchCalls(queries ...string) []api.ToolCall {
	calls := make([]api.ToolCall, len(queries))
	for i, query := range queries {
		calls[i] = api.ToolCall{ID: fmt.Sprintf("call_%d", i+1), Function: api.ToolCallFunction{Name: "web_search", Arguments: webSearchTestArgs("query", query)}}
	}
	return calls
}

func TestWebSearchResponsesWriterRunsEveryParallelSearch(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, streaming := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%v", streaming), func(t *testing.T) {
			recorder := httptest.NewRecorder()
			ctx, _ := gin.CreateTestContext(recorder)
			request := openai.ResponsesRequest{Model: "test-model", Stream: &streaming, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
			inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, model: request.Model, stream: streaming, responseID: "resp_test", itemID: "msg_test", request: request}
			if streaming {
				inner.converter = openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request)
			}
			var queries []string
			var followUpMessages []api.Message
			check := func(messages []api.Message) {
				followUpMessages = messages
			}
			writer := &WebSearchResponsesWriter{
				BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
				chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
				search: func(_ context.Context, query string) (*api.WebSearchResponse, error) {
					queries = append(queries, query)
					return &api.WebSearchResponse{Results: []api.WebSearchResult{{Title: "result for " + query, URL: "https://example.com/" + query}}}, nil
				},
				followUpChat: func(_ context.Context, messages []api.Message, _ api.Tools) (api.ChatResponse, error) {
					check(messages)
					return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
				},
				followUpStream: func(_ context.Context, messages []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
					check(messages)
					return yield(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}})
				},
			}

			calls := append(parallelSearchCalls("alpha", "beta"), api.ToolCall{ID: "call_weather", Function: api.ToolCallFunction{Name: "get_weather"}})
			data, _ := json.Marshal(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: calls}})
			if _, err := writer.Write(data); err != nil {
				t.Fatal(err)
			}

			if !reflect.DeepEqual(queries, []string{"alpha", "beta"}) {
				t.Fatalf("searches = %#v, want each query exactly once in order", queries)
			}
			if len(followUpMessages) != 3 || followUpMessages[0].Role != "assistant" || len(followUpMessages[0].ToolCalls) != 2 {
				t.Fatalf("follow-up messages = %#v", followUpMessages)
			}
			for i, want := range []struct{ id, query string }{{"call_1", "alpha"}, {"call_2", "beta"}} {
				if got := followUpMessages[0].ToolCalls[i].ID; got != want.id {
					t.Fatalf("assistant tool call %d = %q, want %q", i, got, want.id)
				}
				if tool := followUpMessages[i+1]; tool.Role != "tool" || tool.ToolCallID != want.id || !strings.Contains(tool.Content, "result for "+want.query) {
					t.Fatalf("tool message %d = %#v", i, tool)
				}
			}
			if body := recorder.Body.String(); strings.Count(body, `"query":"alpha"`) == 0 || strings.Count(body, `"query":"beta"`) == 0 {
				t.Fatalf("output is missing a search call: %s", body)
			}
		})
	}
}

func TestWebSearchResponsesWriterParallelSearchesShareBudget(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	request := openai.ResponsesRequest{Model: "test-model", Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, model: request.Model, responseID: "resp_test", itemID: "msg_test", request: request}
	searches, followUps := 0, 0
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) {
			searches++
			return &api.WebSearchResponse{}, nil
		},
		followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
			followUps++
			return api.ChatResponse{Done: true}, nil
		},
	}

	queries := make([]string, maxWebSearchLoops+1)
	for i := range queries {
		queries[i] = fmt.Sprintf("q%d", i)
	}
	data, _ := json.Marshal(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: parallelSearchCalls(queries...)}})
	_, _ = writer.Write(data)
	if searches != maxWebSearchLoops || followUps != 0 {
		t.Fatalf("searches = %d, follow-ups = %d, want %d and 0", searches, followUps, maxWebSearchLoops)
	}
}

func TestWebSearchAnthropicWriterRunsEveryParallelSearch(t *testing.T) {
	gin.SetMode(gin.TestMode)
	enableCloudForTest(t)

	var queries []string
	searchServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Query string `json:"query"`
		}
		_ = json.NewDecoder(r.Body).Decode(&request)
		queries = append(queries, request.Query)
		_ = json.NewEncoder(w).Encode(anthropic.OllamaWebSearchResponse{Results: []anthropic.OllamaWebSearchResult{{Title: "result for " + request.Query, URL: "https://example.com/" + request.Query}}})
	}))
	defer searchServer.Close()
	original := anthropic.WebSearchEndpoint
	anthropic.WebSearchEndpoint = searchServer.URL
	defer func() { anthropic.WebSearchEndpoint = original }()

	var followUps []api.ChatRequest
	followUpServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request api.ChatRequest
		_ = json.NewDecoder(r.Body).Decode(&request)
		followUps = append(followUps, request)
		_ = json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}})
	}))
	defer followUpServer.Close()
	t.Setenv("OLLAMA_HOST", followUpServer.URL)

	router := gin.New()
	router.Use(AnthropicMessagesMiddleware())
	router.POST("/v1/messages", func(c *gin.Context) {
		data, _ := json.Marshal(api.ChatResponse{Model: "test-model", Done: true, Message: api.Message{Role: "assistant", ToolCalls: parallelSearchCalls("alpha", "beta")}})
		_, _ = c.Writer.Write(data)
	})
	body := `{"model":"test-model:cloud","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"web_search_20250305","name":"web_search"}]}`
	req, _ := http.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp := httptest.NewRecorder()
	router.ServeHTTP(resp, req)

	if !reflect.DeepEqual(queries, []string{"alpha", "beta"}) || len(followUps) != 1 {
		t.Fatalf("searches = %#v, follow-ups = %d, want alpha and beta once with one follow-up", queries, len(followUps))
	}
	messages := followUps[0].Messages
	if len(messages) != 4 || len(messages[1].ToolCalls) != 2 || messages[2].ToolCallID != "call_1" || messages[3].ToolCallID != "call_2" ||
		!strings.Contains(messages[2].Content, "result for alpha") || !strings.Contains(messages[3].Content, "result for beta") {
		t.Fatalf("follow-up messages = %#v", messages)
	}
	var result anthropic.MessagesResponse
	if err := json.Unmarshal(resp.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Content) != 5 || result.Content[0].Type != "server_tool_use" || result.Content[2].Type != "server_tool_use" || result.Content[4].Type != "text" {
		t.Fatalf("content = %+v", result.Content)
	}
}

func TestStreamFollowUpChat(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			t.Fatalf("path = %q", r.URL.Path)
		}
		var request api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Fatal(err)
		}
		if request.Stream == nil || !*request.Stream {
			t.Fatalf("stream = %#v, want true", request.Stream)
		}
		if string(request.Format) != `{"type":"object"}` || request.Think == nil || request.Think.Value != "high" {
			t.Fatalf("follow-up controls were not preserved: format=%s think=%#v", request.Format, request.Think)
		}
		encoder := json.NewEncoder(w)
		if err := encoder.Encode(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "one"}}); err != nil {
			t.Fatal(err)
		}
		if err := encoder.Encode(api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "two"}}); err != nil {
			t.Fatal(err)
		}
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)

	var chunks []string
	base := api.ChatRequest{Model: "test-model", Format: json.RawMessage(`{"type":"object"}`), Think: &api.ThinkValue{Value: "high"}}
	if err := streamFollowUpChat(context.Background(), base, nil, nil, func(response api.ChatResponse) error {
		chunks = append(chunks, response.Message.Content)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(chunks) != 2 || chunks[0] != "one" || chunks[1] != "two" {
		t.Fatalf("chunks = %#v", chunks)
	}
}

func TestFindWebSearchToolCalls(t *testing.T) {
	calls := []api.ToolCall{
		{ID: "client_1", Function: api.ToolCallFunction{Name: "get_weather"}},
		{ID: "search_1", Function: api.ToolCallFunction{Name: "web_search"}},
		{ID: "search_2", Function: api.ToolCallFunction{Name: "web_search"}},
	}

	got, mixed := findWebSearchToolCalls(calls)
	if !mixed || len(got) != 2 || got[0].ID != "search_1" || got[1].ID != "search_2" {
		t.Fatalf("calls = %#v, mixed = %v", got, mixed)
	}
}

func TestExtractQueryFromToolCall(t *testing.T) {
	tests := []struct {
		name string
		args api.ToolCallFunctionArguments
		want string
	}{
		{name: "valid", args: webSearchTestArgs("query", "test search"), want: "test search"},
		{name: "missing"},
		{name: "wrong key", args: webSearchTestArgs("other", "value")},
		{name: "wrong type", args: webSearchTestArgs("query", 42)},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			call := api.ToolCall{Function: api.ToolCallFunction{Name: "web_search", Arguments: test.args}}
			if got := extractQueryFromToolCall(&call); got != test.want {
				t.Fatalf("query = %q, want %q", got, test.want)
			}
		})
	}
}

func webSearchTestArgs(key string, value any) api.ToolCallFunctionArguments {
	args := api.NewToolCallFunctionArguments()
	args.Set(key, value)
	return args
}

func TestBuildWebSearchAssistantMessage(t *testing.T) {
	call := api.ToolCall{ID: "search_1", Function: api.ToolCallFunction{Name: "web_search"}}
	response := api.ChatResponse{Message: api.Message{Content: "searching", Thinking: "need current data"}}

	message := buildWebSearchAssistantMessage(response, []api.ToolCall{call})
	if message.Role != "assistant" || message.Content != response.Message.Content || message.Thinking != response.Message.Thinking || len(message.ToolCalls) != 1 || message.ToolCalls[0].ID != call.ID {
		t.Fatalf("message = %#v", message)
	}
}

func TestDoFollowUpChatPreservesHTTPErrorTypes(t *testing.T) {
	tests := []struct {
		name   string
		status int
		body   string
		check  func(*testing.T, error)
	}{
		{
			name:   "authorization",
			status: http.StatusUnauthorized,
			body:   `{"error":"unauthorized","signin_url":"https://ollama.com/signin/followup"}`,
			check: func(t *testing.T, err error) {
				var authorizationError api.AuthorizationError
				if !errors.As(err, &authorizationError) || authorizationError.SigninURL != "https://ollama.com/signin/followup" {
					t.Fatalf("error = %#v, want AuthorizationError with sign-in URL", err)
				}
			},
		},
		{
			name:   "rate limit",
			status: http.StatusTooManyRequests,
			body:   `{"error":"slow down"}`,
			check: func(t *testing.T, err error) {
				var statusError api.StatusError
				if !errors.As(err, &statusError) || statusError.StatusCode != http.StatusTooManyRequests {
					t.Fatalf("error = %#v, want 429 StatusError", err)
				}
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(test.status)
				_, _ = w.Write([]byte(test.body))
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)

			_, err := doFollowUpChat(context.Background(), api.ChatRequest{Model: "test-model"}, nil, nil)
			if err == nil {
				t.Fatal("expected error")
			}
			test.check(t, err)
		})
	}
}
