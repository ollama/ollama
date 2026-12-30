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
	"sync/atomic"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

func TestWebSearchResponsesWriterNonStreaming(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	request := openai.ResponsesRequest{
		Model: "test-model",
		Tools: []openai.ResponsesTool{{Type: "web_search"}},
	}
	inner := &ResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer},
		model:      request.Model,
		responseID: "resp_test",
		itemID:     "msg_test",
		request:    request,
	}
	followUps := 0
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer},
		inner:      inner,
		req:        request,
		chat:       &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(_ context.Context, query string) (*api.WebSearchResponse, error) {
			if query != "ollama news" {
				t.Fatalf("search query = %q", query)
			}
			return &api.WebSearchResponse{Results: []api.WebSearchResult{{Title: "Ollama", URL: "https://ollama.com/news", Content: "news"}}}, nil
		},
		followUpChat: func(_ context.Context, messages []api.Message, _ api.Tools) (api.ChatResponse, error) {
			followUps++
			if len(messages) != 2 || messages[1].Role != "tool" {
				t.Fatalf("follow-up messages = %#v", messages)
			}
			if strings.Contains(messages[1].Content, "Cite") || !strings.Contains(messages[1].Content, "URL: https://ollama.com/news") {
				t.Fatalf("unexpected search result content: %q", messages[1].Content)
			}
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "Read [Ollama](https://ollama.com/news)."}, Metrics: api.Metrics{PromptEvalCount: 7, PromptEvalCachedCount: testIntPtr(3), EvalCount: 3}}, nil
		},
	}

	initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "ollama news"})}}}}, Metrics: api.Metrics{PromptEvalCount: 5, PromptEvalCachedCount: testIntPtr(2), EvalCount: 2}}
	data, err := json.Marshal(initial)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}
	if followUps != 1 {
		t.Fatalf("follow-up calls = %d", followUps)
	}

	var response openai.ResponsesResponse
	if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode response: %v: %s", err, recorder.Body.String())
	}
	if len(response.Output) != 2 || response.Output[0].Type != "web_search_call" || response.Output[1].Type != "message" {
		t.Fatalf("output = %#v", response.Output)
	}
	if response.Output[0].Action == nil || response.Output[0].Action.Query != "ollama news" {
		t.Fatalf("search action = %#v", response.Output[0].Action)
	}
	if response.Usage == nil || response.Usage.InputTokens != 7 || response.Usage.OutputTokens != 5 {
		t.Fatalf("usage = %#v", response.Usage)
	}
	if response.Usage.InputTokensDetails.CachedTokens != 2 {
		t.Fatalf("cached input tokens = %d, want 2", response.Usage.InputTokensDetails.CachedTokens)
	}
	if len(response.Output[1].Content[0].Annotations) != 0 {
		t.Fatalf("annotations = %#v, want none", response.Output[1].Content[0].Annotations)
	}
}

func TestWebSearchResponsesWriterRunsMultipleSearchCallsInOneTurn(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, tc := range []struct {
		name   string
		stream bool
		count  int
	}{
		{name: "non-streaming", count: 2},
		{name: "streaming split chunks", stream: true, count: 2},
		{name: "streaming over search limit", stream: true, count: maxWebSearchLoops + 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls []api.ToolCall
			for i := range tc.count {
				query := fmt.Sprintf("query %d", i+1)
				calls = append(calls, api.ToolCall{
					ID: fmt.Sprintf("call_%d", i+1),
					Function: api.ToolCallFunction{
						Name:      "web_search",
						Arguments: testArgs(map[string]any{"query": query}),
					},
				})
			}
			wantCalls := calls[:min(len(calls), maxWebSearchLoops)]
			queries := []string{}
			followUps := 0
			router := gin.New()
			router.POST("/v1/responses", ResponsesMiddleware(), func(c *gin.Context) {
				writer := c.Writer.(*WebSearchResponsesWriter)
				writer.search = func(_ context.Context, query string) (*api.WebSearchResponse, error) {
					queries = append(queries, query)
					return &api.WebSearchResponse{Results: []api.WebSearchResult{{Title: query}}}, nil
				}
				writer.followUpChat = func(_ context.Context, messages []api.Message, tools api.Tools) (api.ChatResponse, error) {
					followUps++
					if len(messages) != 2+len(wantCalls) {
						t.Fatalf("follow-up messages = %d, want %d", len(messages), 2+len(wantCalls))
					}
					assistant := messages[1]
					if assistant.Role != "assistant" || len(assistant.ToolCalls) != len(wantCalls) {
						t.Fatalf("assistant message does not contain all searches: %#v", assistant)
					}
					for i, call := range wantCalls {
						result := messages[i+2]
						if assistant.ToolCalls[i].ID != call.ID || result.Role != "tool" || result.ToolCallID != call.ID ||
							!strings.Contains(result.Content, extractQueryFromToolCall(&call)) {
							t.Fatalf("tool result %d does not match %q: %#v", i, call.ID, result)
						}
					}
					if len(wantCalls) == maxWebSearchLoops && len(tools) != 0 {
						t.Fatalf("follow-up tools = %#v, want web_search disabled at the limit", tools)
					}
					return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
				}

				if tc.stream {
					for _, call := range calls {
						if err := json.NewEncoder(c.Writer).Encode(api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{call}}}); err != nil {
							t.Fatal(err)
						}
					}
					if len(queries) != 0 {
						t.Fatalf("searched before the terminal chunk: %q", queries)
					}
					calls = nil
				}
				if err := json.NewEncoder(c.Writer).Encode(api.ChatResponse{Done: true, Message: api.Message{ToolCalls: calls}}); err != nil {
					t.Fatal(err)
				}
			})
			body := fmt.Sprintf(`{"model":"test-model","stream":%t,"input":"search","tools":[{"type":"web_search"}]}`, tc.stream)
			req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			recorder := httptest.NewRecorder()
			router.ServeHTTP(recorder, req)
			if recorder.Code != http.StatusOK || followUps != 1 || len(queries) != len(wantCalls) {
				t.Fatalf("status=%d follow-ups=%d queries=%q body=%s", recorder.Code, followUps, queries, recorder.Body)
			}

			var response openai.ResponsesResponse
			if tc.stream {
				for _, block := range strings.Split(recorder.Body.String(), "\n\n") {
					if data, ok := strings.CutPrefix(block, "event: response.completed\ndata: "); ok {
						var event struct {
							Response openai.ResponsesResponse `json:"response"`
						}
						if err := json.Unmarshal([]byte(data), &event); err != nil {
							t.Fatal(err)
						}
						response = event.Response
					}
				}
			} else if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			if response.Status != "completed" || len(response.Output) != len(wantCalls)+1 {
				t.Fatalf("unexpected response: %s", recorder.Body)
			}
			for i, call := range wantCalls {
				wantQuery := extractQueryFromToolCall(&call)
				item := response.Output[i]
				if queries[i] != wantQuery || item.Type != "web_search_call" || item.Action == nil || item.Action.Query != wantQuery {
					t.Fatalf("search %d = %q, output = %#v, want %q", i, queries[i], item, wantQuery)
				}
			}
			if response.Output[len(wantCalls)].Type != "message" {
				t.Fatalf("follow-up answer missing from response: %s", recorder.Body)
			}
		})
	}
}

func TestWebSearchResponsesWriterStreamingNoSearchStreamsImmediately(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request}

	chunk, _ := json.Marshal(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "hello"}})
	if _, err := writer.Write(chunk); err != nil {
		t.Fatal(err)
	}
	if body := recorder.Body.String(); !strings.Contains(body, "response.output_text.delta") || !strings.Contains(body, "hello") {
		t.Fatalf("content was not streamed immediately: %s", body)
	} else if strings.Contains(body, "response.completed") {
		t.Fatalf("response completed before terminal chunk: %s", body)
	}

	done, _ := json.Marshal(api.ChatResponse{Done: true})
	if _, err := writer.Write(done); err != nil {
		t.Fatal(err)
	}
	if body := recorder.Body.String(); !strings.Contains(body, "response.completed") || !strings.Contains(body, "hello") {
		t.Fatalf("missing completed event: %s", recorder.Body.String())
	}
}

func TestWebSearchResponsesWriterNonStreamingAuthorizationError(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	request := openai.ResponsesRequest{Model: "test-model", Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, model: request.Model, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request}

	writer.WriteHeader(http.StatusUnauthorized)
	data := []byte(`{"error":"sign in required","signin_url":"https://ollama.com/signin"}`)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}
	if recorder.Code != http.StatusUnauthorized {
		t.Fatalf("status = %d, want %d", recorder.Code, http.StatusUnauthorized)
	}
	assertResponsesAuthenticationError(t, recorder.Body.String(), false, "https://ollama.com/signin")
}

func TestWebSearchResponsesWriterStreamingAuthorizationError(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model:cloud", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request}

	writer.WriteHeader(http.StatusUnauthorized)
	data := []byte(`{"error":"sign in required","signin_url":"https://ollama.com/signin"}`)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}
	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", recorder.Code, http.StatusOK)
	}
	assertResponsesAuthenticationError(t, recorder.Body.String(), true, "https://ollama.com/signin")
}

func TestWebSearchResponsesWriterStreamingRateLimitError(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request}

	if err := writer.writeWebSearchError(api.StatusError{StatusCode: http.StatusTooManyRequests, ErrorMessage: "slow down"}, api.Metrics{}); err != nil {
		t.Fatal(err)
	}
	if recorder.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", recorder.Code, http.StatusOK)
	}
	body := recorder.Body.String()
	if !strings.Contains(body, "response.failed") || !strings.Contains(body, "rate_limit_exceeded") {
		t.Fatalf("unexpected rate-limit response: %s", body)
	}
	if !strings.Contains(recorder.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("content type = %q", recorder.Header().Get("Content-Type"))
	}
}

func TestResponsesMiddlewareWebSearchStatusOnlyResponse(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	router := gin.New()
	router.POST("/v1/responses", ResponsesMiddleware(), func(c *gin.Context) {
		c.AbortWithStatus(http.StatusServiceUnavailable)
	})

	request := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{
		"model":"test-model",
		"input":"hello",
		"tools":[{"type":"web_search"}]
	}`))
	request.Header.Set("Content-Type", "application/json")
	router.ServeHTTP(recorder, request)

	if recorder.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want %d", recorder.Code, http.StatusServiceUnavailable)
	}
}

func TestWebSearchResponsesWriterPreservesFollowUpErrors(t *testing.T) {
	tests := []struct {
		name       string
		status     int
		body       string
		wantInBody string
	}{
		{name: "authorization", status: http.StatusUnauthorized, body: `{"error":"sign in required","signin_url":"https://ollama.com/signin/followup"}`, wantInBody: "https://ollama.com/signin/followup"},
		{name: "rate limit", status: http.StatusTooManyRequests, body: `{"error":"slow down"}`, wantInBody: "slow down"},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
				if request.URL.Path != "/api/chat" {
					t.Errorf("follow-up path = %q", request.URL.Path)
				}
				w.WriteHeader(test.status)
				_, _ = w.Write([]byte(test.body))
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)

			gin.SetMode(gin.TestMode)
			recorder := httptest.NewRecorder()
			ctx, _ := gin.CreateTestContext(recorder)
			request := openai.ResponsesRequest{Model: "test-model:cloud", Tools: []openai.ResponsesTool{{Type: "web_search"}}}
			inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, model: request.Model, responseID: "resp_test", itemID: "msg_test", request: request}
			writer := &WebSearchResponsesWriter{
				BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
				chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
				search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
			}

			initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}}
			data, _ := json.Marshal(initial)
			if _, err := writer.Write(data); err != nil {
				t.Fatal(err)
			}
			if recorder.Code != test.status || !strings.Contains(recorder.Body.String(), test.wantInBody) {
				t.Fatalf("response status=%d body=%s", recorder.Code, recorder.Body.String())
			}
			if test.status == http.StatusUnauthorized {
				assertResponsesAuthenticationError(t, recorder.Body.String(), false, test.wantInBody)
			}
		})
	}
}

func TestWebSearchResponsesWriterStreamingHidesInternalFunction(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) {
			body := recorder.Body.String()
			if !strings.Contains(body, "response.web_search_call.searching") || strings.Contains(body, "response.web_search_call.completed") {
				t.Fatalf("search lifecycle before execution = %s", body)
			}
			return &api.WebSearchResponse{}, nil
		},
		followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
			body := recorder.Body.String()
			if !strings.Contains(body, "response.web_search_call.completed") || strings.Contains(body, "response.completed") {
				t.Fatalf("search lifecycle before follow-up = %s", body)
			}
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
		},
	}
	initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}}
	data, _ := json.Marshal(initial)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}
	body := recorder.Body.String()
	if !strings.Contains(body, "response.web_search_call.completed") {
		t.Fatalf("missing completed web search event: %s", body)
	}
	if strings.Contains(body, "response.function_call_arguments") || strings.Contains(body, `"type":"function_call"`) {
		t.Fatalf("internal function call leaked: %s", body)
	}
}

func TestWebSearchResponsesWriterOutputLimit(t *testing.T) {
	gin.SetMode(gin.TestMode)
	call := api.ToolCall{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}}
	message := api.Message{ToolCalls: []api.ToolCall{call}}
	partial := api.Message{Content: "Checking", ToolCalls: []api.ToolCall{call}}
	for _, tt := range []struct {
		name         string
		stream       bool
		chunks       []api.ChatResponse
		wantSearches int
	}{
		{name: "initial", stream: true, chunks: []api.ChatResponse{{Message: partial}, {Done: true, DoneReason: "length"}}},
		{name: "follow-up", chunks: []api.ChatResponse{{Message: message, Done: true}}, wantSearches: 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			ctx, _ := gin.CreateTestContext(recorder)
			base := BaseWriter{ResponseWriter: ctx.Writer}
			converter := openai.NewResponsesStreamConverter("resp_test", "msg_test", "m", openai.ResponsesRequest{})
			searches := 0
			writer := &WebSearchResponsesWriter{
				BaseWriter: base,
				inner:      &ResponsesWriter{BaseWriter: base, stream: tt.stream, converter: converter},
				chat:       &api.ChatRequest{},
				search: func(context.Context, string) (*api.WebSearchResponse, error) {
					searches++
					return &api.WebSearchResponse{}, nil
				},
				followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
					return api.ChatResponse{Message: partial, Done: true, DoneReason: "length"}, nil
				},
			}
			for _, chunk := range tt.chunks {
				if err := json.NewEncoder(writer).Encode(chunk); err != nil {
					t.Fatal(err)
				}
			}
			body := recorder.Body.String()
			if searches != tt.wantSearches {
				t.Fatalf("searches = %d, want %d", searches, tt.wantSearches)
			}
			if strings.Contains(body, `"type":"function_call"`) || !strings.Contains(body, partial.Content) || !strings.Contains(body, `"reason":"max_output_tokens"`) {
				t.Fatalf("unexpected response: %s", body)
			}
		})
	}
}

func TestResponsesMiddlewareWebSearchOutputBudget(t *testing.T) {
	gin.SetMode(gin.TestMode)
	search := func(tokens int) api.ChatResponse {
		call := api.ToolCall{Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}}
		return api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{call}}, Done: true, DoneReason: "stop", Metrics: api.Metrics{EvalCount: tokens}}
	}
	type followUp struct{ limit, used int }
	// The initial request uses 30 tokens, leaving 70 for the first follow-up.
	twoSearches := []followUp{{70, 40}, {30, 30}}
	for _, tt := range []struct {
		name   string
		stream bool
		limit  int
		want   []followUp
	}{
		{name: "exhausted before first search", limit: 30},
		{name: "two searches", limit: 100, want: twoSearches},
		{name: "two searches streaming", stream: true, limit: 100, want: twoSearches},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var followUps atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct{ Options api.Options }
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					t.Error(err)
					return
				}
				i := int(followUps.Add(1)) - 1
				if i >= len(tt.want) {
					t.Error("unexpected follow-up after exhausting max_output_tokens")
					return
				}
				if want := tt.want[i].limit; req.Options.NumPredict != want {
					t.Errorf("follow-up %d: num_predict = %d, want %d", i+1, req.Options.NumPredict, want)
				}
				if err := json.NewEncoder(w).Encode(search(tt.want[i].used)); err != nil {
					t.Error(err)
				}
			}))
			defer server.Close()
			t.Setenv("OLLAMA_HOST", server.URL)

			searches := 0
			router := gin.New()
			router.POST("/v1/responses", ResponsesMiddleware(), func(c *gin.Context) {
				writer := c.Writer.(*WebSearchResponsesWriter)
				writer.search = func(context.Context, string) (*api.WebSearchResponse, error) {
					searches++
					return &api.WebSearchResponse{}, nil
				}
				if err := json.NewEncoder(c.Writer).Encode(search(30)); err != nil {
					t.Fatal(err)
				}
			})
			body := fmt.Sprintf(`{"model":"m","input":"weather","tools":[{"type":"web_search"}],"stream":%t,"max_output_tokens":%d}`, tt.stream, tt.limit)
			recorder := httptest.NewRecorder()
			router.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)))
			if searches != len(tt.want) || int(followUps.Load()) != len(tt.want) {
				t.Fatalf("searches = %d, follow-ups = %d, want %d each", searches, followUps.Load(), len(tt.want))
			}
			output := recorder.Body.String()
			if !strings.Contains(output, `"reason":"max_output_tokens"`) || !strings.Contains(output, fmt.Sprintf(`"output_tokens":%d`, tt.limit)) {
				t.Fatalf("unexpected response: %s", output)
			}
		})
	}
}

func TestWebSearchResponsesWriterStreamingToolCallBeforeDoneChunk(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
		},
	}
	toolChunk := api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}}
	data, _ := json.Marshal(toolChunk)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}
	if recorder.Body.Len() != 0 {
		t.Fatalf("tool chunk leaked before done: %s", recorder.Body.String())
	}
	done, _ := json.Marshal(api.ChatResponse{Done: true, Metrics: api.Metrics{PromptEvalCount: 9, EvalCount: 4}})
	if _, err := writer.Write(done); err != nil {
		t.Fatal(err)
	}
	body := recorder.Body.String()
	if !strings.Contains(body, "response.web_search_call.completed") || strings.Contains(body, "response.function_call_arguments") {
		t.Fatalf("unexpected response stream: %s", body)
	}
}

func TestWebSearchResponsesWriterStreamingPreservesContentBeforeToolCall(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
		},
	}

	content, _ := json.Marshal(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "I will search."}})
	if _, err := writer.Write(content); err != nil {
		t.Fatal(err)
	}
	if body := recorder.Body.String(); !strings.Contains(body, "response.output_text.delta") || !strings.Contains(body, "I will search.") {
		t.Fatalf("pre-search content was not streamed immediately: %s", body)
	} else if strings.Contains(body, "response.web_search_call.in_progress") {
		t.Fatalf("search started before its tool call: %s", body)
	}

	toolChunk, _ := json.Marshal(api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}})
	if _, err := writer.Write(toolChunk); err != nil {
		t.Fatal(err)
	}
	done, _ := json.Marshal(api.ChatResponse{Done: true})
	if _, err := writer.Write(done); err != nil {
		t.Fatal(err)
	}

	body := recorder.Body.String()
	// Pre-search content must be emitted as a completed message item before
	// the web_search_call events, and the private function must not leak.
	if !strings.Contains(body, "I will search.") {
		t.Fatalf("pre-search content was discarded: %s", body)
	}
	if !strings.Contains(body, "response.web_search_call.completed") {
		t.Fatalf("missing web search completed event: %s", body)
	}
	if strings.Contains(body, "response.function_call_arguments") {
		t.Fatalf("private web_search function leaked: %s", body)
	}
	if strings.Count(body, "event: response.output_text.delta") != 2 {
		t.Fatalf("unexpected output delta count; pre-search content may have been replayed: %s", body)
	}
}

func TestWebSearchResponsesWriterStreamingPreservesThinkingBeforeToolCall(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpChat: func(_ context.Context, messages []api.Message, _ api.Tools) (api.ChatResponse, error) {
			assistant := messages[len(messages)-2]
			if assistant.Thinking != "I should search first." {
				t.Fatalf("follow-up thinking = %q", assistant.Thinking)
			}
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
		},
	}

	thinking, _ := json.Marshal(api.ChatResponse{Message: api.Message{Role: "assistant", Thinking: "I should search first."}})
	if _, err := writer.Write(thinking); err != nil {
		t.Fatal(err)
	}
	if body := recorder.Body.String(); !strings.Contains(body, "response.reasoning_summary_text.delta") || !strings.Contains(body, "I should search first.") {
		t.Fatalf("pre-search reasoning was not streamed immediately: %s", body)
	} else if strings.Contains(body, "response.web_search_call.in_progress") {
		t.Fatalf("search started before its tool call: %s", body)
	}
	toolChunk, _ := json.Marshal(api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}})
	if _, err := writer.Write(toolChunk); err != nil {
		t.Fatal(err)
	}
	done, _ := json.Marshal(api.ChatResponse{Done: true})
	if _, err := writer.Write(done); err != nil {
		t.Fatal(err)
	}

	body := recorder.Body.String()
	reasoningDelta := strings.Index(body, "response.reasoning_summary_text.delta")
	reasoningDone := strings.Index(body, "response.reasoning_summary_text.done")
	searchStarted := strings.Index(body, "response.web_search_call.in_progress")
	if reasoningDelta < 0 || reasoningDone < reasoningDelta || searchStarted < reasoningDone {
		t.Fatalf("reasoning/search lifecycle is out of order: %s", body)
	}
}

func TestWebSearchResponsesWriterStreamingContentAndToolCallInSameChunk(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
		},
	}

	chunk, _ := json.Marshal(api.ChatResponse{Message: api.Message{
		Role:    "assistant",
		Content: "Let me check.",
		ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{
			Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"}),
		}}},
	}})
	if _, err := writer.Write(chunk); err != nil {
		t.Fatal(err)
	}
	if body := recorder.Body.String(); !strings.Contains(body, "Let me check.") || strings.Contains(body, "response.function_call_arguments") {
		t.Fatalf("same-chunk content was not streamed safely: %s", body)
	}

	done, _ := json.Marshal(api.ChatResponse{Done: true})
	if _, err := writer.Write(done); err != nil {
		t.Fatal(err)
	}
	body := recorder.Body.String()
	if !strings.Contains(body, "response.web_search_call.completed") || strings.Count(body, "event: response.output_text.delta") != 2 {
		t.Fatalf("unexpected response stream: %s", body)
	}
}

func TestWebSearchResponsesWriterStreamsFollowUpAsProduced(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpStream: func(_ context.Context, _ []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
			if err := yield(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "streamed "}}); err != nil {
				return err
			}
			if body := recorder.Body.String(); !strings.Contains(body, `"delta":"streamed "`) || strings.Contains(body, "response.completed") {
				t.Fatalf("first follow-up chunk was not flushed immediately: %s", body)
			}
			if err := yield(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "answer"}}); err != nil {
				return err
			}
			return yield(api.ChatResponse{Done: true, Metrics: api.Metrics{PromptEvalCount: 7, EvalCount: 3}})
		},
	}

	initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}, Metrics: api.Metrics{PromptEvalCount: 5, EvalCount: 2}}
	data, _ := json.Marshal(initial)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}

	body := recorder.Body.String()
	searchDone := strings.Index(body, "response.web_search_call.completed")
	firstDelta := strings.Index(body, `"delta":"streamed "`)
	secondDelta := strings.Index(body, `"delta":"answer"`)
	completed := strings.Index(body, "response.completed")
	if searchDone < 0 || firstDelta < searchDone || secondDelta < firstDelta || completed < secondDelta {
		t.Fatalf("follow-up stream lifecycle is out of order: %s", body)
	}
	output := completedResponseOutput(t, body)
	if len(output) != 2 || output[0]["type"] != "web_search_call" || output[1]["type"] != "message" {
		t.Fatalf("terminal output = %#v", output)
	}
	content := output[1]["content"].([]any)[0].(map[string]any)
	if content["text"] != "streamed answer" {
		t.Fatalf("final text = %#v", content["text"])
	}
}

func TestWebSearchResponsesWriterStreamsFollowUpBeforeSecondSearch(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	searches := 0
	followUps := 0
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(_ context.Context, query string) (*api.WebSearchResponse, error) {
			searches++
			if query != []string{"first", "second"}[searches-1] {
				t.Fatalf("search %d query = %q", searches, query)
			}
			return &api.WebSearchResponse{}, nil
		},
		followUpStream: func(_ context.Context, messages []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
			followUps++
			if followUps == 1 {
				if err := yield(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "Need another search."}}); err != nil {
					return err
				}
				if !strings.Contains(recorder.Body.String(), `"delta":"Need another search."`) {
					t.Fatalf("intermediate content was not streamed: %s", recorder.Body.String())
				}
				if err := yield(api.ChatResponse{Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "call_2", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "second"})}}}}}); err != nil {
					return err
				}
				return yield(api.ChatResponse{Done: true, Metrics: api.Metrics{PromptEvalCount: 3, EvalCount: 4}})
			}

			assistant := messages[len(messages)-2]
			if assistant.Content != "Need another search." || len(assistant.ToolCalls) != 1 || assistant.ToolCalls[0].Function.Name != "web_search" {
				t.Fatalf("second-search assistant context = %#v", assistant)
			}
			if err := yield(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "Final "}}); err != nil {
				return err
			}
			if err := yield(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "answer."}}); err != nil {
				return err
			}
			return yield(api.ChatResponse{Done: true, Metrics: api.Metrics{PromptEvalCount: 5, EvalCount: 6}})
		},
	}

	initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "first"})}}}}, Metrics: api.Metrics{PromptEvalCount: 1, EvalCount: 2}}
	data, _ := json.Marshal(initial)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}
	if searches != 2 || followUps != 2 {
		t.Fatalf("searches=%d follow-ups=%d, want 2 each", searches, followUps)
	}

	body := recorder.Body.String()
	firstSearchDone := strings.Index(body, "response.web_search_call.completed")
	intermediate := strings.Index(body, `"delta":"Need another search."`)
	secondSearch := strings.Index(body, `"query":"second"`)
	finalDelta := strings.Index(body, `"delta":"Final "`)
	completed := strings.Index(body, "response.completed")
	if firstSearchDone < 0 || intermediate < firstSearchDone || secondSearch < intermediate || finalDelta < secondSearch || completed < finalDelta {
		t.Fatalf("repeated search lifecycle is out of order: %s", body)
	}
	if strings.Count(body, "event: response.web_search_call.completed") != 2 || strings.Contains(body, "response.function_call_arguments") {
		t.Fatalf("unexpected search events: %s", body)
	}
	output := completedResponseOutput(t, body)
	wantTypes := []string{"web_search_call", "message", "web_search_call", "message"}
	if len(output) != len(wantTypes) {
		t.Fatalf("terminal output = %#v", output)
	}
	for i, want := range wantTypes {
		if output[i]["type"] != want {
			t.Fatalf("output[%d] type = %v, want %s: %#v", i, output[i]["type"], want, output)
		}
	}
}

func TestResponsesMiddlewareWebSearchReasoningBeforeClientTools(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, tt := range []struct {
		name        string
		afterSearch bool
	}{
		{name: "search available but unused"},
		{name: "client tools after search", afterSearch: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			chunks := []api.ChatResponse{
				{Message: api.Message{Thinking: "Check both cities."}},
				{Message: api.Message{ToolCalls: []api.ToolCall{
					{ID: "call_paris", Function: api.ToolCallFunction{Name: "get_weather", Arguments: testArgs(map[string]any{"city": "Paris"})}},
					{ID: "call_london", Function: api.ToolCallFunction{Name: "get_weather", Arguments: testArgs(map[string]any{"city": "London"})}},
				}}},
				{Done: true},
			}
			router := gin.New()
			router.POST("/v1/responses", ResponsesMiddleware(), func(c *gin.Context) {
				writer := c.Writer.(*WebSearchResponsesWriter)
				writer.search = func(context.Context, string) (*api.WebSearchResponse, error) {
					return &api.WebSearchResponse{}, nil
				}
				writer.followUpStream = func(_ context.Context, _ []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
					for _, chunk := range chunks {
						if err := yield(chunk); err != nil {
							return err
						}
					}
					return nil
				}
				initial := chunks
				if tt.afterSearch {
					initial = []api.ChatResponse{{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{
						{ID: "call_search", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}},
					}}}}
				}
				for _, chunk := range initial {
					if err := json.NewEncoder(c.Writer).Encode(chunk); err != nil {
						t.Fatal(err)
					}
				}
			})
			request := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{
				"model":"test-model", "stream":true, "input":"Check the weather in both cities.",
				"tools":[{"type":"web_search"},{"type":"function","name":"get_weather","parameters":{"type":"object"}}]
			}`))
			request.Header.Set("Content-Type", "application/json")
			recorder := httptest.NewRecorder()
			router.ServeHTTP(recorder, request)
			if recorder.Code != http.StatusOK {
				t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
			}
			var gotTypes []string
			for _, block := range strings.Split(recorder.Body.String(), "\n\n") {
				if !strings.HasPrefix(block, "event: response.output_item.done\n") {
					continue
				}
				_, data, _ := strings.Cut(block, "\ndata: ")
				var event map[string]any
				if err := json.Unmarshal([]byte(data), &event); err != nil {
					t.Fatal(err)
				}
				gotTypes = append(gotTypes, event["item"].(map[string]any)["type"].(string))
			}
			wantTypes := []string{"reasoning", "function_call", "function_call"}
			if tt.afterSearch {
				wantTypes = append([]string{"web_search_call"}, wantTypes...)
			}
			if !reflect.DeepEqual(gotTypes, wantTypes) {
				t.Errorf("completed item order = %v, want %v", gotTypes, wantTypes)
			}
		})
	}
}

func TestResponsesMiddlewareWebSearchUsageReportsFinalPrompt(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			// Every follow-up re-sends the full conversation, so each prompt
			// already includes the previous one. Summing them would report
			// roughly three times the real context size.
			legs := []api.Metrics{
				{PromptEvalCount: 370_000, PromptEvalCachedCount: testIntPtr(0), EvalCount: 30},
				{PromptEvalCount: 370_500, PromptEvalCachedCount: testIntPtr(370_000), EvalCount: 40},
				{PromptEvalCount: 371_000, PromptEvalCachedCount: testIntPtr(370_500), EvalCount: 200},
			}
			searchCall := func(id, query string) []api.ToolCall {
				return []api.ToolCall{{ID: id, Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": query})}}}
			}
			searches, followUps := 0, 0
			router := gin.New()
			router.POST("/v1/responses", ResponsesMiddleware(), func(c *gin.Context) {
				writer := c.Writer.(*WebSearchResponsesWriter)
				writer.search = func(context.Context, string) (*api.WebSearchResponse, error) {
					searches++
					return &api.WebSearchResponse{Results: []api.WebSearchResult{{Title: "Result", URL: "https://example.com"}}}, nil
				}
				writer.followUpChat = func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
					followUps++
					if followUps == 1 {
						return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: searchCall("call_2", "second")}, Metrics: legs[1]}, nil
					}
					return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "answer"}, Metrics: legs[2]}, nil
				}
				initial := api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: searchCall("call_1", "first")}, Metrics: legs[0]}
				if err := json.NewEncoder(c.Writer).Encode(initial); err != nil {
					t.Fatal(err)
				}
			})
			body := fmt.Sprintf(`{"model":"test-model","stream":%t,"input":"search twice","tools":[{"type":"web_search"}]}`, stream)
			request := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
			request.Header.Set("Content-Type", "application/json")
			recorder := httptest.NewRecorder()
			router.ServeHTTP(recorder, request)
			if recorder.Code != http.StatusOK {
				t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
			}
			if searches != 2 || followUps != 2 {
				t.Fatalf("searches=%d follow-ups=%d, want 2 each", searches, followUps)
			}

			var response openai.ResponsesResponse
			if stream {
				for _, block := range strings.Split(recorder.Body.String(), "\n\n") {
					if data, ok := strings.CutPrefix(block, "event: response.completed\ndata: "); ok {
						var event struct {
							Response openai.ResponsesResponse `json:"response"`
						}
						if err := json.Unmarshal([]byte(data), &event); err != nil {
							t.Fatal(err)
						}
						response = event.Response
					}
				}
			} else if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			if response.Usage == nil {
				t.Fatalf("missing usage: %s", recorder.Body.String())
			}
			want := openai.ResponsesUsage{InputTokens: 371_000, OutputTokens: 270, TotalTokens: 371_270}
			if *response.Usage != want {
				t.Fatalf("usage = %+v, want %+v", *response.Usage, want)
			}
		})
	}
}

func TestWebSearchResponsesWriterStreamingMixedFollowUpDoesNotLatchText(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}, {Type: "function", Name: "get_weather", Description: ptr("weather"), Parameters: map[string]any{"type": "object"}}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpStream: func(_ context.Context, _ []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
			chunks := []api.ChatResponse{
				{Message: api.Message{Role: "assistant", Content: "before"}},
				{Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "call_weather", Function: api.ToolCallFunction{Name: "get_weather", Arguments: testArgs(map[string]any{"city": "SF"})}}}}},
				{Message: api.Message{Role: "assistant", Content: " after"}},
				{Done: true},
			}
			for _, chunk := range chunks {
				if err := yield(chunk); err != nil {
					return err
				}
			}
			return nil
		},
	}

	initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}}
	data, _ := json.Marshal(initial)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}
	body := recorder.Body.String()
	if !strings.Contains(body, `"delta":"before"`) || !strings.Contains(body, `"delta":" after"`) {
		t.Fatalf("follow-up text was dropped: %s", body)
	}
	if strings.Count(body, "event: response.function_call_arguments.delta") != 1 {
		t.Fatalf("function call should be emitted once: %s", body)
	}
	output := completedResponseOutput(t, body)
	wantTypes := []string{"web_search_call", "message", "function_call", "message"}
	if len(output) != len(wantTypes) {
		t.Fatalf("terminal output = %#v", output)
	}
	for i, want := range wantTypes {
		if output[i]["type"] != want {
			t.Fatalf("output[%d] type = %v, want %s: %#v", i, output[i]["type"], want, output)
		}
	}
}

func TestWebSearchResponsesWriterStreamingSplitInitialToolsDoNotLatchFinalText(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}, {Type: "function", Name: "get_weather", Description: ptr("weather"), Parameters: map[string]any{"type": "object"}}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat:   &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpStream: func(_ context.Context, _ []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
			if err := yield(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "final answer"}}); err != nil {
				return err
			}
			return yield(api.ChatResponse{Done: true})
		},
	}

	weather, _ := json.Marshal(api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_weather", Function: api.ToolCallFunction{Name: "get_weather", Arguments: testArgs(map[string]any{"city": "SF"})}}}}})
	search, _ := json.Marshal(api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_search", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}}}}})
	done, _ := json.Marshal(api.ChatResponse{Done: true})
	for _, chunk := range [][]byte{weather, search, done} {
		if _, err := writer.Write(chunk); err != nil {
			t.Fatal(err)
		}
	}
	body := recorder.Body.String()
	if !strings.Contains(body, `"delta":"final answer"`) || strings.Count(body, "event: response.function_call_arguments.delta") != 1 {
		t.Fatalf("split initial tools corrupted stream: %s", body)
	}
	output := completedResponseOutput(t, body)
	wantTypes := []string{"function_call", "web_search_call", "message"}
	if len(output) != len(wantTypes) {
		t.Fatalf("terminal output = %#v", output)
	}
	for i, want := range wantTypes {
		if output[i]["type"] != want {
			t.Fatalf("output[%d] type = %v, want %s: %#v", i, output[i]["type"], want, output)
		}
	}
}

func TestWebSearchResponsesWriterFinalizesAtSearchLimit(t *testing.T) {
	for _, test := range []struct {
		name       string
		stream     bool
		clientTool bool
	}{
		{name: "non-streaming"},
		{name: "streaming", stream: true},
		{name: "non-streaming client tool", clientTool: true},
		{name: "streaming client tool", stream: true, clientTool: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			gin.SetMode(gin.TestMode)
			recorder := httptest.NewRecorder()
			ctx, _ := gin.CreateTestContext(recorder)
			request := openai.ResponsesRequest{Model: "test-model", Stream: &test.stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
			chat := &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}}
			if test.clientTool {
				chat.Tools = append(chat.Tools, api.Tool{Type: "function", Function: api.ToolFunction{Name: "get_weather"}})
			}
			originalTools := append(api.Tools(nil), chat.Tools...)
			inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: test.stream, responseID: "resp_test", itemID: "msg_test", request: request}
			searches, followUps := 0, 0
			searchCall := api.ToolCall{ID: "call_search", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}}
			writer := &WebSearchResponsesWriter{
				BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request, chat: chat,
				search: func(context.Context, string) (*api.WebSearchResponse, error) {
					searches++
					return &api.WebSearchResponse{Results: []api.WebSearchResult{{Title: "Forecast", URL: "https://example.com/weather", Content: "Rain expected."}}}, nil
				},
			}
			followUp := func(_ context.Context, messages []api.Message, tools api.Tools) (api.ChatResponse, error) {
				followUps++
				if len(messages) != searches*2 {
					t.Fatalf("follow-up messages = %d, want %d", len(messages), searches*2)
				}
				for i := 1; i < len(messages); i += 2 {
					if messages[i].Role != "tool" || messages[i].ToolCallID != searchCall.ID || !strings.Contains(messages[i].Content, "Rain expected.") {
						t.Fatalf("search result %d lost: %#v", i, messages[i])
					}
				}
				response := api.ChatResponse{Done: true, Message: api.Message{Role: "assistant"}, Metrics: api.Metrics{PromptEvalCount: 5, PromptEvalCachedCount: testIntPtr(2), EvalCount: 3}}
				if searches < 10 {
					if !reflect.DeepEqual(tools, originalTools) {
						t.Fatalf("tools removed before search limit: %#v", tools)
					}
					response.Message.ToolCalls = []api.ToolCall{searchCall}
					return response, nil
				}
				if len(tools) != len(originalTools)-1 {
					t.Fatalf("final follow-up tools = %#v, want only client tools", tools)
				}
				if !strings.Contains(messages[len(messages)-1].Content, "web search limit") {
					t.Fatalf("final search result does not explain the limit: %#v", messages[len(messages)-1])
				}
				if test.clientTool {
					if !reflect.DeepEqual(tools[0], originalTools[1]) {
						t.Fatalf("client tool changed: %#v", tools)
					}
					response.Message.ToolCalls = []api.ToolCall{{ID: "call_weather", Function: api.ToolCallFunction{Name: "get_weather", Arguments: testArgs(map[string]any{"city": "SF"})}}}
				} else {
					response.Message.Content = "Rain expected, based on the available results."
				}
				return response, nil
			}
			writer.followUpChat = followUp
			writer.followUpStream = func(ctx context.Context, messages []api.Message, tools api.Tools, yield func(api.ChatResponse) error) error {
				response, err := followUp(ctx, messages, tools)
				if err != nil {
					return err
				}
				if err := yield(api.ChatResponse{Message: response.Message}); err != nil {
					return err
				}
				return yield(api.ChatResponse{Done: true, Metrics: response.Metrics})
			}
			initial := api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{searchCall}}, Metrics: api.Metrics{PromptEvalCount: 5, PromptEvalCachedCount: testIntPtr(2), EvalCount: 3}}
			data, _ := json.Marshal(initial)
			if _, err := writer.Write(data); err != nil {
				t.Fatal(err)
			}
			if searches != 10 || followUps != 10 {
				t.Fatalf("searches=%d follow-ups=%d, want 10 each", searches, followUps)
			}
			if !reflect.DeepEqual(chat.Tools, originalTools) {
				t.Fatalf("original request tools mutated: %#v", chat.Tools)
			}
			body := recorder.Body.String()
			var response openai.ResponsesResponse
			if test.stream {
				if strings.Count(body, "event: response.completed\n") != 1 || strings.Contains(body, "event: response.failed") {
					t.Fatalf("unexpected terminal event: %s", body)
				}
				for _, block := range strings.Split(body, "\n\n") {
					if data, ok := strings.CutPrefix(block, "event: response.completed\ndata: "); ok {
						var event struct {
							Response openai.ResponsesResponse `json:"response"`
						}
						if err := json.Unmarshal([]byte(data), &event); err != nil {
							t.Fatal(err)
						}
						response = event.Response
					}
				}
			} else if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			if recorder.Code != http.StatusOK || response.Status != "completed" || len(response.Output) != 11 {
				t.Fatalf("unexpected final response: %s", body)
			}
			for _, item := range response.Output[:10] {
				if item.Type != "web_search_call" || item.Status != "completed" {
					t.Fatalf("search output lost: %#v", item)
				}
			}
			final := response.Output[10]
			if test.clientTool {
				if final.Type != "function_call" || final.Name != "get_weather" || final.CallID != "call_weather" {
					t.Fatalf("client tool output lost: %#v", final)
				}
			} else if final.Type != "message" || len(final.Content) != 1 || final.Content[0].Text != "Rain expected, based on the available results." {
				t.Fatalf("final answer lost: %#v", final)
			}
			if response.Usage == nil || response.Usage.InputTokens != 5 || response.Usage.OutputTokens != 33 || response.Usage.InputTokensDetails.CachedTokens != 2 {
				t.Fatalf("usage = %#v, want last prompt and output from all eleven model responses", response.Usage)
			}
		})
	}
}

func TestWebSearchResponsesWriterFinalizationFailure(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, test := range []struct {
			name    string
			err     error
			status  int
			message string
		}{
			{name: "model requests another search", status: http.StatusBadGateway, message: "web_search exceeded the maximum of 10 calls"},
			{name: "model request fails", err: api.StatusError{StatusCode: http.StatusServiceUnavailable, ErrorMessage: "model unavailable"}, status: http.StatusServiceUnavailable, message: "model unavailable"},
		} {
			t.Run(fmt.Sprintf("%s/stream=%t", test.name, stream), func(t *testing.T) {
				gin.SetMode(gin.TestMode)
				recorder := httptest.NewRecorder()
				ctx, _ := gin.CreateTestContext(recorder)
				request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
				inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: stream, responseID: "resp_test", itemID: "msg_test", request: request}
				searches, followUps := 0, 0
				call := api.ToolCall{ID: "call_search", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "again"})}}
				writer := &WebSearchResponsesWriter{
					BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
					chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
					search: func(context.Context, string) (*api.WebSearchResponse, error) {
						searches++
						return &api.WebSearchResponse{}, nil
					},
					followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
						followUps++
						if followUps == 10 && test.err != nil {
							return api.ChatResponse{}, test.err
						}
						return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call}}}, nil
					},
				}
				initial := api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call}}}
				data, _ := json.Marshal(initial)
				if _, err := writer.Write(data); err != nil {
					t.Fatal(err)
				}
				if searches != 10 || followUps != 10 {
					t.Fatalf("searches=%d follow-ups=%d, want 10 each", searches, followUps)
				}
				body := recorder.Body.String()
				if !strings.Contains(body, test.message) {
					t.Fatalf("finalization error lost: %s", body)
				}
				if stream {
					if recorder.Code != http.StatusOK || strings.Count(body, "event: response.failed\n") != 1 || strings.Contains(body, "event: response.completed") {
						t.Fatalf("expected a terminal failure: %s", body)
					}
				} else if recorder.Code != test.status {
					t.Fatalf("status=%d, want %d: %s", recorder.Code, test.status, body)
				}
			})
		}
	}
}

func TestWebSearchResponsesWriterNonStreamingPreservesContentBeforeToolCall(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	request := openai.ResponsesRequest{Model: "test-model", Tools: []openai.ResponsesTool{{Type: "web_search"}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, model: request.Model, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(_ context.Context, query string) (*api.WebSearchResponse, error) {
			return &api.WebSearchResponse{Results: []api.WebSearchResult{{Title: "Result", URL: "https://example.com", Content: "info"}}}, nil
		},
		followUpChat: func(_ context.Context, messages []api.Message, _ api.Tools) (api.ChatResponse, error) {
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "Here is the answer."}, Metrics: api.Metrics{PromptEvalCount: 7, EvalCount: 3}}, nil
		},
	}

	// Non-streaming response with both content and a web_search tool call.
	initial := api.ChatResponse{Done: true, Message: api.Message{Content: "Let me look this up.", ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "test"})}}}}, Metrics: api.Metrics{PromptEvalCount: 5, EvalCount: 2}}
	data, err := json.Marshal(initial)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}

	var response openai.ResponsesResponse
	if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode response: %v: %s", err, recorder.Body.String())
	}

	// Output should be: [pre-search message, web_search_call, final message]
	if len(response.Output) != 3 {
		t.Fatalf("output count = %d, want 3: %#v", len(response.Output), response.Output)
	}
	if response.Output[0].Type != "message" || response.Output[0].Content[0].Text != "Let me look this up." {
		t.Fatalf("pre-search message = %#v", response.Output[0])
	}
	if response.Output[1].Type != "web_search_call" {
		t.Fatalf("web_search_call = %#v", response.Output[1])
	}
	if response.Output[2].Type != "message" || response.Output[2].Content[0].Text != "Here is the answer." {
		t.Fatalf("final message = %#v", response.Output[2])
	}
}

func TestWebSearchResponsesWriterNonStreamingSurfacesMixedToolCalls(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	request := openai.ResponsesRequest{Model: "test-model", Tools: []openai.ResponsesTool{{Type: "web_search"}, {Type: "function", Name: "get_weather", Description: ptr("weather"), Parameters: map[string]any{"type": "object"}}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, model: request.Model, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) {
			return &api.WebSearchResponse{}, nil
		},
		followUpChat: func(_ context.Context, messages []api.Message, _ api.Tools) (api.ChatResponse, error) {
			// Verify the assistant message only contains the web_search tool call,
			// not the get_weather tool call.
			if len(messages) < 2 {
				t.Fatalf("expected at least 2 messages, got %d", len(messages))
			}
			assistant := messages[len(messages)-2]
			if len(assistant.ToolCalls) != 1 || assistant.ToolCalls[0].Function.Name != "web_search" {
				t.Fatalf("assistant message should only have web_search tool call, got %#v", assistant.ToolCalls)
			}
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
		},
	}

	// Non-streaming response with both web_search and get_weather tool calls.
	initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{
		{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}},
		{ID: "call_2", Function: api.ToolCallFunction{Name: "get_weather", Arguments: testArgs(map[string]any{"city": "SF"})}},
	}}}
	data, _ := json.Marshal(initial)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}

	var response openai.ResponsesResponse
	if err := json.Unmarshal(recorder.Body.Bytes(), &response); err != nil {
		t.Fatalf("decode response: %v: %s", err, recorder.Body.String())
	}

	// Output should include a function_call item for get_weather.
	var hasFunctionCall bool
	for _, item := range response.Output {
		if item.Type == "function_call" && item.Name == "get_weather" {
			hasFunctionCall = true
		}
	}
	if !hasFunctionCall {
		t.Fatalf("mixed tool call (get_weather) was not surfaced: %#v", response.Output)
	}
}

func TestWebSearchResponsesWriterStreamingSurfacesMixedToolCalls(t *testing.T) {
	gin.SetMode(gin.TestMode)
	recorder := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(recorder)
	stream := true
	request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}, {Type: "function", Name: "get_weather", Description: ptr("weather"), Parameters: map[string]any{"type": "object"}}}}
	inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
	writer := &WebSearchResponsesWriter{
		BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
		chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
		search: func(context.Context, string) (*api.WebSearchResponse, error) {
			return &api.WebSearchResponse{}, nil
		},
		followUpChat: func(_ context.Context, messages []api.Message, _ api.Tools) (api.ChatResponse, error) {
			assistant := messages[len(messages)-2]
			if len(assistant.ToolCalls) != 1 || assistant.ToolCalls[0].Function.Name != "web_search" {
				t.Fatalf("assistant message should only have web_search tool call, got %#v", assistant.ToolCalls)
			}
			return api.ChatResponse{Done: true, Message: api.Message{Role: "assistant", Content: "done"}}, nil
		},
	}

	// Streaming: initial response has both web_search and get_weather tool calls.
	initial := api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{
		{ID: "call_1", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}},
		{ID: "call_2", Function: api.ToolCallFunction{Name: "get_weather", Arguments: testArgs(map[string]any{"city": "SF"})}},
	}}}
	data, _ := json.Marshal(initial)
	if _, err := writer.Write(data); err != nil {
		t.Fatal(err)
	}

	body := recorder.Body.String()
	if !strings.Contains(body, "response.web_search_call.completed") {
		t.Fatalf("missing web search event: %s", body)
	}
	if !strings.Contains(body, "response.function_call_arguments") {
		t.Fatalf("mixed function call (get_weather) was not emitted: %s", body)
	}
	if !strings.Contains(body, "get_weather") {
		t.Fatalf("get_weather function name not found: %s", body)
	}

	output := completedResponseOutput(t, body)
	var hasFunctionCall, hasFinalMessage bool
	for _, item := range output {
		switch item["type"] {
		case "function_call":
			hasFunctionCall = item["name"] == "get_weather"
		case "message":
			content := item["content"].([]any)
			part := content[0].(map[string]any)
			hasFinalMessage = part["text"] == "done"
		}
	}
	if !hasFunctionCall || !hasFinalMessage {
		t.Fatalf("terminal output missing mixed call or final message: %#v", output)
	}
}

func completedResponseOutput(t *testing.T, body string) []map[string]any {
	t.Helper()
	for _, block := range strings.Split(body, "\n\n") {
		if !strings.HasPrefix(block, "event: response.completed\n") {
			continue
		}
		dataAt := strings.Index(block, "\ndata: ")
		if dataAt < 0 {
			t.Fatalf("response.completed event has no data: %s", block)
		}
		var payload struct {
			Response struct {
				Output []map[string]any `json:"output"`
			} `json:"response"`
		}
		if err := json.Unmarshal([]byte(block[dataAt+7:]), &payload); err != nil {
			t.Fatalf("decode response.completed: %v: %s", err, block)
		}
		return payload.Response.Output
	}
	t.Fatalf("response.completed event not found: %s", body)
	return nil
}

func ptr[T any](v T) *T { return &v }

func TestWebSearchResponsesStreamFailure(t *testing.T) {
	for _, failSearch := range []bool{true, false} {
		name := "follow-up generation"
		if failSearch {
			name = "search execution"
		}
		t.Run(name, func(t *testing.T) {
			gin.SetMode(gin.TestMode)
			recorder := httptest.NewRecorder()
			ctx, _ := gin.CreateTestContext(recorder)
			stream := true
			request := openai.ResponsesRequest{Model: "test-model", Stream: &stream, Tools: []openai.ResponsesTool{{Type: "web_search"}}}
			inner := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, converter: openai.NewResponsesStreamConverter("resp_test", "msg_test", request.Model, request), model: request.Model, stream: true, responseID: "resp_test", itemID: "msg_test", request: request}
			writer := &WebSearchResponsesWriter{
				BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, inner: inner, req: request,
				chat: &api.ChatRequest{Model: request.Model, Tools: api.Tools{openai.WebSearchFunctionTool()}},
				search: func(context.Context, string) (*api.WebSearchResponse, error) {
					if failSearch {
						return nil, errors.New("search failed")
					}
					return &api.WebSearchResponse{}, nil
				},
				followUpStream: func(_ context.Context, _ []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
					if err := yield(api.ChatResponse{Message: api.Message{Content: "partial answer"}}); err != nil {
						return err
					}
					return errors.New("generation failed")
				},
			}
			data, err := json.Marshal(api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "call_search", Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "weather"})}}}}})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := writer.Write(data); err != nil {
				t.Fatal(err)
			}
			message := "generation failed"
			wantTypes := []string{"web_search_call", "message"}
			if failSearch {
				message = "search failed"
				wantTypes = []string{"web_search_call"}
			}
			response := assertFailedResponsesStream(t, recorder.Body.String(), "api_error", message, wantTypes)
			wantStatus := "completed"
			if failSearch {
				wantStatus = "failed"
			}
			if response.Output[0].Status != wantStatus {
				t.Fatalf("search status=%q, want %q", response.Output[0].Status, wantStatus)
			}
			if !failSearch && (response.Output[1].Status != "incomplete" || response.Output[1].Content[0].Text != "partial answer") {
				t.Fatalf("follow-up content lost: %#v", response.Output)
			}
		})
	}
}
