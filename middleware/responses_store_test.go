package middleware

import (
	"bufio"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

// statefulRouter serves the Responses routes with a fake model. reply decides
// the assistant message for each request; captured records what inference saw.
func statefulRouter(t *testing.T, reply func(api.ChatRequest) api.Message, captured *api.ChatRequest) *gin.Engine {
	t.Helper()
	gin.SetMode(gin.TestMode)
	router := gin.New()
	router.POST("/v1/responses", ResponsesMiddleware(), func(c *gin.Context) {
		var req api.ChatRequest
		if err := json.NewDecoder(c.Request.Body).Decode(&req); err != nil {
			t.Fatal(err)
		}
		*captured = req
		c.JSON(http.StatusOK, api.ChatResponse{Model: req.Model, Message: reply(req), Done: true, DoneReason: "stop"})
	})
	router.GET("/v1/responses/:id", ResponsesRetrieveHandler)
	router.DELETE("/v1/responses/:id", ResponsesDeleteHandler)
	router.GET("/v1/responses/:id/input_items", ResponsesInputItemsHandler)
	return router
}

func serve(router *gin.Engine, method, path, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	router.ServeHTTP(recorder, req)
	return recorder
}

// responseObject returns the response object from a non-streaming body or
// from the response.completed event of a stream.
func responseObject(t *testing.T, body string, stream bool) map[string]any {
	t.Helper()
	var response map[string]any
	if !stream {
		if err := json.Unmarshal([]byte(body), &response); err != nil {
			t.Fatalf("decode %q: %v", body, err)
		}
		return response
	}
	scanner := bufio.NewScanner(strings.NewReader(body))
	scanner.Buffer(nil, 1<<20)
	for scanner.Scan() {
		data, ok := strings.CutPrefix(scanner.Text(), "data: ")
		if !ok {
			continue
		}
		var event map[string]any
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			t.Fatal(err)
		}
		if event["type"] == "response.completed" {
			return event["response"].(map[string]any)
		}
	}
	t.Fatalf("no response.completed event in %q", body)
	return nil
}

func TestResponsesPreviousResponseID(t *testing.T) {
	for _, stream := range []bool{false, true} {
		var captured api.ChatRequest
		router := statefulRouter(t, func(req api.ChatRequest) api.Message {
			return api.Message{Role: "assistant", Content: "reply " + req.Messages[len(req.Messages)-1].Content}
		}, &captured)
		streamJSON, _ := json.Marshal(stream)

		first := serve(router, http.MethodPost, "/v1/responses", `{"model":"test","stream":`+string(streamJSON)+`,"instructions":"Be terse.","input":"My name is Ada."}`)
		if first.Code != http.StatusOK {
			t.Fatalf("stream=%v first: %d %s", stream, first.Code, first.Body.String())
		}
		firstResponse := responseObject(t, first.Body.String(), stream)
		firstID := firstResponse["id"].(string)
		if firstResponse["store"] != true || firstResponse["previous_response_id"] != nil {
			t.Fatalf("stream=%v first response store/previous_response_id: %v", stream, firstResponse)
		}

		second := serve(router, http.MethodPost, "/v1/responses", `{"model":"test","stream":`+string(streamJSON)+`,"previous_response_id":"`+firstID+`","input":[{"role":"user","content":"What is my name?"}]}`)
		if second.Code != http.StatusOK {
			t.Fatalf("stream=%v second: %d %s", stream, second.Code, second.Body.String())
		}
		secondResponse := responseObject(t, second.Body.String(), stream)
		if secondResponse["previous_response_id"] != firstID {
			t.Fatalf("stream=%v previous_response_id = %v, want %s", stream, secondResponse["previous_response_id"], firstID)
		}

		// Prior instructions are not carried over, as with OpenAI.
		want := []api.Message{
			{Role: "user", Content: "My name is Ada."},
			{Role: "assistant", Content: "reply My name is Ada."},
			{Role: "user", Content: "What is my name?"},
		}
		if diff := cmp.Diff(want, captured.Messages); diff != "" {
			t.Fatalf("stream=%v second turn history (-want +got):\n%s", stream, diff)
		}

		// A third turn continues the whole chain.
		third := serve(router, http.MethodPost, "/v1/responses", `{"model":"test","stream":`+string(streamJSON)+`,"previous_response_id":"`+secondResponse["id"].(string)+`","input":"Thanks."}`)
		if third.Code != http.StatusOK || len(captured.Messages) != 5 || captured.Messages[3].Content != "reply What is my name?" {
			t.Fatalf("stream=%v third turn: %d %s %+v", stream, third.Code, third.Body.String(), captured.Messages)
		}

		retrieved := serve(router, http.MethodGet, "/v1/responses/"+firstID, "")
		if retrieved.Code != http.StatusOK || responseObject(t, retrieved.Body.String(), false)["id"] != firstID {
			t.Fatalf("stream=%v retrieve: %d %s", stream, retrieved.Code, retrieved.Body.String())
		}
	}
}

func TestResponsesPreviousResponseIDFunctionCallOutput(t *testing.T) {
	var captured api.ChatRequest
	router := statefulRouter(t, func(req api.ChatRequest) api.Message {
		if req.Messages[len(req.Messages)-1].Role == "tool" {
			return api.Message{Role: "assistant", Content: "It is sunny."}
		}
		args := api.NewToolCallFunctionArguments()
		args.Set("city", "Paris")
		return api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "call_1", Function: api.ToolCallFunction{Name: "get_weather", Arguments: args}}}}
	}, &captured)

	tools := `"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]`
	first := serve(router, http.MethodPost, "/v1/responses", `{"model":"test",`+tools+`,"input":"Weather in Paris?"}`)
	firstID := responseObject(t, first.Body.String(), false)["id"].(string)

	second := serve(router, http.MethodPost, "/v1/responses", `{"model":"test",`+tools+`,"previous_response_id":"`+firstID+`","input":[{"type":"function_call_output","call_id":"call_1","output":"sunny"}]}`)
	if second.Code != http.StatusOK || !strings.Contains(second.Body.String(), "It is sunny.") {
		t.Fatalf("second: %d %s", second.Code, second.Body.String())
	}
	if len(captured.Messages) != 3 || len(captured.Messages[1].ToolCalls) != 1 || captured.Messages[1].ToolCalls[0].ID != "call_1" ||
		captured.Messages[2].Role != "tool" || captured.Messages[2].Content != "sunny" {
		t.Fatalf("history did not replay the function call: %+v", captured.Messages)
	}
}

func TestResponsesStoreFalse(t *testing.T) {
	var captured api.ChatRequest
	router := statefulRouter(t, func(api.ChatRequest) api.Message { return api.Message{Role: "assistant", Content: "ok"} }, &captured)

	recorder := serve(router, http.MethodPost, "/v1/responses", `{"model":"test","store":false,"input":"hi"}`)
	response := responseObject(t, recorder.Body.String(), false)
	if response["store"] != false {
		t.Fatalf("store = %v, want false", response["store"])
	}
	id := response["id"].(string)
	if got := serve(router, http.MethodGet, "/v1/responses/"+id, ""); got.Code != http.StatusNotFound {
		t.Fatalf("unstored response retrieved: %d %s", got.Code, got.Body.String())
	}
	got := serve(router, http.MethodPost, "/v1/responses", `{"model":"test","previous_response_id":"`+id+`","input":"again"}`)
	if got.Code != http.StatusBadRequest || !strings.Contains(got.Body.String(), "Previous response with id '"+id+"' not found.") {
		t.Fatalf("continuing an unstored response: %d %s", got.Code, got.Body.String())
	}
}

func TestResponsesDeleteAndInputItems(t *testing.T) {
	var captured api.ChatRequest
	router := statefulRouter(t, func(api.ChatRequest) api.Message { return api.Message{Role: "assistant", Content: "ok"} }, &captured)

	recorder := serve(router, http.MethodPost, "/v1/responses", `{"model":"test","input":[{"role":"user","content":"one"},{"type":"message","role":"user","content":[{"type":"input_text","text":"two"}]},{"role":"user","content":"three"}]}`)
	id := responseObject(t, recorder.Body.String(), false)["id"].(string)

	var list struct {
		Object  string           `json:"object"`
		Data    []map[string]any `json:"data"`
		FirstID string           `json:"first_id"`
		LastID  string           `json:"last_id"`
		HasMore bool             `json:"has_more"`
	}
	items := serve(router, http.MethodGet, "/v1/responses/"+id+"/input_items?order=asc&limit=2", "")
	if err := json.Unmarshal(items.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	if items.Code != http.StatusOK || list.Object != "list" || len(list.Data) != 2 || !list.HasMore ||
		list.Data[0]["type"] != "message" || list.Data[0]["id"] != list.FirstID || list.LastID == "" ||
		list.Data[0]["content"].([]any)[0].(map[string]any)["text"] != "one" {
		t.Fatalf("input_items page 1: %d %s", items.Code, items.Body.String())
	}
	items = serve(router, http.MethodGet, "/v1/responses/"+id+"/input_items?order=asc&after="+list.LastID, "")
	list.Data = nil
	if err := json.Unmarshal(items.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	if len(list.Data) != 1 || list.HasMore || list.Data[0]["content"].([]any)[0].(map[string]any)["text"] != "three" {
		t.Fatalf("input_items page 2: %s", items.Body.String())
	}
	if got := serve(router, http.MethodGet, "/v1/responses/"+id+"/input_items?limit=101", ""); got.Code != http.StatusBadRequest {
		t.Fatalf("limit=101: %d", got.Code)
	}

	deleted := serve(router, http.MethodDelete, "/v1/responses/"+id, "")
	if deleted.Code != http.StatusOK || deleted.Body.String() != `{"deleted":true,"id":"`+id+`","object":"response"}` {
		t.Fatalf("delete: %d %s", deleted.Code, deleted.Body.String())
	}
	for _, path := range []string{"/v1/responses/" + id, "/v1/responses/" + id + "/input_items"} {
		if got := serve(router, http.MethodGet, path, ""); got.Code != http.StatusNotFound {
			t.Fatalf("GET %s after delete: %d", path, got.Code)
		}
	}
	if got := serve(router, http.MethodDelete, "/v1/responses/"+id, ""); got.Code != http.StatusNotFound {
		t.Fatalf("second delete: %d", got.Code)
	}
}

func TestResponsesPreviousResponseIDWithConversation(t *testing.T) {
	var captured api.ChatRequest
	router := statefulRouter(t, func(api.ChatRequest) api.Message { return api.Message{Role: "assistant", Content: "ok"} }, &captured)
	got := serve(router, http.MethodPost, "/v1/responses", `{"model":"test","previous_response_id":"resp_x","conversation":"conv_x","input":"hi"}`)
	if got.Code != http.StatusBadRequest || !strings.Contains(got.Body.String(), "Mutually exclusive") {
		t.Fatalf("got %d %s", got.Code, got.Body.String())
	}
}

func TestResponsesStoreEvictsLeastRecentlyUsed(t *testing.T) {
	response := map[string]any{"output": []any{}}
	size := func() int {
		s := newResponsesStore(1 << 20)
		if err := s.save("probe", "", json.RawMessage(`"x"`), response); err != nil {
			t.Fatal(err)
		}
		return s.size
	}()

	s := newResponsesStore(2 * size)
	for _, id := range []string{"a", "b"} {
		if err := s.save(id, "", json.RawMessage(`"x"`), response); err != nil {
			t.Fatal(err)
		}
	}
	s.get("a") // a is now the most recently used
	if err := s.save("c", "", json.RawMessage(`"x"`), response); err != nil {
		t.Fatal(err)
	}
	if _, ok := s.get("b"); ok {
		t.Fatal("b should have been evicted")
	}
	for _, id := range []string{"a", "c"} {
		if _, ok := s.get(id); !ok {
			t.Fatalf("%s should be stored", id)
		}
	}
	if s.size != 2*size {
		t.Fatalf("size = %d, want %d", s.size, 2*size)
	}
	if err := s.save("huge", "", json.RawMessage(`"`+strings.Repeat("x", 3*size)+`"`), response); err == nil {
		t.Fatal("expected an error storing a response larger than the store")
	}
}
