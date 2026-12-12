package middleware

import (
	"container/list"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/openai"
)

// maxResponsesStoreSize bounds the memory used by stored responses. The least
// recently used responses are evicted first.
const maxResponsesStoreSize = 256 << 20

var errResponseNotFound = errors.New("response not found")

// storedResponse is a completed Responses API response kept so that it can be
// retrieved, listed and continued with previous_response_id.
type storedResponse struct {
	id         string
	previousID string
	response   json.RawMessage   // the response object as returned to the client
	input      json.RawMessage   // the request input as sent: a string or an array
	output     []json.RawMessage // the response's output items
	size       int
	elem       *list.Element
}

// responsesStore keeps stored responses in memory, bounded by size.
type responsesStore struct {
	mu       sync.Mutex
	maxBytes int
	size     int
	byID     map[string]*storedResponse
	lru      *list.List
}

func newResponsesStore(maxBytes int) *responsesStore {
	return &responsesStore{maxBytes: maxBytes, byID: map[string]*storedResponse{}, lru: list.New()}
}

var defaultResponsesStore = newResponsesStore(maxResponsesStoreSize)

// save stores a completed response. It runs once per response, before the
// final response is written, so a client can continue from it immediately.
func (s *responsesStore) save(id, previousID string, input json.RawMessage, response any) error {
	data, err := json.Marshal(response)
	if err != nil {
		return err
	}
	var parsed struct {
		Output []json.RawMessage `json:"output"`
	}
	if err := json.Unmarshal(data, &parsed); err != nil {
		return err
	}

	r := &storedResponse{id: id, previousID: previousID, response: data, input: input, output: parsed.Output}
	r.size = len(data) + len(input)
	for _, item := range parsed.Output {
		r.size += len(item)
	}
	if r.size > s.maxBytes {
		return fmt.Errorf("response %s is too large to store", id)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if old, ok := s.byID[id]; ok {
		s.removeLocked(old)
	}
	for s.size+r.size > s.maxBytes {
		s.removeLocked(s.lru.Back().Value.(*storedResponse))
	}
	r.elem = s.lru.PushFront(r)
	s.byID[id] = r
	s.size += r.size
	return nil
}

func (s *responsesStore) removeLocked(r *storedResponse) {
	s.lru.Remove(r.elem)
	delete(s.byID, r.id)
	s.size -= r.size
}

func (s *responsesStore) get(id string) (*storedResponse, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	r, ok := s.byID[id]
	if ok {
		s.lru.MoveToFront(r.elem)
	}
	return r, ok
}

func (s *responsesStore) delete(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	r, ok := s.byID[id]
	if ok {
		s.removeLocked(r)
	}
	return ok
}

// history returns the input and output items of id and all of the responses
// it continues, oldest first.
func (s *responsesStore) history(id string) ([]json.RawMessage, error) {
	s.mu.Lock()
	var chain []*storedResponse
	for next := id; next != ""; {
		r, ok := s.byID[next]
		if !ok {
			s.mu.Unlock()
			return nil, errResponseNotFound
		}
		s.lru.MoveToFront(r.elem)
		chain = append(chain, r)
		next = r.previousID
	}
	s.mu.Unlock()

	var items []json.RawMessage
	for i := len(chain) - 1; i >= 0; i-- {
		input, err := splitResponsesInput(chain[i].input)
		if err != nil {
			return nil, err
		}
		items = append(items, input...)
		items = append(items, chain[i].output...)
	}
	return items, nil
}

// splitResponsesInput turns a request input, a string or an array of items,
// into a list of items.
func splitResponsesInput(input json.RawMessage) ([]json.RawMessage, error) {
	if len(input) == 0 || string(input) == "null" {
		return nil, nil
	}
	var text string
	if err := json.Unmarshal(input, &text); err == nil {
		item, err := json.Marshal(map[string]any{
			"type":    "message",
			"role":    "user",
			"content": []map[string]string{{"type": "input_text", "text": text}},
		})
		return []json.RawMessage{item}, err
	}
	var items []json.RawMessage
	if err := json.Unmarshal(input, &items); err != nil {
		return nil, err
	}
	return items, nil
}

// withHistory prepends the conversation stored under previousID to input.
func (s *responsesStore) withHistory(previousID string, input json.RawMessage) (openai.ResponsesInput, error) {
	items, err := s.history(previousID)
	if err != nil {
		return openai.ResponsesInput{}, err
	}
	current, err := splitResponsesInput(input)
	if err != nil {
		return openai.ResponsesInput{}, err
	}
	combined, err := json.Marshal(append(items, current...))
	if err != nil {
		return openai.ResponsesInput{}, err
	}
	var result openai.ResponsesInput
	if err := json.Unmarshal(combined, &result); err != nil {
		return openai.ResponsesInput{}, err
	}
	result.Raw = input
	return result, nil
}

// inputItems returns a response's input items in the shape OpenAI lists them:
// every item has an id and a type, and message content is an array.
func (r *storedResponse) inputItems() ([]map[string]any, error) {
	raw, err := splitResponsesInput(r.input)
	if err != nil {
		return nil, err
	}
	suffix := strings.TrimPrefix(r.id, "resp_")
	items := make([]map[string]any, 0, len(raw))
	for i, data := range raw {
		var item map[string]any
		if err := json.Unmarshal(data, &item); err != nil {
			return nil, err
		}
		if item["type"] == nil && item["role"] != nil {
			item["type"] = "message"
		}
		if item["type"] == "message" {
			if text, ok := item["content"].(string); ok {
				partType := "input_text"
				if item["role"] == "assistant" {
					partType = "output_text"
				}
				item["content"] = []map[string]any{{"type": partType, "text": text}}
			}
		}
		if id, _ := item["id"].(string); id == "" {
			prefix := "item"
			if item["type"] == "message" {
				prefix = "msg"
			}
			item["id"] = fmt.Sprintf("%s_%s_%d", prefix, suffix, i)
		}
		items = append(items, item)
	}
	return items, nil
}

func responseNotFound(c *gin.Context, id string) {
	c.AbortWithStatusJSON(http.StatusNotFound, openai.NewError(http.StatusNotFound, fmt.Sprintf("Response with id '%s' not found.", id)))
}

// ResponsesRetrieveHandler implements GET /v1/responses/:id.
func ResponsesRetrieveHandler(c *gin.Context) {
	id := c.Param("id")
	r, ok := defaultResponsesStore.get(id)
	if !ok {
		responseNotFound(c, id)
		return
	}
	c.Data(http.StatusOK, "application/json", r.response)
}

// ResponsesDeleteHandler implements DELETE /v1/responses/:id.
func ResponsesDeleteHandler(c *gin.Context) {
	id := c.Param("id")
	if !defaultResponsesStore.delete(id) {
		responseNotFound(c, id)
		return
	}
	c.JSON(http.StatusOK, gin.H{"id": id, "object": "response", "deleted": true})
}

// ResponsesInputItemsHandler implements GET /v1/responses/:id/input_items.
func ResponsesInputItemsHandler(c *gin.Context) {
	id := c.Param("id")
	r, ok := defaultResponsesStore.get(id)
	if !ok {
		responseNotFound(c, id)
		return
	}

	limit := 20
	if v := c.Query("limit"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 || n > 100 {
			c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "limit must be an integer between 1 and 100"))
			return
		}
		limit = n
	}
	order := c.DefaultQuery("order", "desc")
	if order != "asc" && order != "desc" {
		c.AbortWithStatusJSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "order must be 'asc' or 'desc'"))
		return
	}

	items, err := r.inputItems()
	if err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
		return
	}
	if order == "desc" {
		for i, j := 0, len(items)-1; i < j; i, j = i+1, j-1 {
			items[i], items[j] = items[j], items[i]
		}
	}
	if after := c.Query("after"); after != "" {
		for i, item := range items {
			if item["id"] == after {
				items = items[i+1:]
				break
			}
		}
	}

	hasMore := len(items) > limit
	if hasMore {
		items = items[:limit]
	}
	list := gin.H{"object": "list", "data": items, "first_id": nil, "last_id": nil, "has_more": hasMore}
	if len(items) > 0 {
		list["first_id"] = items[0]["id"]
		list["last_id"] = items[len(items)-1]["id"]
	}
	c.JSON(http.StatusOK, list)
}
