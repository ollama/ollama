//go:build windows || darwin || linux

package ui

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

// TestCode checks a request written for OpenAI's or Anthropic's API is the same
// one once Ollama has read it.
func TestCode(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "0.0.0.0:1234")
	var reg agent.Registry
	reg.Register(&tools.Read{})
	reg.Register(&tools.Bash{})
	args := api.NewToolCallFunctionArguments()
	args.Set("path", "a <b>.txt")
	png := []byte("\x89PNG\r\n\x1a\n and the rest")
	req := &api.ChatRequest{Model: "gemma4:12b", Tools: reg.Tools(), Messages: []api.Message{
		{Role: "system", Content: "You are Gemma."},
		{Role: "user", Content: "What's in these?", Images: []api.ImageData{png}},
		{Role: "assistant", ToolCalls: []api.ToolCall{
			{ID: "1", Function: api.ToolCallFunction{Name: "read", Arguments: args}},
			{ID: "2", Function: api.ToolCallFunction{Name: "read", Arguments: args}},
		}},
		{Role: "tool", ToolName: "read", ToolCallID: "1", Content: "one"},
		{Role: "tool", ToolName: "read", ToolCallID: "2", Images: []api.ImageData{png}},
		{Role: "assistant", Content: "A \"quoted\" word & a picture."},
		{Role: "user", Content: "Thanks"},
	}}
	for _, think := range []any{nil, "high", true, false} {
		req.Think = nil
		if think != nil {
			req.Think = &api.ThinkValue{Value: think}
		}
		for as, read := range map[string]func(body string) (*api.ChatRequest, error){
			"": func(body string) (*api.ChatRequest, error) {
				var r api.ChatRequest
				return &r, json.Unmarshal([]byte(body), &r)
			},
			"openai": func(body string) (*api.ChatRequest, error) {
				var r openai.ChatCompletionRequest
				if err := json.Unmarshal([]byte(body), &r); err != nil {
					return nil, err
				}
				return openai.FromChatRequest(r)
			},
			"anthropic": func(body string) (*api.ChatRequest, error) {
				var r anthropic.MessagesRequest
				if err := json.Unmarshal([]byte(body), &r); err != nil {
					return nil, err
				}
				return anthropic.FromMessagesRequest(r)
			},
		} {
			code, err := codeFor(req, as)
			if err != nil {
				t.Fatal(err)
			}
			if path := map[string]string{"": "/api/chat", "openai": "/v1/chat/completions", "anthropic": "/v1/messages"}[as]; code.URL != "http://127.0.0.1:1234"+path {
				t.Errorf("%s is sent to %s", as, code.URL)
			}
			got, err := read(code.Body)
			if err != nil {
				t.Fatalf("%s: %v\n%s", as, err, code.Body)
			}
			if diff := cmp.Diff(outline(t, req), outline(t, got)); diff != "" {
				t.Errorf("%s with think %v (-want +got):\n%s", as, think, diff)
			}
		}
	}
}

// outline is what every API says of a request, a line each. OpenAI's splits a
// message with images in several, Anthropic's doesn't name the tool a result is
// from, and a model that only turns thinking on takes any effort for on.
func outline(t *testing.T, req *api.ChatRequest) []string {
	t.Helper()
	line := func(v any) string {
		data, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return string(data)
	}
	out := []string{req.Model, line(req.Tools)}
	if req.Think != nil {
		think := line(req.Think.Value)
		out = append(out, "think "+strings.ReplaceAll(think, `"medium"`, "true"))
	}
	for _, m := range req.Messages {
		who := m.Role + m.ToolCallID
		if m.Content != "" {
			out = append(out, who+" says "+m.Content)
		}
		for _, i := range m.Images {
			out = append(out, who+" shows "+line(i))
		}
		for _, c := range m.ToolCalls {
			out = append(out, who+" calls "+c.ID+line(c.Function))
		}
	}
	return out
}
