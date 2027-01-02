//go:build windows || darwin || linux

package ui

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"net/http"

	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
)

// Code is a request as one of the APIs Ollama has takes it.
type Code struct {
	URL  string `json:"url"`
	Body string `json:"body"`
}

// codeFor is a request for Ollama's own API, or for OpenAI's or Anthropic's.
func codeFor(req *api.ChatRequest, as string) (Code, error) {
	path, body := "/api/chat", any(req)
	switch as {
	case "openai":
		path, body = "/v1/chat/completions", toOpenAI(req)
	case "anthropic":
		path, body = "/v1/messages", toAnthropic(req)
	}
	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(body); err != nil {
		return Code{}, err
	}
	return Code{URL: envconfig.ConnectableHost().JoinPath(path).String(), Body: string(bytes.TrimSpace(out.Bytes()))}, nil
}

// openAIRequest is what a chat needs of openai.ChatCompletionRequest, which
// writes all it doesn't as null.
type openAIRequest struct {
	Model    string          `json:"model"`
	Messages []openAIMessage `json:"messages"`
	Tools    api.Tools       `json:"tools,omitempty"`
	Effort   string          `json:"reasoning_effort,omitempty"`
	Stream   bool            `json:"stream"`
}

type openAIMessage struct {
	Role string `json:"role"`
	// Content is a string, or with images, []openAIPart.
	Content    any          `json:"content"`
	ToolCalls  []openAICall `json:"tool_calls,omitempty"`
	ToolCallID string       `json:"tool_call_id,omitempty"`
}

type openAIPart struct {
	Type  string     `json:"type"`
	Text  string     `json:"text,omitempty"`
	Image *openAIURL `json:"image_url,omitempty"`
}

type openAIURL struct {
	URL string `json:"url"`
}

type openAICall struct {
	ID       string         `json:"id"`
	Type     string         `json:"type"`
	Function openAIFunction `json:"function"`
}

type openAIFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func toOpenAI(req *api.ChatRequest) openAIRequest {
	out := openAIRequest{Model: req.Model, Tools: req.Tools, Stream: true}
	if req.Think != nil {
		switch v := req.Think.Value.(type) {
		case string:
			out.Effort = v
		case bool:
			out.Effort = map[bool]string{true: "medium", false: "none"}[v]
		}
	}
	for _, m := range req.Messages {
		msg := openAIMessage{Role: m.Role, Content: m.Content, ToolCallID: m.ToolCallID}
		if len(m.Images) > 0 {
			var parts []openAIPart
			if m.Content != "" {
				parts = append(parts, openAIPart{Type: "text", Text: m.Content})
			}
			for _, data := range m.Images {
				parts = append(parts, openAIPart{Type: "image_url", Image: &openAIURL{"data:" + http.DetectContentType(data) + ";base64," + base64.StdEncoding.EncodeToString(data)}})
			}
			msg.Content = parts
		}
		for _, c := range m.ToolCalls {
			msg.ToolCalls = append(msg.ToolCalls, openAICall{c.ID, "function", openAIFunction{c.Function.Name, c.Function.Arguments.String()}})
		}
		out.Messages = append(out.Messages, msg)
	}
	return out
}

// maxTokens is how long a reply can be, which Anthropic's API has to be told.
const maxTokens = 8192

func toAnthropic(req *api.ChatRequest) anthropic.MessagesRequest {
	out := anthropic.MessagesRequest{Model: req.Model, MaxTokens: maxTokens, Stream: true}
	if req.Think != nil {
		switch v := req.Think.Value.(type) {
		case string:
			out.OutputConfig = &anthropic.OutputConfig{Effort: v}
		case bool:
			out.Thinking = &anthropic.ThinkingConfig{Type: "disabled"}
			if v {
				out.Thinking = &anthropic.ThinkingConfig{Type: "enabled", BudgetTokens: maxTokens / 2}
			}
		}
	}
	for _, t := range req.Tools {
		schema, _ := json.Marshal(t.Function.Parameters)
		out.Tools = append(out.Tools, anthropic.Tool{Name: t.Function.Name, Description: t.Function.Description, InputSchema: schema})
	}
	for i, m := range req.Messages {
		var blocks []anthropic.ContentBlock
		if m.Content != "" {
			blocks = append(blocks, anthropic.ContentBlock{Type: "text", Text: &m.Content})
		}
		for _, data := range m.Images {
			blocks = append(blocks, anthropic.ContentBlock{Type: "image", Source: &anthropic.ImageSource{
				Type: "base64", MediaType: http.DetectContentType(data), Data: base64.StdEncoding.EncodeToString(data),
			}})
		}
		for _, c := range m.ToolCalls {
			blocks = append(blocks, anthropic.ContentBlock{Type: "tool_use", ID: c.ID, Name: c.Function.Name, Input: c.Function.Arguments})
		}
		switch m.Role {
		case "system":
			out.System = m.Content
			continue
		case "tool":
			// What a tool gave comes from the user, with the others' beside it.
			result := anthropic.ContentBlock{Type: "tool_result", ToolUseID: m.ToolCallID, Content: m.Content}
			if len(m.Images) > 0 {
				result.Content = blocks
			}
			if n := len(out.Messages); i > 0 && req.Messages[i-1].Role == "tool" {
				out.Messages[n-1].Content = append(out.Messages[n-1].Content, result)
				continue
			}
			m.Role, blocks = "user", []anthropic.ContentBlock{result}
		}
		out.Messages = append(out.Messages, anthropic.MessageParam{Role: m.Role, Content: blocks})
	}
	return out
}
