package openai

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

const responsesUnavailableImageNotice = "[This image is unavailable. Attach the image again, or continue without the image.]"

// ResponsesContent is a discriminated union for input content types.
// Concrete types: ResponsesTextContent, ResponsesImageContent,
// ResponsesOutputTextContent, ResponsesRefusalContent, ResponsesFileContent,
// ResponsesEncryptedContent.
type ResponsesContent interface {
	responsesContent() // unexported marker method
}

type ResponsesTextContent struct {
	Type string `json:"type"` // always "input_text"
	Text string `json:"text"`
}

func (ResponsesTextContent) responsesContent() {}

type ResponsesImageContent struct {
	Type string `json:"type"` // always "input_image"
	// TODO(drifkin): is this really required? that seems verbose and a default is specified in the docs
	Detail   string `json:"detail"`              // required
	FileID   string `json:"file_id,omitempty"`   // optional
	ImageURL string `json:"image_url,omitempty"` // optional
}

func (ResponsesImageContent) responsesContent() {}

// ResponsesOutputTextContent represents output text from a previous assistant response
// that is being passed back as part of the conversation history.
type ResponsesOutputTextContent struct {
	Type string `json:"type"` // always "output_text"
	Text string `json:"text"`
}

func (ResponsesOutputTextContent) responsesContent() {}

// ResponsesRefusalContent preserves a prior assistant refusal as visible text.
type ResponsesRefusalContent struct {
	Type    string `json:"type"`
	Refusal string `json:"refusal"`
}

func (ResponsesRefusalContent) responsesContent() {}

type ResponsesFileContent struct {
	Type     string `json:"type"` // always "input_file"
	FileData string `json:"file_data,omitempty"`
	FileID   string `json:"file_id,omitempty"`
	FileURL  string `json:"file_url,omitempty"`
	Filename string `json:"filename,omitempty"`
}

func (ResponsesFileContent) responsesContent() {}

// ResponsesEncryptedContent is content a provider labeled as encrypted; for
// Ollama-native conversations the value is plain text, which we accept as-is.
type ResponsesEncryptedContent struct {
	Type             string `json:"type"` // always "encrypted_content"
	EncryptedContent string `json:"encrypted_content"`
}

func (ResponsesEncryptedContent) responsesContent() {}

type ResponsesInputMessage struct {
	Type    string             `json:"type"` // always "message"
	Role    string             `json:"role"` // one of `user`, `system`, `developer`
	Content []ResponsesContent `json:"content,omitempty"`
}

func (m *ResponsesInputMessage) UnmarshalJSON(data []byte) error {
	var aux struct {
		Type    string          `json:"type"`
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}

	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}

	m.Type = aux.Type
	m.Role = aux.Role

	if len(aux.Content) == 0 {
		return nil
	}

	// Try to parse content as a string first (shorthand format)
	var contentStr string
	if err := json.Unmarshal(aux.Content, &contentStr); err == nil {
		m.Content = []ResponsesContent{
			ResponsesTextContent{Type: "input_text", Text: contentStr},
		}
		return nil
	}

	// Otherwise, parse as an array of content items
	var rawItems []json.RawMessage
	if err := json.Unmarshal(aux.Content, &rawItems); err != nil {
		return fmt.Errorf("content must be a string or array: %w", err)
	}

	m.Content = make([]ResponsesContent, 0, len(rawItems))
	for i, raw := range rawItems {
		content, err := unmarshalResponsesContent(raw)
		if err != nil {
			return fmt.Errorf("content[%d]: %w", i, err)
		}
		m.Content = append(m.Content, content)
	}

	return nil
}

func unmarshalResponsesContent(data []byte) (ResponsesContent, error) {
	// Peek at the type field to determine which concrete type to use
	var typeField struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(data, &typeField); err != nil {
		return nil, err
	}

	switch typeField.Type {
	case "input_text":
		var content ResponsesTextContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	case "input_image":
		var content ResponsesImageContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	case "output_text":
		var content ResponsesOutputTextContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	case "refusal":
		var content struct {
			Refusal *string `json:"refusal"`
		}
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		if content.Refusal == nil {
			return nil, errors.New("refusal content requires refusal")
		}
		return ResponsesRefusalContent{Type: "refusal", Refusal: *content.Refusal}, nil
	case "input_file":
		var content ResponsesFileContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	case "encrypted_content":
		var content ResponsesEncryptedContent
		if err := json.Unmarshal(data, &content); err != nil {
			return nil, err
		}
		return content, nil
	default:
		return nil, fmt.Errorf("unknown content type: %s", typeField.Type)
	}
}

type ResponsesOutputMessage struct{}

// ResponsesInputItem is a discriminated union for input items.
// Concrete types: ResponsesInputMessage (more to come)
type ResponsesInputItem interface {
	responsesInputItem() // unexported marker method
}

func (ResponsesInputMessage) responsesInputItem() {}

// ResponsesFunctionCall represents an assistant's function call in conversation history.
type ResponsesFunctionCall struct {
	ID        string `json:"id,omitempty"` // item ID
	Type      string `json:"type"`         // always "function_call"
	CallID    string `json:"call_id"`      // the tool call ID
	Name      string `json:"name"`         // function name
	Namespace string `json:"namespace,omitempty"`
	Arguments string `json:"arguments"` // JSON arguments string
}

func (ResponsesFunctionCall) responsesInputItem() {}

// ResponsesFunctionCallOutput represents a paired result or standalone named
// output from the client.
type ResponsesFunctionCallOutput struct {
	ID        string `json:"id,omitempty"`
	Type      string `json:"type"`              // always "function_call_output"
	CallID    string `json:"call_id,omitempty"` // links to the original function call, if any
	Name      string `json:"name,omitempty"`
	Namespace string `json:"namespace,omitempty"`
	Output    string `json:"output"`

	// OutputItems is populated when output is provided as Responses content
	// items instead of the string shorthand.
	OutputItems []ResponsesContent `json:"-"`
}

func (o *ResponsesFunctionCallOutput) UnmarshalJSON(data []byte) error {
	var aux struct {
		ID        string          `json:"id"`
		Type      string          `json:"type"`
		CallID    *string         `json:"call_id"`
		Name      string          `json:"name"`
		Namespace string          `json:"namespace"`
		Output    json.RawMessage `json:"output"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}

	if aux.Type == "custom_tool_call_output" {
		if aux.CallID == nil || strings.TrimSpace(*aux.CallID) == "" {
			return errors.New("custom tool output requires a non-empty call_id")
		}
		if len(aux.Output) == 0 || string(aux.Output) == "null" {
			return errors.New("custom tool output requires output")
		}
	}

	if aux.CallID != nil && strings.TrimSpace(*aux.CallID) == "" {
		return errors.New("function output call_id must not be empty")
	}
	if aux.CallID == nil && strings.TrimSpace(aux.Name) == "" {
		return errors.New("standalone function output is missing name")
	}
	*o = ResponsesFunctionCallOutput{ID: aux.ID, Type: aux.Type, Name: aux.Name, Namespace: aux.Namespace}
	if aux.CallID != nil {
		o.CallID = *aux.CallID
	}

	if len(aux.Output) == 0 {
		return nil
	}

	var output string
	if err := json.Unmarshal(aux.Output, &output); err == nil {
		o.Output = output
		return nil
	}

	var rawItems []json.RawMessage
	if err := json.Unmarshal(aux.Output, &rawItems); err != nil {
		return fmt.Errorf("output must be a string or array: %w", err)
	}

	o.OutputItems = make([]ResponsesContent, 0, len(rawItems))
	var outputText strings.Builder
	for i, raw := range rawItems {
		content, err := unmarshalResponsesContent(raw)
		if err != nil {
			return fmt.Errorf("output[%d]: %w", i, err)
		}
		o.OutputItems = append(o.OutputItems, content)

		switch v := content.(type) {
		case ResponsesTextContent:
			outputText.WriteString(v.Text)
		case ResponsesOutputTextContent:
			outputText.WriteString(v.Text)
		case ResponsesRefusalContent:
			outputText.WriteString(v.Refusal)
		}
	}
	o.Output = outputText.String()
	return nil
}

func (ResponsesFunctionCallOutput) responsesInputItem() {}

// ResponsesToolSearchCall is a tool_search_call input item.
type ResponsesToolSearchCall struct {
	ID        string                        `json:"id,omitempty"`
	Type      string                        `json:"type"` // always "tool_search_call"
	CallID    string                        `json:"call_id"`
	Execution string                        `json:"execution"` // always "client"
	Status    string                        `json:"status,omitempty"`
	Arguments api.ToolCallFunctionArguments `json:"arguments"`
}

func (ResponsesToolSearchCall) responsesInputItem() {}

// ResponsesToolSearchOutput is a tool_search_output input item.
type ResponsesToolSearchOutput struct {
	ID        string            `json:"id,omitempty"`
	Type      string            `json:"type"` // always "tool_search_output"
	CallID    string            `json:"call_id"`
	Execution string            `json:"execution"` // always "client"
	Status    string            `json:"status,omitempty"`
	Tools     []json.RawMessage `json:"tools"`
}

func (ResponsesToolSearchOutput) responsesInputItem() {}

// ResponsesReasoningInput represents a reasoning item passed back as input.
// This is used when the client sends previous reasoning back for context.
type ResponsesReasoningInput struct {
	ID               string                      `json:"id,omitempty"`
	Type             string                      `json:"type"` // always "reasoning"
	Summary          []ResponsesReasoningSummary `json:"summary,omitempty"`
	Content          []ResponsesReasoningContent `json:"content,omitempty"`
	EncryptedContent string                      `json:"encrypted_content,omitempty"`
}

func (ResponsesReasoningInput) responsesInputItem() {}

type ResponsesReasoningContent struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

func (c *ResponsesReasoningContent) UnmarshalJSON(data []byte) error {
	var part struct {
		Type string  `json:"type"`
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(data, &part); err != nil {
		return err
	}
	// Codex history can mix reasoning_text and text parts in the same item.
	if part.Type != "reasoning_text" && part.Type != "text" {
		return fmt.Errorf("unsupported reasoning content type %q", part.Type)
	}
	if part.Text == nil {
		return errors.New("reasoning content requires text")
	}
	*c = ResponsesReasoningContent{Type: part.Type, Text: *part.Text}
	return nil
}

func (r ResponsesReasoningInput) text() string {
	var parts []string
	for _, part := range r.Summary {
		parts = append(parts, part.Text)
	}
	for _, part := range r.Content {
		parts = append(parts, part.Text)
	}
	return strings.Join(parts, "\n")
}

// AgentMessageEnvelopeFormat is the routing prefix for converted agent
// messages; internal/proxy uses the same text (cross-pinned by tests).
const AgentMessageEnvelopeFormat = "Agent message from %q to %q:\n"

func agentMessageContent(author, recipient, content string) string {
	if author == "" && recipient == "" {
		return content
	}
	return fmt.Sprintf(AgentMessageEnvelopeFormat+"%s", author, recipient, content)
}

// ResponsesAgentMessageInput is a message passed between Codex agents in the
// multi-agent collaboration flow.
type ResponsesAgentMessageInput struct {
	ID        string             `json:"id,omitempty"`
	Type      string             `json:"type"` // always "agent_message"
	Author    string             `json:"author"`
	Recipient string             `json:"recipient"`
	Content   []ResponsesContent `json:"content"`
}

func (ResponsesAgentMessageInput) responsesInputItem() {}

func (m *ResponsesAgentMessageInput) UnmarshalJSON(data []byte) error {
	var aux struct {
		ID        string            `json:"id"`
		Type      string            `json:"type"`
		Author    string            `json:"author"`
		Recipient string            `json:"recipient"`
		Content   []json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	m.ID = aux.ID
	m.Type = aux.Type
	m.Author = aux.Author
	m.Recipient = aux.Recipient
	m.Content = make([]ResponsesContent, 0, len(aux.Content))
	for i, raw := range aux.Content {
		content, err := unmarshalResponsesContent(raw)
		if err != nil {
			return fmt.Errorf("content[%d]: %w", i, err)
		}
		m.Content = append(m.Content, content)
	}
	return nil
}

// unmarshalResponsesInputItem unmarshals a single input item from JSON.
func unmarshalResponsesInputItem(data []byte) (ResponsesInputItem, error) {
	var typeField struct {
		Type string `json:"type"`
		Role string `json:"role"`
	}
	if err := json.Unmarshal(data, &typeField); err != nil {
		return nil, err
	}

	// Handle shorthand message format: {"role": "...", "content": "..."}
	// When type is empty but role is present, treat as a message
	itemType := typeField.Type
	if itemType == "" && typeField.Role != "" {
		itemType = "message"
	}

	switch itemType {
	case "message":
		var msg ResponsesInputMessage
		if err := json.Unmarshal(data, &msg); err != nil {
			return nil, err
		}
		return msg, nil
	case "function_call":
		var fc ResponsesFunctionCall
		if err := json.Unmarshal(data, &fc); err != nil {
			return nil, err
		}
		return fc, nil
	case "custom_tool_call":
		var call struct {
			ResponsesFunctionCall
			Input *string `json:"input"`
		}
		if err := json.Unmarshal(data, &call); err != nil {
			return nil, err
		}
		if strings.TrimSpace(call.CallID) == "" {
			return nil, errors.New("custom tool call requires a non-empty call_id")
		}
		if strings.TrimSpace(call.Name) == "" {
			return nil, errors.New("custom tool call requires a non-empty name")
		}
		if call.Input == nil {
			return nil, errors.New("custom tool call requires input")
		}
		arguments, err := json.Marshal(map[string]string{"input": *call.Input})
		if err != nil {
			return nil, err
		}
		call.Type = "function_call"
		call.Arguments = string(arguments)
		return call.ResponsesFunctionCall, nil
	case "function_call_output", "custom_tool_call_output":
		var output ResponsesFunctionCallOutput
		if err := json.Unmarshal(data, &output); err != nil {
			return nil, err
		}
		output.Type = "function_call_output"
		return output, nil
	case "tool_search_call":
		var call ResponsesToolSearchCall
		if err := json.Unmarshal(data, &call); err != nil {
			return nil, err
		}
		return call, nil
	case "tool_search_output":
		var output ResponsesToolSearchOutput
		if err := json.Unmarshal(data, &output); err != nil {
			return nil, err
		}
		return output, nil
	case "reasoning":
		var reasoning ResponsesReasoningInput
		if err := json.Unmarshal(data, &reasoning); err != nil {
			return nil, err
		}
		return reasoning, nil
	case "web_search_call":
		var call ResponsesWebSearchCall
		if err := json.Unmarshal(data, &call); err != nil {
			return nil, err
		}
		return call, nil
	case "agent_message":
		var agentMessage ResponsesAgentMessageInput
		if err := json.Unmarshal(data, &agentMessage); err != nil {
			return nil, err
		}
		return agentMessage, nil
	case "compaction":
		var compaction ResponsesCompactionItem
		if err := json.Unmarshal(data, &compaction); err != nil {
			return nil, err
		}
		return compaction, nil
	case "compaction_trigger":
		var trigger ResponsesCompactionTrigger
		if err := json.Unmarshal(data, &trigger); err != nil {
			return nil, err
		}
		return trigger, nil
	default:
		if itemType == "" {
			return nil, fmt.Errorf("input item missing required 'type' field")
		}
		return nil, fmt.Errorf("unknown input item type: %q", itemType)
	}
}

// ResponsesInput can be either:
// - a string (equivalent to a text input with the user role)
// - an array of input items (see ResponsesInputItem)
type ResponsesInput struct {
	Text  string               // set if input was a plain string
	Items []ResponsesInputItem // set if input was an array
}

func (r *ResponsesInput) UnmarshalJSON(data []byte) error {
	// Try string first
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		r.Text = s
		return nil
	}

	// Otherwise, try array of input items
	var rawItems []json.RawMessage
	if err := json.Unmarshal(data, &rawItems); err != nil {
		return fmt.Errorf("input must be a string or array: %w", err)
	}

	r.Items = make([]ResponsesInputItem, 0, len(rawItems))
	for i, raw := range rawItems {
		item, err := unmarshalResponsesInputItem(raw)
		if err != nil {
			return fmt.Errorf("input[%d]: %w", i, err)
		}
		r.Items = append(r.Items, item)
	}

	return nil
}

type ResponsesReasoning struct {
	// originally: optional, default is per-model
	Effort string `json:"effort,omitempty"`

	// originally: deprecated, use `summary` instead. One of `auto`, `concise`, `detailed`
	GenerateSummary string `json:"generate_summary,omitempty"`

	// originally: optional, one of `auto`, `concise`, `detailed`
	Summary string `json:"summary,omitempty"`
}

type ResponsesTextFormat struct {
	Type   string          `json:"type"`             // "text", "json_object", "json_schema"
	Name   string          `json:"name,omitempty"`   // for json_schema
	Schema json.RawMessage `json:"schema,omitempty"` // for json_schema
	Strict *bool           `json:"strict,omitempty"` // for json_schema
}

type ResponsesText struct {
	Format *ResponsesTextFormat `json:"format,omitempty"`
}

// ResponsesToolFormat describes the input format of a custom tool.
type ResponsesToolFormat struct {
	Type       string `json:"type"` // "text" or "grammar"
	Syntax     string `json:"syntax,omitempty"`
	Definition string `json:"definition,omitempty"`
}

// ResponsesTool represents a tool in the Responses API format.
// Note: This differs from api.Tool which nests fields under "function".
type ResponsesTool struct {
	Type         string               `json:"type"` // "function", "custom", "namespace", "tool_search", or "web_search"
	Name         string               `json:"name,omitempty"`
	Description  *string              `json:"description,omitempty"`
	Strict       *bool                `json:"strict,omitempty"`
	Parameters   map[string]any       `json:"parameters,omitempty"`
	Format       *ResponsesToolFormat `json:"format,omitempty"`
	Execution    string               `json:"execution,omitempty"`
	DeferLoading *bool                `json:"defer_loading,omitempty"`

	// Tools carries a "namespace" declaration's member functions. The
	// Responses API groups related tools by domain under a namespace tool
	// whose nested tools array holds the real function definitions.
	Tools []ResponsesTool `json:"tools,omitempty"`
}

// UnmarshalJSON preserves numbers in the parameter schema until convertTool
// decodes it into api.ToolFunctionParameters.
func (t *ResponsesTool) UnmarshalJSON(data []byte) error {
	type plain ResponsesTool
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	return dec.Decode((*plain)(t))
}

type ResponsesRequest struct {
	Model string `json:"model"`

	// originally: optional, default is false
	// for us: not supported
	Background bool `json:"background"`

	// originally: optional `string | {id: string}`
	// for us: not supported
	Conversation json.RawMessage `json:"conversation"`

	// originally: string[]
	// for us: ignored
	Include []string `json:"include"`

	Input ResponsesInput `json:"input"`

	// optional, inserts a system message at the start of the conversation
	Instructions string `json:"instructions,omitempty"`

	// optional, maps to num_predict
	MaxOutputTokens *int `json:"max_output_tokens,omitempty"`

	Reasoning ResponsesReasoning `json:"reasoning"`

	// Think is an Ollama extension used when a model's native thinking control
	// cannot be represented exactly by OpenAI's string-valued reasoning effort.
	Think *api.ThinkValue `json:"think,omitempty"`

	// optional, default is 1.0
	Temperature *float64 `json:"temperature"`

	// optional, controls output format (e.g. json_schema)
	Text *ResponsesText `json:"text,omitempty"`

	// optional, default is 1.0
	TopP *float64 `json:"top_p"`

	// optional, default is `"disabled"`
	Truncation *string `json:"truncation"`

	Tools []ResponsesTool `json:"tools,omitempty"`

	// TODO(drifkin): tool_choice is not supported. We could support "none" by not
	// passing tools, but the other controls like `"required"` cannot be generally
	// supported.

	// optional, default is false
	Stream *bool `json:"stream,omitempty"`
}

// FromResponsesRequest converts a ResponsesRequest to api.ChatRequest.
// An optional thinking descriptor preserves model-defined effort names for rendering.
func FromResponsesRequest(r ResponsesRequest, thinking ...*model.Thinking) (*api.ChatRequest, error) {
	var messages []api.Message
	availableTools := responsesRequestTools(r)

	// Add instructions as system message if present
	if r.Instructions != "" {
		messages = append(messages, api.Message{
			Role:    "system",
			Content: r.Instructions,
		})
	}

	// Handle simple string input
	if r.Input.Text != "" {
		messages = append(messages, api.Message{
			Role:    "user",
			Content: r.Input.Text,
		})
	}

	// Handle array of input items
	// Track pending reasoning to merge with the next assistant message
	var pendingThinking string
	flushThinking := func() {
		if pendingThinking == "" {
			return
		}
		if len(messages) > 0 && messages[len(messages)-1].Role == "assistant" && len(messages[len(messages)-1].ToolCalls) > 0 {
			last := &messages[len(messages)-1]
			if last.Thinking != "" {
				last.Thinking += "\n"
			}
			last.Thinking += pendingThinking
		} else {
			messages = append(messages, api.Message{Role: "assistant", Thinking: pendingThinking})
		}
		pendingThinking = ""
	}

	for i, item := range r.Input.Items {
		switch v := item.(type) {
		case ResponsesInputMessage:
			if v.Role != "assistant" {
				flushThinking()
			}
		case ResponsesReasoningInput, ResponsesWebSearchCall, ResponsesFunctionCall, ResponsesToolSearchCall:
			// These items can carry the preceding reasoning.
		default:
			flushThinking()
		}
		switch v := item.(type) {
		case ResponsesReasoningInput:
			// Preserve both readable fields. Another provider's encrypted_content
			// is opaque and must not be interpreted as plaintext reasoning.
			if text := v.text(); text != "" {
				if pendingThinking != "" {
					pendingThinking += "\n"
				}
				pendingThinking += text
			}
		case ResponsesAgentMessageInput:
			content, images, err := convertResponsesContent(v.Content)
			if err != nil {
				return nil, err
			}
			messages = append(messages, api.Message{
				Role:    "user",
				Content: agentMessageContent(v.Author, v.Recipient, content),
				Images:  images,
			})
		case ResponsesInputMessage:
			msg, err := convertInputMessage(v)
			if err != nil {
				return nil, err
			}
			// If this is an assistant message, attach pending thinking
			if msg.Role == "assistant" && pendingThinking != "" {
				msg.Thinking = pendingThinking
				pendingThinking = ""
			}
			// Responses may replay an assistant message between a function_call and
			// its function_call_output. Keep those items in one Chat assistant message
			// so the tool result immediately follows the call it answers.
			var outputCallID string
			if i+1 < len(r.Input.Items) {
				if output, ok := r.Input.Items[i+1].(ResponsesFunctionCallOutput); ok {
					outputCallID = output.CallID
				}
			}
			if msg.Role == "assistant" && outputCallID != "" && len(messages) > 0 {
				lastMsg := &messages[len(messages)-1]
				if lastMsg.Role == "assistant" && len(lastMsg.ToolCalls) > 0 {
					merged := false
					for _, call := range lastMsg.ToolCalls {
						if call.ID != outputCallID {
							continue
						}
						if lastMsg.Content != "" && msg.Content != "" {
							lastMsg.Content += "\n"
						}
						lastMsg.Content += msg.Content
						lastMsg.Images = append(lastMsg.Images, msg.Images...)
						if msg.Thinking != "" {
							if lastMsg.Thinking != "" {
								lastMsg.Thinking += "\n"
							}
							lastMsg.Thinking += msg.Thinking
						}
						merged = true
						break
					}
					if merged {
						continue
					}
				}
			}
			messages = append(messages, msg)
		case ResponsesFunctionCall:
			// Convert function call to assistant message with tool calls
			var args api.ToolCallFunctionArguments
			if v.Arguments != "" {
				if err := json.Unmarshal([]byte(v.Arguments), &args); err != nil {
					return nil, fmt.Errorf("failed to parse function call arguments: %w", err)
				}
			}
			namespace, name := v.Namespace, v.Name
			if namespace == "" {
				if matchedNamespace, matchedName := responsesToolCallName(availableTools, name); matchedNamespace != "" {
					namespace, name = matchedNamespace, matchedName
				}
			}
			toolCall := api.ToolCall{
				ID: v.CallID,
				Function: api.ToolCallFunction{
					Name:      qualifyNamespaceToolName(namespace, name),
					Arguments: args,
				},
			}

			messages = appendResponseToolCall(messages, toolCall, &pendingThinking)
		case ResponsesFunctionCallOutput:
			content := v.Output
			var images []api.ImageData
			if len(v.OutputItems) > 0 {
				var err error
				content, images, err = convertResponsesContent(v.OutputItems)
				if err != nil {
					return nil, err
				}
			}
			message := api.Message{
				Role:       "tool",
				Content:    content,
				Images:     images,
				ToolCallID: v.CallID,
			}
			if v.CallID == "" {
				message.ToolName = qualifyNamespaceToolName(v.Namespace, v.Name)
			}
			messages = append(messages, message)
		case ResponsesToolSearchCall:
			messages = appendResponseToolCall(messages, api.ToolCall{
				ID: v.CallID,
				Function: api.ToolCallFunction{
					Name:      "tool_search",
					Arguments: v.Arguments,
				},
			}, &pendingThinking)
		case ResponsesToolSearchOutput:
			tools := v.Tools
			if tools == nil {
				tools = []json.RawMessage{}
			}
			tools, err := modelToolSearchTools(tools)
			if err != nil {
				return nil, err
			}
			content, err := json.Marshal(tools)
			if err != nil {
				return nil, fmt.Errorf("failed to encode tool search output: %w", err)
			}
			messages = append(messages, api.Message{
				Role:       "tool",
				Content:    string(content),
				ToolName:   "tool_search",
				ToolCallID: v.CallID,
			})
		case ResponsesWebSearchCall:
			// Built-in tool calls are history metadata. The assistant message
			// that follows carries the model-visible result of the prior search.
		case ResponsesCompactionItem:
			return nil, errors.New("compaction items must be expanded before Responses conversion")
		case ResponsesCompactionTrigger:
			return nil, errors.New("compaction_trigger must be handled before Responses conversion")
		}
	}

	flushThinking()

	options := make(map[string]any)

	if r.Temperature != nil {
		options["temperature"] = *r.Temperature
	}

	if r.TopP != nil {
		options["top_p"] = *r.TopP
	}

	if r.MaxOutputTokens != nil {
		options["num_predict"] = *r.MaxOutputTokens
	}

	think := r.Think
	if think != nil {
		if !think.IsValid() {
			return nil, fmt.Errorf("invalid think value")
		}
		if len(thinking) == 0 || !thinking[0].Valid() {
			if err := api.ValidateLegacyThinking(think); err != nil {
				return nil, err
			}
		}
	} else {
		converted, err := ThinkingFromReasoningEffort(r.Reasoning.Effort, thinking...)
		if err != nil {
			return nil, err
		}
		think = converted
	}

	// Convert tools from Responses API format to api.Tool format
	var tools []api.Tool
	hasWebSearch := HasWebSearchTool(r.Tools)
	hasToolSearch := HasToolSearchTool(r.Tools)
	for _, t := range r.Tools {
		if isWebSearchTool(t) {
			tools = append(tools, WebSearchFunctionTool())
			continue
		}
		if isToolSearchTool(t) {
			if t.Execution != "" && t.Execution != "client" {
				return nil, fmt.Errorf("tool_search execution %q is not supported; use client execution", t.Execution)
			}
			tool, err := ToolSearchFunctionTool(t)
			if err != nil {
				return nil, err
			}
			tools = append(tools, tool)
			continue
		}
		expanded, err := convertTools(t)
		if err != nil {
			return nil, err
		}
		for _, tool := range expanded {
			// The built-in tool owns this name. Keeping a user-declared function
			// with the same name makes a model call ambiguous.
			if (hasWebSearch && tool.Function.Name == "web_search") ||
				(hasToolSearch && tool.Function.Name == "tool_search") {
				continue
			}
			tools = append(tools, tool)
		}
	}

	// Handle text format (e.g. json_schema)
	var format json.RawMessage
	if r.Text != nil && r.Text.Format != nil {
		switch r.Text.Format.Type {
		case "json_object":
			format = json.RawMessage(`"json"`)
		case "json_schema":
			if r.Text.Format.Schema != nil {
				format = r.Text.Format.Schema
			}
		}
	}

	var truncate *bool
	if r.Truncation != nil {
		switch *r.Truncation {
		case "auto":
			t := true
			truncate = &t
		case "disabled":
			t := false
			truncate = &t
		default:
			return nil, fmt.Errorf("unknown truncation strategy: %q", *r.Truncation)
		}
	} else {
		t := false
		truncate = &t
	}

	return &api.ChatRequest{
		Model:    r.Model,
		Messages: messages,
		Options:  options,
		Tools:    tools,
		Format:   format,
		Think:    think,
		Truncate: truncate,
	}, nil
}

func appendResponseToolCall(messages []api.Message, toolCall api.ToolCall, pendingThinking *string) []api.Message {
	if len(messages) > 0 && messages[len(messages)-1].Role == "assistant" {
		last := &messages[len(messages)-1]
		last.ToolCalls = append(last.ToolCalls, toolCall)
		if *pendingThinking != "" {
			if last.Thinking != "" {
				last.Thinking += "\n"
			}
			last.Thinking += *pendingThinking
			*pendingThinking = ""
		}
		return messages
	}

	msg := api.Message{Role: "assistant", ToolCalls: []api.ToolCall{toolCall}}
	if *pendingThinking != "" {
		msg.Thinking = *pendingThinking
		*pendingThinking = ""
	}
	return append(messages, msg)
}

func isWebSearchTool(t ResponsesTool) bool { return t.Type == "web_search" }

func isToolSearchTool(t ResponsesTool) bool { return t.Type == "tool_search" }

// HasWebSearchTool reports whether a request declares the built-in Responses
// web-search tool.
func HasWebSearchTool(tools []ResponsesTool) bool {
	for _, tool := range tools {
		if isWebSearchTool(tool) {
			return true
		}
	}
	return false
}

// HasToolSearchTool reports whether tools include tool_search.
func HasToolSearchTool(tools []ResponsesTool) bool {
	for _, tool := range tools {
		if isToolSearchTool(tool) {
			return true
		}
	}
	return false
}

// ToolSearchFunctionTool converts a tool_search declaration to an api.Tool.
func ToolSearchFunctionTool(t ResponsesTool) (api.Tool, error) {
	t.Type = "function"
	t.Name = "tool_search"
	return convertTool(t)
}

// WebSearchFunctionTool returns the web search function declaration.
func WebSearchFunctionTool() api.Tool {
	properties := api.NewToolPropertiesMap()
	properties.Set("query", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "The search query."})
	return api.Tool{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "web_search",
			Description: "Search the web for current information.",
			Parameters: api.ToolFunctionParameters{
				Type:       "object",
				Required:   []string{"query"},
				Properties: properties,
			},
		},
	}
}

// convertTools converts one Responses API tool declaration to api.Tools.
func convertTools(t ResponsesTool) ([]api.Tool, error) {
	if t.Type != "namespace" {
		tool, err := convertTool(t)
		if err != nil {
			return nil, err
		}
		return []api.Tool{tool}, nil
	}

	var tools []api.Tool
	for _, member := range t.Tools {
		expanded, err := convertTools(member)
		if err != nil {
			return nil, err
		}
		for i := range expanded {
			expanded[i].Function.Name = qualifyNamespaceToolName(t.Name, expanded[i].Function.Name)
		}
		tools = append(tools, expanded...)
	}
	return tools, nil
}

func qualifyNamespaceToolName(namespace, member string) string {
	if namespace == "" || member == "" {
		return member
	}
	if strings.HasPrefix(member, namespace+".") || strings.HasPrefix(member, namespace+"_") {
		return member
	}
	if strings.HasPrefix(member, "_") {
		return namespace + member
	}
	return namespace + "." + member
}

func responsesToolCallName(tools []ResponsesTool, qualified string) (namespace, name string) {
	for _, tool := range tools {
		if tool.Type != "namespace" || tool.Name == "" {
			continue
		}
		for _, member := range tool.Tools {
			if member.Type == "namespace" {
				continue
			}
			native := qualifyNamespaceToolName(tool.Name, member.Name)
			dotted := tool.Name + "." + member.Name
			colon := tool.Name + ":" + member.Name
			if native == qualified || dotted == qualified || colon == qualified {
				return tool.Name, member.Name
			}
		}
	}
	return "", qualified
}

// responsesToolCallNameAndType resolves a qualified internal tool name to the
// client-visible namespace and name and returns the declaration's tool type.
func responsesToolCallNameAndType(tools []ResponsesTool, qualified string) (namespace, name, toolType string) {
	namespace, name = responsesToolCallName(tools, qualified)
	for _, tool := range tools {
		if tool.Type == "namespace" {
			if tool.Name != namespace {
				continue
			}
			for _, member := range tool.Tools {
				if member.Type == "namespace" {
					continue
				}
				if member.Name == name {
					return namespace, name, member.Type
				}
			}
			continue
		}
		if namespace == "" && tool.Name == name {
			return namespace, name, tool.Type
		}
	}
	return namespace, name, ""
}

func responsesCustomToolInput(args api.ToolCallFunctionArguments) string {
	if value, ok := args.Get("input"); ok {
		if input, ok := value.(string); ok {
			return input
		}
		if encoded, err := json.Marshal(value); err == nil {
			return string(encoded)
		}
		return fmt.Sprint(value)
	}
	if args.Len() == 0 {
		return ""
	}
	encoded, err := json.Marshal(args)
	if err != nil {
		return ""
	}
	return string(encoded)
}

// modelToolSearchTools flattens namespace members.
func modelToolSearchTools(tools []json.RawMessage) ([]json.RawMessage, error) {
	flattened := make([]json.RawMessage, 0, len(tools))
	for _, raw := range tools {
		var tool struct {
			Type  string            `json:"type"`
			Name  string            `json:"name"`
			Tools []json.RawMessage `json:"tools"`
		}
		if err := json.Unmarshal(raw, &tool); err != nil {
			return nil, fmt.Errorf("failed to decode tool search result: %w", err)
		}
		if tool.Type != "namespace" {
			flattened = append(flattened, raw)
			continue
		}
		if tool.Name == "" {
			return nil, fmt.Errorf("tool search namespace is missing a name")
		}

		for _, rawMember := range tool.Tools {
			var member map[string]json.RawMessage
			if err := json.Unmarshal(rawMember, &member); err != nil {
				return nil, fmt.Errorf("failed to decode tool search namespace %q member: %w", tool.Name, err)
			}
			var name string
			if err := json.Unmarshal(member["name"], &name); err != nil || name == "" {
				return nil, fmt.Errorf("tool search namespace %q has a member without a name", tool.Name)
			}
			qualifiedName, err := json.Marshal(tool.Name + "." + name)
			if err != nil {
				return nil, fmt.Errorf("failed to encode tool search namespace %q member name: %w", tool.Name, err)
			}
			member["name"] = qualifiedName
			encoded, err := json.Marshal(member)
			if err != nil {
				return nil, fmt.Errorf("failed to encode tool search namespace %q member: %w", tool.Name, err)
			}
			flattened = append(flattened, encoded)
		}
	}
	return flattened, nil
}

func responsesRequestTools(r ResponsesRequest) []ResponsesTool {
	tools := append([]ResponsesTool(nil), r.Tools...)
	for _, item := range r.Input.Items {
		output, ok := item.(ResponsesToolSearchOutput)
		if !ok {
			continue
		}
		for _, raw := range output.Tools {
			var tool ResponsesTool
			if err := json.Unmarshal(raw, &tool); err == nil {
				tools = append(tools, tool)
			}
		}
	}
	return tools
}

func convertTool(t ResponsesTool) (api.Tool, error) {
	var description string
	if t.Description != nil {
		description = *t.Description
	}

	// Custom tools accept freeform text. The internal function-calling protocol
	// carries that text as a single string argument named "input".
	if t.Type == "custom" {
		properties := api.NewToolPropertiesMap()
		properties.Set("input", api.ToolProperty{
			Type:        api.PropertyType{"string"},
			Description: "The raw input for the custom tool.",
		})
		return api.Tool{
			Type: "function",
			Function: api.ToolFunction{
				Name:        t.Name,
				Description: description,
				Parameters: api.ToolFunctionParameters{
					Type:       "object",
					Required:   []string{"input"},
					Properties: properties,
				},
			},
		}, nil
	}

	// Convert parameters from map[string]any to api.ToolFunctionParameters
	var params api.ToolFunctionParameters
	if t.Parameters != nil {
		// Marshal and unmarshal to convert
		b, err := json.Marshal(t.Parameters)
		if err != nil {
			return api.Tool{}, fmt.Errorf("failed to marshal tool parameters: %w", err)
		}
		if err := json.Unmarshal(b, &params); err != nil {
			return api.Tool{}, fmt.Errorf("failed to unmarshal tool parameters: %w", err)
		}
	}

	return api.Tool{
		Type: t.Type,
		Function: api.ToolFunction{
			Name:        t.Name,
			Description: description,
			Parameters:  params,
		},
	}, nil
}

func convertInputMessage(m ResponsesInputMessage) (api.Message, error) {
	content, images, err := convertResponsesContent(m.Content)
	if err != nil {
		return api.Message{}, err
	}

	return api.Message{
		Role:    m.Role,
		Content: content,
		Images:  images,
	}, nil
}

func convertResponsesContent(contents []ResponsesContent) (string, []api.ImageData, error) {
	var content string
	var images []api.ImageData

	for i, c := range contents {
		switch v := c.(type) {
		case ResponsesTextContent:
			content += v.Text
		case ResponsesOutputTextContent:
			content += v.Text
		case ResponsesRefusalContent:
			content += v.Refusal
		case ResponsesEncryptedContent:
			content += v.EncryptedContent
		case ResponsesImageContent:
			if v.ImageURL == "" {
				if strings.TrimSpace(v.FileID) != "" {
					content += "\n\n" + responsesUnavailableImageNotice + "\n\n"
					continue
				}
				return "", nil, fmt.Errorf("content[%d]: image input requires image_url as a base64 data URL", i)
			}
			img, err := decodeImageURL(v.ImageURL)
			if err != nil {
				return "", nil, err
			}
			images = append(images, img)
		case ResponsesFileContent:
			// TODO(drifkin): support inlining text-only file_data when it is safe
			// to decode and of a reasonable size
			return "", nil, fmt.Errorf("file inputs are not currently supported")
		}
	}

	return content, images, nil
}

// Response types for the Responses API

// ResponsesTextField represents the text output configuration in the response.
type ResponsesTextField struct {
	Format ResponsesTextFormat `json:"format"`
}

// ResponsesReasoningOutput represents reasoning configuration in the response.
type ResponsesReasoningOutput struct {
	Effort  *string `json:"effort,omitempty"`
	Summary *string `json:"summary,omitempty"`
}

// ResponsesError represents an error in the response.
type ResponsesError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// ResponsesIncompleteDetails represents details about why a response was incomplete.
type ResponsesIncompleteDetails struct {
	Reason string `json:"reason"`
}

// ResponsesResponse is a Responses API response. TopP and Temperature are nil
// (null) when the request left them to the model's defaults.
type ResponsesResponse struct {
	ID                 string                      `json:"id"`
	Object             string                      `json:"object"`
	CreatedAt          int64                       `json:"created_at"`
	CompletedAt        *int64                      `json:"completed_at"`
	Status             string                      `json:"status"`
	IncompleteDetails  *ResponsesIncompleteDetails `json:"incomplete_details"`
	Model              string                      `json:"model"`
	PreviousResponseID *string                     `json:"previous_response_id"`
	Instructions       *string                     `json:"instructions"`
	Output             []ResponsesOutputItem       `json:"output"`
	Error              *ResponsesError             `json:"error"`
	Tools              []ResponsesTool             `json:"tools"`
	ToolChoice         any                         `json:"tool_choice"`
	Truncation         string                      `json:"truncation"`
	ParallelToolCalls  bool                        `json:"parallel_tool_calls"`
	Text               ResponsesTextField          `json:"text"`
	TopP               *float64                    `json:"top_p"`
	PresencePenalty    float64                     `json:"presence_penalty"`
	FrequencyPenalty   float64                     `json:"frequency_penalty"`
	TopLogprobs        int                         `json:"top_logprobs"`
	Temperature        *float64                    `json:"temperature"`
	Reasoning          *ResponsesReasoningOutput   `json:"reasoning"`
	Usage              *ResponsesUsage             `json:"usage"`
	MaxOutputTokens    *int                        `json:"max_output_tokens"`
	MaxToolCalls       *int                        `json:"max_tool_calls"`
	Store              bool                        `json:"store"`
	Background         bool                        `json:"background"`
	ServiceTier        string                      `json:"service_tier"`
	Metadata           map[string]any              `json:"metadata"`
	SafetyIdentifier   *string                     `json:"safety_identifier"`
	PromptCacheKey     *string                     `json:"prompt_cache_key"`
}

type ResponsesOutputItem struct {
	ID        string                    `json:"id"`
	Type      string                    `json:"type"` // "message", "function_call", "tool_search_call", or "reasoning"
	Status    string                    `json:"status,omitempty"`
	Role      string                    `json:"role,omitempty"`      // for message
	Content   []ResponsesOutputContent  `json:"content,omitempty"`   // for message
	CallID    string                    `json:"call_id,omitempty"`   // for function_call or tool_search_call
	Name      string                    `json:"name,omitempty"`      // for function_call
	Namespace string                    `json:"namespace,omitempty"` // for namespaced function_call
	Execution string                    `json:"execution,omitempty"` // for tool_search_call
	Arguments any                       `json:"arguments,omitempty"` // string for function_call, object for tool_search_call
	Input     string                    `json:"input,omitempty"`     // for custom_tool_call
	Action    *ResponsesWebSearchAction `json:"action,omitempty"`    // for web_search_call

	// Reasoning fields
	Summary          []ResponsesReasoningSummary `json:"summary,omitempty"`           // for reasoning
	EncryptedContent string                      `json:"encrypted_content,omitempty"` // for reasoning
}

// ResponsesWebSearchCall is the native output item emitted for an executed
// built-in web search. It is intentionally separate from function calls: the
// internal web_search function is never exposed through the Responses API.
type ResponsesWebSearchCall struct {
	ID     string                    `json:"id"`
	Type   string                    `json:"type"` // always "web_search_call"
	Status string                    `json:"status"`
	Action *ResponsesWebSearchAction `json:"action,omitempty"`
}

func (ResponsesWebSearchCall) responsesInputItem() {}

type ResponsesWebSearchAction struct {
	Type  string `json:"type"` // always "search"
	Query string `json:"query"`
}

// WebSearchCallOutputItem converts a web search call into the generic output
// item used by non-streaming Responses responses.
func WebSearchCallOutputItem(call ResponsesWebSearchCall) ResponsesOutputItem {
	return ResponsesOutputItem{
		ID:     call.ID,
		Type:   call.Type,
		Status: call.Status,
		Action: call.Action,
	}
}

type ResponsesReasoningSummary struct {
	Type string `json:"type"` // "summary_text"
	Text string `json:"text"`
}

type ResponsesOutputContent struct {
	Type        string `json:"type"` // "output_text"
	Text        string `json:"text"`
	Annotations []any  `json:"annotations"`
	Logprobs    []any  `json:"logprobs"`
}

type ResponsesInputTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type ResponsesOutputTokensDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
}

type ResponsesUsage struct {
	InputTokens         int                          `json:"input_tokens"`
	OutputTokens        int                          `json:"output_tokens"`
	TotalTokens         int                          `json:"total_tokens"`
	InputTokensDetails  ResponsesInputTokensDetails  `json:"input_tokens_details"`
	OutputTokensDetails ResponsesOutputTokensDetails `json:"output_tokens_details"`
}

func intValue(v *int) int {
	if v == nil {
		return 0
	}
	return *v
}

// ToolCallOutputItems converts api tool calls into Responses output items,
// preserving custom tool calls and namespace declarations from the request.
func ToolCallOutputItems(responseID string, toolCalls []api.ToolCall, request ResponsesRequest) []ResponsesOutputItem {
	converted := ToToolCalls(toolCalls)
	availableTools := responsesRequestTools(request)
	output := make([]ResponsesOutputItem, 0, len(converted))
	for i, tc := range converted {
		if HasToolSearchTool(request.Tools) && tc.Function.Name == "tool_search" {
			output = append(output, ResponsesOutputItem{
				ID:        fmt.Sprintf("tsc_%s_%d", responseID, i),
				Type:      "tool_search_call",
				Status:    "completed",
				CallID:    tc.ID,
				Execution: "client",
				Arguments: toolSearchArguments(tc.Function.Arguments),
			})
			continue
		}
		namespace, name, toolType := responsesToolCallNameAndType(availableTools, tc.Function.Name)
		if toolType == "custom" {
			output = append(output, ResponsesOutputItem{
				ID:        fmt.Sprintf("ctc_%s_%d", responseID, i),
				Type:      "custom_tool_call",
				Status:    "completed",
				CallID:    tc.ID,
				Namespace: namespace,
				Name:      name,
				Input:     responsesCustomToolInput(toolCalls[i].Function.Arguments),
			})
			continue
		}
		output = append(output, ResponsesOutputItem{
			ID:        fmt.Sprintf("fc_%s_%d", responseID, i),
			Type:      "function_call",
			Status:    "completed",
			CallID:    tc.ID,
			Namespace: namespace,
			Name:      name,
			Arguments: tc.Function.Arguments,
		})
	}
	return output
}

// ToResponse converts an api.ChatResponse to a Responses API response.
// The request is used to echo back request parameters in the response; a
// caller that knows the model's resolved sampling defaults sets them on the
// request so the response reports what ran.
func ToResponse(model, responseID, itemID string, chatResponse api.ChatResponse, request ResponsesRequest) ResponsesResponse {
	var output []ResponsesOutputItem

	// Add reasoning item if thinking is present
	if chatResponse.Message.Thinking != "" {
		output = append(output, ResponsesOutputItem{
			ID:   fmt.Sprintf("rs_%s", responseID),
			Type: "reasoning",
			Summary: []ResponsesReasoningSummary{
				{
					Type: "summary_text",
					Text: chatResponse.Message.Thinking,
				},
			},
			EncryptedContent: chatResponse.Message.Thinking, // Plain text for now
		})
	}

	// Preserve an empty assistant message when there is no text or tool call.
	if chatResponse.Message.Content != "" || len(chatResponse.Message.ToolCalls) == 0 {
		output = append(output, ResponsesOutputItem{
			ID:     itemID,
			Type:   "message",
			Status: "completed",
			Role:   "assistant",
			Content: []ResponsesOutputContent{
				{
					Type:        "output_text",
					Text:        chatResponse.Message.Content,
					Annotations: []any{},
					Logprobs:    []any{},
				},
			},
		})
	}

	if len(chatResponse.Message.ToolCalls) > 0 {
		output = append(output, ToolCallOutputItems(responseID, chatResponse.Message.ToolCalls, request)...)
	}

	var instructions *string
	if request.Instructions != "" {
		instructions = &request.Instructions
	}

	// Build truncation with default
	truncation := "disabled"
	if request.Truncation != nil {
		truncation = *request.Truncation
	}

	tools := request.Tools
	if tools == nil {
		tools = []ResponsesTool{}
	}

	text := ResponsesTextField{
		Format: ResponsesTextFormat{Type: "text"},
	}
	if request.Text != nil && request.Text.Format != nil {
		text.Format = *request.Text.Format
	}

	// Build reasoning output from request
	var reasoning *ResponsesReasoningOutput
	if request.Reasoning.Effort != "" || request.Reasoning.Summary != "" {
		reasoning = &ResponsesReasoningOutput{}
		if request.Reasoning.Effort != "" {
			reasoning.Effort = &request.Reasoning.Effort
		}
		if request.Reasoning.Summary != "" {
			reasoning.Summary = &request.Reasoning.Summary
		}
	}

	return ResponsesResponse{
		ID:                 responseID,
		Object:             "response",
		CreatedAt:          chatResponse.CreatedAt.Unix(),
		CompletedAt:        nil, // Set by middleware when writing final response
		Status:             "completed",
		IncompleteDetails:  nil, // Only populated if response incomplete
		Model:              model,
		PreviousResponseID: nil, // Not supported
		Instructions:       instructions,
		Output:             output,
		Error:              nil, // Only populated on failure
		Tools:              tools,
		ToolChoice:         "auto", // Default value
		Truncation:         truncation,
		ParallelToolCalls:  true, // Default value
		Text:               text,
		TopP:               request.TopP,
		PresencePenalty:    0, // Default value
		FrequencyPenalty:   0, // Default value
		TopLogprobs:        0, // Default value
		Temperature:        request.Temperature,
		Reasoning:          reasoning,
		Usage: &ResponsesUsage{
			InputTokens:        chatResponse.PromptEvalCount,
			OutputTokens:       chatResponse.EvalCount,
			TotalTokens:        chatResponse.PromptEvalCount + chatResponse.EvalCount,
			InputTokensDetails: ResponsesInputTokensDetails{CachedTokens: intValue(chatResponse.PromptEvalCachedCount)},
			// TODO(drifkin): wire through the actual values
			OutputTokensDetails: ResponsesOutputTokensDetails{ReasoningTokens: 0},
		},
		MaxOutputTokens:  request.MaxOutputTokens,
		MaxToolCalls:     nil,   // Not supported
		Store:            false, // We don't store responses
		Background:       request.Background,
		ServiceTier:      "default", // Default value
		Metadata:         map[string]any{},
		SafetyIdentifier: nil, // Not supported
		PromptCacheKey:   nil, // Not supported
	}
}

func toolSearchArguments(arguments string) json.RawMessage {
	if !json.Valid([]byte(arguments)) {
		return json.RawMessage(`{}`)
	}
	return json.RawMessage(arguments)
}

// Streaming events: <https://platform.openai.com/docs/api-reference/responses-streaming>

// ResponsesStreamEvent represents a single Server-Sent Event for the Responses API.
type ResponsesStreamEvent struct {
	Event string // The event type (e.g., "response.created")
	Data  any    // The event payload (will be JSON-marshaled)
}

// ResponsesStreamConverter converts api.ChatResponse objects to Responses API
// streaming events. It maintains state across multiple calls to handle the
// streaming event sequence correctly. Do not copy it after the first use.
type ResponsesStreamConverter struct {
	// Configuration (immutable after creation)
	responseID string
	itemID     string
	model      string
	request    ResponsesRequest

	// State tracking (mutated across Process calls)
	firstWrite      bool
	createdAt       int64
	outputIndex     int
	contentIndex    int
	contentStarted  bool
	accumulatedText strings.Builder
	sequenceNumber  int
	terminated      bool

	// Reasoning/thinking state
	accumulatedThinking strings.Builder
	reasoningItemID     string
	reasoningStarted    bool

	// Items completed before the final message, in streamed output-index order.
	completedItems []any

	// A server-side search reserves its output index before execution finishes.
	webSearchCall        *ResponsesWebSearchCall
	webSearchOutputIndex int
}

// newEvent creates a ResponsesStreamEvent with the sequence number included in the data.
func (c *ResponsesStreamConverter) newEvent(eventType string, data map[string]any) ResponsesStreamEvent {
	data["type"] = eventType
	data["sequence_number"] = c.sequenceNumber
	c.sequenceNumber++
	return ResponsesStreamEvent{
		Event: eventType,
		Data:  data,
	}
}

// NewResponsesStreamConverter creates a new converter with the given
// configuration. As with ToResponse, the request's sampling settings are
// reported, null when left to the model's defaults.
func NewResponsesStreamConverter(responseID, itemID, model string, request ResponsesRequest) *ResponsesStreamConverter {
	return &ResponsesStreamConverter{
		responseID: responseID,
		itemID:     itemID,
		model:      model,
		request:    request,
		firstWrite: true,
		createdAt:  time.Now().Unix(),
	}
}

// Process takes a ChatResponse and returns the events that should be emitted.
// Events are returned in order. The caller is responsible for serializing
// and sending these events.
func (c *ResponsesStreamConverter) Process(r api.ChatResponse) []ResponsesStreamEvent {
	if c.terminated {
		return nil
	}
	var events []ResponsesStreamEvent

	hasToolCalls := len(r.Message.ToolCalls) > 0
	hasThinking := r.Message.Thinking != ""

	// First chunk - emit initial events
	if c.firstWrite {
		c.firstWrite = false
		// Prefer the server timestamp from the first response. The constructor
		// timestamp also covers callers that build stream events without Process.
		if !r.CreatedAt.IsZero() {
			c.createdAt = r.CreatedAt.Unix()
		}
		events = append(events, c.createResponseCreatedEvent())
		events = append(events, c.createResponseInProgressEvent())
	}

	// Handle reasoning/thinking (before other content)
	if hasThinking {
		events = append(events, c.processThinking(r.Message.Thinking)...)
	}

	if r.Message.Content != "" {
		events = append(events, c.processTextContent(r.Message.Content)...)
	}

	if hasToolCalls {
		events = append(events, c.processToolCalls(r.Message.ToolCalls)...)
	}

	// Done - emit closing events
	if r.Done {
		events = append(events, c.processCompletion(r)...)
		c.terminated = true
	}

	return events
}

// buildResponseObject creates a full response object with all required fields for streaming events.
func (c *ResponsesStreamConverter) buildResponseObject(status string, output []any, usage map[string]any) map[string]any {
	var instructions any = nil
	if c.request.Instructions != "" {
		instructions = c.request.Instructions
	}

	truncation := "disabled"
	if c.request.Truncation != nil {
		truncation = *c.request.Truncation
	}

	tools := c.request.Tools
	if tools == nil {
		tools = []ResponsesTool{}
	}

	textFormat := map[string]any{"type": "text"}
	if c.request.Text != nil && c.request.Text.Format != nil {
		textFormat = map[string]any{
			"type": c.request.Text.Format.Type,
		}
		if c.request.Text.Format.Name != "" {
			textFormat["name"] = c.request.Text.Format.Name
		}
		if c.request.Text.Format.Schema != nil {
			textFormat["schema"] = c.request.Text.Format.Schema
		}
		if c.request.Text.Format.Strict != nil {
			textFormat["strict"] = *c.request.Text.Format.Strict
		}
	}

	var reasoning any = nil
	if c.request.Reasoning.Effort != "" || c.request.Reasoning.Summary != "" {
		r := map[string]any{}
		if c.request.Reasoning.Effort != "" {
			r["effort"] = c.request.Reasoning.Effort
		} else {
			r["effort"] = nil
		}
		if c.request.Reasoning.Summary != "" {
			r["summary"] = c.request.Reasoning.Summary
		} else {
			r["summary"] = nil
		}
		reasoning = r
	}

	return map[string]any{
		"id":                   c.responseID,
		"object":               "response",
		"created_at":           c.createdAt,
		"completed_at":         nil,
		"status":               status,
		"incomplete_details":   nil,
		"model":                c.model,
		"previous_response_id": nil,
		"instructions":         instructions,
		"output":               output,
		"error":                nil,
		"tools":                tools,
		"tool_choice":          "auto",
		"truncation":           truncation,
		"parallel_tool_calls":  true,
		"text":                 map[string]any{"format": textFormat},
		"top_p":                c.request.TopP,
		"presence_penalty":     0,
		"frequency_penalty":    0,
		"top_logprobs":         0,
		"temperature":          c.request.Temperature,
		"reasoning":            reasoning,
		"usage":                usage,
		"max_output_tokens":    c.request.MaxOutputTokens,
		"max_tool_calls":       nil,
		"store":                false,
		"background":           c.request.Background,
		"service_tier":         "default",
		"metadata":             map[string]any{},
		"safety_identifier":    nil,
		"prompt_cache_key":     nil,
	}
}

func (c *ResponsesStreamConverter) createResponseCreatedEvent() ResponsesStreamEvent {
	return c.newEvent("response.created", map[string]any{
		"response": c.buildResponseObject("in_progress", []any{}, nil),
	})
}

func (c *ResponsesStreamConverter) createResponseInProgressEvent() ResponsesStreamEvent {
	return c.newEvent("response.in_progress", map[string]any{
		"response": c.buildResponseObject("in_progress", []any{}, nil),
	})
}

func (c *ResponsesStreamConverter) processThinking(thinking string) []ResponsesStreamEvent {
	var events []ResponsesStreamEvent

	// Start reasoning item if not started
	if !c.reasoningStarted {
		// A preceding text item must close before reasoning uses the next
		// output index; text after the reasoning starts a new message item.
		events = append(events, c.FinishMessageItem()...)

		c.reasoningStarted = true
		c.reasoningItemID = "rs_" + rand.Text()

		events = append(events, c.newEvent("response.output_item.added", map[string]any{
			"output_index": c.outputIndex,
			"item": map[string]any{
				"id":      c.reasoningItemID,
				"type":    "reasoning",
				"summary": []any{},
			},
		}))
	}

	// Accumulate thinking
	c.accumulatedThinking.WriteString(thinking)

	// Emit delta
	events = append(events, c.newEvent("response.reasoning_summary_text.delta", map[string]any{
		"item_id":       c.reasoningItemID,
		"output_index":  c.outputIndex,
		"summary_index": 0,
		"delta":         thinking,
	}))

	// TODO(drifkin): consider adding
	// [`response.reasoning_text.delta`](https://platform.openai.com/docs/api-reference/responses-streaming/response/reasoning_text/delta),
	// but need to do additional research to understand how it's used and how
	// widely supported it is

	return events
}

func (c *ResponsesStreamConverter) finishReasoning() []ResponsesStreamEvent {
	if !c.reasoningStarted {
		return nil
	}

	itemID := c.reasoningItemID
	thinking := c.accumulatedThinking.String()
	outputIndex := c.outputIndex
	item := map[string]any{
		"id":                itemID,
		"type":              "reasoning",
		"summary":           []map[string]any{{"type": "summary_text", "text": thinking}},
		"encrypted_content": thinking,
	}
	c.completedItems = append(c.completedItems, item)
	c.accumulatedThinking.Reset()
	c.reasoningItemID = ""
	c.reasoningStarted = false
	c.outputIndex++

	events := []ResponsesStreamEvent{
		c.newEvent("response.reasoning_summary_text.done", map[string]any{
			"item_id":       itemID,
			"output_index":  outputIndex,
			"summary_index": 0,
			"text":          thinking,
		}),
		c.newEvent("response.output_item.done", map[string]any{
			"output_index": outputIndex,
			"item":         item,
		}),
	}
	return events
}

func (c *ResponsesStreamConverter) processToolCalls(toolCalls []api.ToolCall) []ResponsesStreamEvent {
	events := c.finishReasoning()
	// A preceding text item must close before a tool uses the next output index.
	events = append(events, c.FinishMessageItem()...)
	return append(events, c.emitFunctionCallEvents(toolCalls)...)
}

// emitFunctionCallEvents emits function_call stream events for the given tool
// calls, stores them for the final output, and advances the output index.
func (c *ResponsesStreamConverter) emitFunctionCallEvents(toolCalls []api.ToolCall) []ResponsesStreamEvent {
	var events []ResponsesStreamEvent
	converted := ToToolCalls(toolCalls)
	availableTools := responsesRequestTools(c.request)

	for i, tc := range converted {
		outputIndex := c.outputIndex + i
		if HasToolSearchTool(c.request.Tools) && tc.Function.Name == "tool_search" {
			itemID := fmt.Sprintf("tsc_%s_%d", rand.Text(), i)
			arguments := toolSearchArguments(tc.Function.Arguments)
			item := map[string]any{
				"id":        itemID,
				"type":      "tool_search_call",
				"status":    "completed",
				"call_id":   tc.ID,
				"execution": "client",
				"arguments": arguments,
			}
			c.completedItems = append(c.completedItems, item)
			events = append(events,
				c.newEvent("response.output_item.added", map[string]any{
					"output_index": outputIndex,
					"item": map[string]any{
						"id":        itemID,
						"type":      "tool_search_call",
						"status":    "in_progress",
						"call_id":   tc.ID,
						"execution": "client",
						"arguments": json.RawMessage(`{}`),
					},
				}),
				c.newEvent("response.output_item.done", map[string]any{
					"output_index": outputIndex,
					"item":         item,
				}),
			)
			continue
		}
		namespace, name, toolType := responsesToolCallNameAndType(availableTools, tc.Function.Name)
		if toolType == "custom" {
			ctcItemID := fmt.Sprintf("ctc_%s_%d", rand.Text(), i)
			input := responsesCustomToolInput(toolCalls[i].Function.Arguments)
			toolCallItem := map[string]any{
				"id":      ctcItemID,
				"type":    "custom_tool_call",
				"status":  "completed",
				"call_id": tc.ID,
				"name":    name,
				"input":   input,
			}
			if namespace != "" {
				toolCallItem["namespace"] = namespace
			}
			c.completedItems = append(c.completedItems, toolCallItem)

			inProgressItem := map[string]any{
				"id":      ctcItemID,
				"type":    "custom_tool_call",
				"status":  "in_progress",
				"call_id": tc.ID,
				"name":    name,
				"input":   "",
			}
			if namespace != "" {
				inProgressItem["namespace"] = namespace
			}
			events = append(events,
				c.newEvent("response.output_item.added", map[string]any{
					"output_index": outputIndex,
					"item":         inProgressItem,
				}),
				c.newEvent("response.custom_tool_call_input.delta", map[string]any{
					"item_id":      ctcItemID,
					"output_index": outputIndex,
					"delta":        input,
				}),
				c.newEvent("response.custom_tool_call_input.done", map[string]any{
					"item_id":      ctcItemID,
					"output_index": outputIndex,
					"input":        input,
				}),
				c.newEvent("response.output_item.done", map[string]any{
					"output_index": outputIndex,
					"item":         toolCallItem,
				}),
			)
			continue
		}
		fcItemID := fmt.Sprintf("fc_%s_%d", rand.Text(), i)

		toolCallItem := map[string]any{
			"id":        fcItemID,
			"type":      "function_call",
			"status":    "completed",
			"call_id":   tc.ID,
			"name":      name,
			"arguments": tc.Function.Arguments,
		}
		if namespace != "" {
			toolCallItem["namespace"] = namespace
		}
		c.completedItems = append(c.completedItems, toolCallItem)

		inProgressItem := map[string]any{
			"id":        fcItemID,
			"type":      "function_call",
			"status":    "in_progress",
			"call_id":   tc.ID,
			"name":      name,
			"arguments": "",
		}
		if namespace != "" {
			inProgressItem["namespace"] = namespace
		}
		events = append(events,
			c.newEvent("response.output_item.added", map[string]any{
				"output_index": outputIndex,
				"item":         inProgressItem,
			}),
			c.newEvent("response.function_call_arguments.delta", map[string]any{
				"item_id":      fcItemID,
				"output_index": outputIndex,
				"delta":        tc.Function.Arguments,
			}),
			c.newEvent("response.function_call_arguments.done", map[string]any{
				"item_id":      fcItemID,
				"output_index": outputIndex,
				"arguments":    tc.Function.Arguments,
			}),
			c.newEvent("response.output_item.done", map[string]any{
				"output_index": outputIndex,
				"item":         toolCallItem,
			}),
		)
	}
	c.outputIndex += len(converted)
	return events
}

// StartWebSearchCall emits the events that precede a server-side search and
// reserves its position in the response output.
func (c *ResponsesStreamConverter) StartWebSearchCall(call ResponsesWebSearchCall) (int, []ResponsesStreamEvent) {
	events := c.finishReasoning()
	outputIndex := c.outputIndex
	c.outputIndex++
	c.webSearchCall = &call
	c.webSearchOutputIndex = outputIndex
	events = append(events,
		c.newEvent("response.output_item.added", map[string]any{
			"output_index": outputIndex,
			"item": map[string]any{
				"id": call.ID, "type": "web_search_call", "status": "in_progress",
				"action": map[string]any{"type": call.Action.Type, "query": call.Action.Query},
			},
		}),
		c.newEvent("response.web_search_call.in_progress", map[string]any{
			"item_id": call.ID, "output_index": outputIndex,
		}),
		c.newEvent("response.web_search_call.searching", map[string]any{
			"item_id": call.ID, "output_index": outputIndex,
		}),
	)
	return outputIndex, events
}

// FinishWebSearchCall emits the events that follow a successful server-side search.
func (c *ResponsesStreamConverter) FinishWebSearchCall(call ResponsesWebSearchCall, outputIndex int) []ResponsesStreamEvent {
	c.webSearchCall = nil
	item := webSearchCallMap(call)
	c.completedItems = append(c.completedItems, item)
	return []ResponsesStreamEvent{
		c.newEvent("response.web_search_call.completed", map[string]any{
			"item_id": call.ID, "output_index": outputIndex,
		}),
		c.newEvent("response.output_item.done", map[string]any{
			"output_index": outputIndex,
			"item":         item,
		}),
	}
}

// ResponseFailed closes open output items and ends the response, preserving
// partial output and the supplied error/usage metadata. Late failures are ignored.
func (c *ResponsesStreamConverter) ResponseFailed(details map[string]any) []ResponsesStreamEvent {
	if c.terminated {
		return nil
	}
	// A failure can arrive before the first model chunk.
	events := c.Process(api.ChatResponse{})
	events = append(events, c.finishReasoning()...)
	events = append(events, c.finishMessageItem("incomplete")...)
	if c.webSearchCall != nil {
		item := webSearchCallMap(*c.webSearchCall)
		item["status"] = "failed"
		c.completedItems = append(c.completedItems, item)
		events = append(events, c.newEvent("response.output_item.done", map[string]any{
			"output_index": c.webSearchOutputIndex,
			"item":         item,
		}))
		c.webSearchCall = nil
	}
	output := c.buildFinalOutput()
	response := c.buildResponseObject("failed", output, nil)
	for key, value := range details {
		response[key] = value
	}
	response["output"] = output
	c.terminated = true
	return append(events, c.newEvent("response.failed", map[string]any{"response": response}))
}

func webSearchCallMap(call ResponsesWebSearchCall) map[string]any {
	item := map[string]any{
		"id": call.ID, "type": "web_search_call", "status": call.Status,
	}
	if call.Action != nil {
		item["action"] = map[string]any{"type": call.Action.Type, "query": call.Action.Query}
	}
	return item
}

// FinishMessageItem closes the current text message item (if one was started)
// and reserves its place in the final output. This allows pre-search content
// to be emitted as a distinct message item before web_search_call events.
func (c *ResponsesStreamConverter) FinishMessageItem() []ResponsesStreamEvent {
	return c.finishMessageItem("completed")
}

func (c *ResponsesStreamConverter) finishMessageItem(status string) []ResponsesStreamEvent {
	if !c.contentStarted {
		return nil
	}

	c.contentStarted = false
	text := c.accumulatedText.String()
	c.accumulatedText.Reset()
	c.contentIndex = 0

	itemID := c.itemID
	item := map[string]any{
		"id":     itemID,
		"type":   "message",
		"status": status,
		"role":   "assistant",
		"content": []map[string]any{{
			"type":        "output_text",
			"text":        text,
			"annotations": []any{},
			"logprobs":    []any{},
		}},
	}
	c.completedItems = append(c.completedItems, item)
	outputIndex := c.outputIndex
	c.outputIndex++
	c.itemID = fmt.Sprintf("msg_%s_%d", strings.TrimPrefix(c.responseID, "resp_"), c.outputIndex)

	return []ResponsesStreamEvent{
		c.newEvent("response.output_text.done", map[string]any{
			"item_id":       itemID,
			"output_index":  outputIndex,
			"content_index": 0,
			"text":          text,
			"logprobs":      []any{},
		}),
		c.newEvent("response.content_part.done", map[string]any{
			"item_id":       itemID,
			"output_index":  outputIndex,
			"content_index": 0,
			"part": map[string]any{
				"type":        "output_text",
				"text":        text,
				"annotations": []any{},
				"logprobs":    []any{},
			},
		}),
		c.newEvent("response.output_item.done", map[string]any{
			"output_index": outputIndex,
			"item":         item,
		}),
	}
}

// EmitFunctionCallItems emits client-provided tool calls from the web-search
// wrapper, closing any open reasoning item first.
func (c *ResponsesStreamConverter) EmitFunctionCallItems(toolCalls []api.ToolCall) []ResponsesStreamEvent {
	return append(c.finishReasoning(), c.emitFunctionCallEvents(toolCalls)...)
}

func (c *ResponsesStreamConverter) processTextContent(content string) []ResponsesStreamEvent {
	var events []ResponsesStreamEvent

	// Finish reasoning first if it was started
	events = append(events, c.finishReasoning()...)

	// Emit output item and content part for first text content
	if !c.contentStarted {
		c.contentStarted = true

		// response.output_item.added
		events = append(events, c.newEvent("response.output_item.added", map[string]any{
			"output_index": c.outputIndex,
			"item": map[string]any{
				"id":      c.itemID,
				"type":    "message",
				"status":  "in_progress",
				"role":    "assistant",
				"content": []any{},
			},
		}))

		// response.content_part.added
		events = append(events, c.newEvent("response.content_part.added", map[string]any{
			"item_id":       c.itemID,
			"output_index":  c.outputIndex,
			"content_index": c.contentIndex,
			"part": map[string]any{
				"type":        "output_text",
				"text":        "",
				"annotations": []any{},
				"logprobs":    []any{},
			},
		}))
	}

	// Accumulate text
	c.accumulatedText.WriteString(content)

	// Emit content delta
	events = append(events, c.newEvent("response.output_text.delta", map[string]any{
		"item_id":       c.itemID,
		"output_index":  c.outputIndex,
		"content_index": 0,
		"delta":         content,
		"logprobs":      []any{},
	}))

	return events
}

func (c *ResponsesStreamConverter) buildFinalOutput() []any {
	output := append([]any{}, c.completedItems...)
	if c.contentStarted {
		// Add message item if we had text content
		output = append(output, map[string]any{
			"id":     c.itemID,
			"type":   "message",
			"status": "completed",
			"role":   "assistant",
			"content": []map[string]any{{
				"type":        "output_text",
				"text":        c.accumulatedText.String(),
				"annotations": []any{},
				"logprobs":    []any{},
			}},
		})
	}

	return output
}

func (c *ResponsesStreamConverter) processCompletion(r api.ChatResponse) []ResponsesStreamEvent {
	var events []ResponsesStreamEvent

	// Finish reasoning if not done
	events = append(events, c.finishReasoning()...)

	if c.contentStarted {
		text := c.accumulatedText.String()
		// response.output_text.done
		events = append(events, c.newEvent("response.output_text.done", map[string]any{
			"item_id":       c.itemID,
			"output_index":  c.outputIndex,
			"content_index": 0,
			"text":          text,
			"logprobs":      []any{},
		}))

		// response.content_part.done
		events = append(events, c.newEvent("response.content_part.done", map[string]any{
			"item_id":       c.itemID,
			"output_index":  c.outputIndex,
			"content_index": 0,
			"part": map[string]any{
				"type":        "output_text",
				"text":        text,
				"annotations": []any{},
				"logprobs":    []any{},
			},
		}))

		// response.output_item.done
		events = append(events, c.newEvent("response.output_item.done", map[string]any{
			"output_index": c.outputIndex,
			"item": map[string]any{
				"id":     c.itemID,
				"type":   "message",
				"status": "completed",
				"role":   "assistant",
				"content": []map[string]any{{
					"type":        "output_text",
					"text":        text,
					"annotations": []any{},
					"logprobs":    []any{},
				}},
			},
		}))
	}

	// response.completed
	usage := map[string]any{
		"input_tokens":  r.PromptEvalCount,
		"output_tokens": r.EvalCount,
		"total_tokens":  r.PromptEvalCount + r.EvalCount,
		"input_tokens_details": map[string]any{
			"cached_tokens": intValue(r.PromptEvalCachedCount),
		},
		"output_tokens_details": map[string]any{
			"reasoning_tokens": 0,
		},
	}
	response := c.buildResponseObject("completed", c.buildFinalOutput(), usage)
	response["completed_at"] = time.Now().Unix()
	events = append(events, c.newEvent("response.completed", map[string]any{
		"response": response,
	}))

	return events
}

func GenerateResponseID() string {
	return "resp_" + rand.Text()
}

func GenerateMessageID() string {
	return "msg_" + rand.Text()
}
