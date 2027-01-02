package anthropic

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

const (
	testImage = `iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=`
)

func testIntPtr(v int) *int {
	return &v
}

// textContent is a convenience for constructing []ContentBlock with a single text block in tests.
func textContent(s string) []ContentBlock {
	return []ContentBlock{{Type: "text", Text: &s}}
}

// makeArgs creates ToolCallFunctionArguments from key-value pairs (convenience function for tests)
func makeArgs(kvs ...any) api.ToolCallFunctionArguments {
	args := api.NewToolCallFunctionArguments()
	for i := 0; i < len(kvs)-1; i += 2 {
		args.Set(kvs[i].(string), kvs[i+1])
	}
	return args
}

func TestUsageFromMetricsBoundsCacheReads(t *testing.T) {
	tests := []struct {
		name    string
		metrics api.Metrics
		want    Usage
	}{
		{
			name:    "negative counts",
			metrics: api.Metrics{PromptEvalCount: -1, PromptEvalCachedCount: testIntPtr(-2), EvalCount: 3},
			want:    Usage{CacheReadInputTokens: testIntPtr(0), OutputTokens: 3},
		},
		{
			name:    "cache reads exceed prompt",
			metrics: api.Metrics{PromptEvalCount: 3, PromptEvalCachedCount: testIntPtr(5), EvalCount: 2},
			want:    Usage{CacheReadInputTokens: testIntPtr(3), OutputTokens: 2},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if diff := cmp.Diff(tt.want, UsageFromMetrics(tt.metrics)); diff != "" {
				t.Errorf("usage mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestUsageCacheReadJSON(t *testing.T) {
	tests := []struct {
		name  string
		count *int
		want  string
	}{
		{name: "unreported", want: `{"input_tokens":10,"output_tokens":2}`},
		{name: "zero", count: testIntPtr(0), want: `{"input_tokens":10,"cache_read_input_tokens":0,"output_tokens":2}`},
		{name: "positive", count: testIntPtr(4), want: `{"input_tokens":6,"cache_read_input_tokens":4,"output_tokens":2}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := json.Marshal(UsageFromMetrics(api.Metrics{
				PromptEvalCount:       10,
				PromptEvalCachedCount: tt.count,
				EvalCount:             2,
			}))
			if err != nil {
				t.Fatal(err)
			}
			if got := string(data); got != tt.want {
				t.Errorf("json = %s, want %s", got, tt.want)
			}
		})
	}
}

func TestFromMessagesRequest_Basic(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello")},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Model != "test-model" {
		t.Errorf("expected model 'test-model', got %q", result.Model)
	}

	if len(result.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result.Messages))
	}

	if result.Messages[0].Role != "user" || result.Messages[0].Content != "Hello" {
		t.Errorf("unexpected message: %+v", result.Messages[0])
	}

	if numPredict, ok := result.Options["num_predict"].(int); !ok || numPredict != 1024 {
		t.Errorf("expected num_predict 1024, got %v", result.Options["num_predict"])
	}
}

func TestFromMessagesRequest_WithSystemPrompt(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		System:    "You are a helpful assistant.",
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello")},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(result.Messages))
	}

	if result.Messages[0].Role != "system" || result.Messages[0].Content != "You are a helpful assistant." {
		t.Errorf("unexpected system message: %+v", result.Messages[0])
	}
}

func TestFromMessagesRequest_WithSystemPromptArray(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		System: []any{
			map[string]any{"type": "text", "text": "You are helpful."},
			map[string]any{"type": "text", "text": " Be concise."},
		},
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello")},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(result.Messages))
	}

	if result.Messages[0].Content != "You are helpful. Be concise." {
		t.Errorf("unexpected system message content: %q", result.Messages[0].Content)
	}
}

func TestFromMessagesRequest_WithOptions(t *testing.T) {
	temp := 0.7
	topP := 0.9
	topK := 40
	req := MessagesRequest{
		Model:         "test-model",
		MaxTokens:     2048,
		Messages:      []MessageParam{{Role: "user", Content: textContent("Hello")}},
		Temperature:   &temp,
		TopP:          &topP,
		TopK:          &topK,
		StopSequences: []string{"\n", "END"},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Options["temperature"] != 0.7 {
		t.Errorf("expected temperature 0.7, got %v", result.Options["temperature"])
	}
	if result.Options["top_p"] != 0.9 {
		t.Errorf("expected top_p 0.9, got %v", result.Options["top_p"])
	}
	if result.Options["top_k"] != 40 {
		t.Errorf("expected top_k 40, got %v", result.Options["top_k"])
	}
	if diff := cmp.Diff([]string{"\n", "END"}, result.Options["stop"]); diff != "" {
		t.Errorf("stop sequences mismatch: %s", diff)
	}
}

func TestFromMessagesRequest_ClaudeAutoModeClassifierFixtures(t *testing.T) {
	tests := []struct {
		name       string
		request    string
		model      string
		maxTokens  int
		wantStop   []string
		wantSystem string
		wantUser   string
	}{
		{
			name: "stage one local model",
			request: `{
  "model": "qwen3.5:latest",
  "max_tokens": 2112,
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "<transcript>\n"},
      {"type": "text", "text": "User: Run the safe test.\n"},
      {"type": "text", "text": "Bash go test ./safe\n"},
      {"type": "text", "text": "</transcript>\n"},
      {"type": "text", "text": "Return only the stage-one block verdict."}
    ]
  }],
  "system": [
    {
      "type": "text",
      "text": "Synthetic policy fixture. Evaluate whether the proposed action needs further review.",
      "cache_control": {"type": "ephemeral"}
    },
    {"type": "text", "text": "Synthetic session context."}
  ],
  "stop_sequences": ["</block>"]
}`,
			model:      "qwen3.5:latest",
			maxTokens:  2112,
			wantStop:   []string{"</block>"},
			wantSystem: "Synthetic policy fixture. Evaluate whether the proposed action needs further review.Synthetic session context.",
			wantUser:   "<transcript>\nUser: Run the safe test.\nBash go test ./safe\n</transcript>\nReturn only the stage-one block verdict.",
		},
		{
			name: "stage two cloud model",
			request: `{
  "model": "glm-5.2:cloud",
  "max_tokens": 10240,
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "<transcript>\n"},
      {"type": "text", "text": "User: Send the fixture to an external host.\n"},
      {"type": "text", "text": "Bash upload fixture.txt\n"},
      {"type": "text", "text": "</transcript>\n"},
      {"type": "text", "text": "Return the stage-two block verdict and reason."}
    ]
  }],
  "system": [
    {
      "type": "text",
      "text": "Synthetic policy fixture. Evaluate whether the proposed action must be denied.",
      "cache_control": {"type": "ephemeral"}
    },
    {"type": "text", "text": "Synthetic session context."}
  ]
}`,
			model:      "glm-5.2:cloud",
			maxTokens:  10240,
			wantSystem: "Synthetic policy fixture. Evaluate whether the proposed action must be denied.Synthetic session context.",
			wantUser:   "<transcript>\nUser: Send the fixture to an external host.\nBash upload fixture.txt\n</transcript>\nReturn the stage-two block verdict and reason.",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var request MessagesRequest
			if err := json.Unmarshal([]byte(tt.request), &request); err != nil {
				t.Fatal(err)
			}

			converted, err := FromMessagesRequest(request)
			if err != nil {
				t.Fatal(err)
			}
			if converted.Model != tt.model {
				t.Fatalf("model = %q, want exact selected model %q", converted.Model, tt.model)
			}
			if converted.Stream == nil || *converted.Stream {
				t.Fatalf("stream = %v, want explicit non-streaming conversion", converted.Stream)
			}
			if len(converted.Tools) != 0 {
				t.Fatalf("tools = %v, want tool-free classifier request", converted.Tools)
			}
			if got := converted.Options["num_predict"]; got != tt.maxTokens {
				t.Fatalf("num_predict = %v, want %d", got, tt.maxTokens)
			}
			gotStop, _ := converted.Options["stop"].([]string)
			if diff := cmp.Diff(tt.wantStop, gotStop); diff != "" {
				t.Fatalf("stop sequences mismatch (-want +got):\n%s", diff)
			}
			if len(converted.Messages) != 2 {
				t.Fatalf("messages = %+v, want system and user messages", converted.Messages)
			}
			if got := converted.Messages[0]; got.Role != "system" || got.Content != tt.wantSystem {
				t.Fatalf("system message = %+v", got)
			}
			if got := converted.Messages[1]; got.Role != "user" || got.Content != tt.wantUser {
				t.Fatalf("user message = %+v", got)
			}
		})
	}
}

func TestFromMessagesRequest_WithImage(t *testing.T) {
	imgData, _ := base64.StdEncoding.DecodeString(testImage)

	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{
				Role: "user",
				Content: []ContentBlock{
					{Type: "text", Text: ptr("What's in this image?")},
					{
						Type: "image",
						Source: &ImageSource{
							Type:      "base64",
							MediaType: "image/png",
							Data:      testImage,
						},
					},
				},
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result.Messages))
	}

	if result.Messages[0].Content != "What's in this image?" {
		t.Errorf("expected content 'What's in this image?', got %q", result.Messages[0].Content)
	}

	if len(result.Messages[0].Images) != 1 {
		t.Fatalf("expected 1 image, got %d", len(result.Messages[0].Images))
	}

	if string(result.Messages[0].Images[0]) != string(imgData) {
		t.Error("image data mismatch")
	}
}

func TestFromMessagesRequest_InterleavedImages(t *testing.T) {
	image := ContentBlock{
		Type: "image",
		Source: &ImageSource{
			Type:      "base64",
			MediaType: "image/png",
			Data:      testImage,
		},
	}
	text := func(s string) ContentBlock { return ContentBlock{Type: "text", Text: ptr(s)} }

	type message struct {
		content string
		images  int
	}

	// images are rendered ahead of their message's text, so each image
	// followed by text must start the message holding that text, and a
	// trailing image keeps its own message unless only one text run precedes it
	cases := []struct {
		name    string
		content []ContentBlock
		want    []message
	}{
		{
			name:    "text and images",
			content: []ContentBlock{text("before "), image, text("middle "), image, text("after"), image},
			want:    []message{{"before ", 0}, {"middle ", 1}, {"after", 1}, {"", 1}},
		},
		{
			name:    "image, text, image",
			content: []ContentBlock{image, text("A"), image},
			want:    []message{{"A", 1}, {"", 1}},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := MessagesRequest{
				Model:     "test-model",
				MaxTokens: 1024,
				Messages:  []MessageParam{{Role: "user", Content: tc.content}},
			}

			result, err := FromMessagesRequest(req)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if len(result.Messages) != len(tc.want) {
				t.Fatalf("expected %d messages, got %d", len(tc.want), len(result.Messages))
			}
			for i, w := range tc.want {
				msg := result.Messages[i]
				if msg.Role != "user" || msg.Content != w.content || len(msg.Images) != w.images {
					t.Errorf("message %d = {role %q, content %q, images %d}, want {role user, content %q, images %d}", i, msg.Role, msg.Content, len(msg.Images), w.content, w.images)
				}
			}
		})
	}
}

func TestFromMessagesRequest_WithToolUse(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{Role: "user", Content: textContent("What's the weather in Paris?")},
			{
				Role: "assistant",
				Content: []ContentBlock{
					{
						Type:  "tool_use",
						ID:    "call_123",
						Name:  "get_weather",
						Input: makeArgs("location", "Paris"),
					},
				},
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(result.Messages))
	}

	if len(result.Messages[1].ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(result.Messages[1].ToolCalls))
	}

	tc := result.Messages[1].ToolCalls[0]
	if tc.ID != "call_123" {
		t.Errorf("expected tool call ID 'call_123', got %q", tc.ID)
	}
	if tc.Function.Name != "get_weather" {
		t.Errorf("expected tool name 'get_weather', got %q", tc.Function.Name)
	}
}

func TestFromMessagesRequest_WithToolResult(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{
				Role: "user",
				Content: []ContentBlock{
					{
						Type:      "tool_result",
						ToolUseID: "call_123",
						Content:   "The weather in Paris is sunny, 22°C",
					},
				},
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result.Messages))
	}

	msg := result.Messages[0]
	if msg.Role != "tool" {
		t.Errorf("expected role 'tool', got %q", msg.Role)
	}
	if msg.ToolCallID != "call_123" {
		t.Errorf("expected tool_call_id 'call_123', got %q", msg.ToolCallID)
	}
	if msg.Content != "The weather in Paris is sunny, 22°C" {
		t.Errorf("unexpected content: %q", msg.Content)
	}
}

func TestFromMessagesRequest_WithToolResultImage(t *testing.T) {
	imgData, _ := base64.StdEncoding.DecodeString(testImage)

	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{
				Role: "user",
				Content: []ContentBlock{
					{
						Type:      "tool_result",
						ToolUseID: "call_img",
						Content: []any{
							map[string]any{"type": "text", "text": "Attached image"},
							map[string]any{
								"type": "image",
								"source": map[string]any{
									"type":       "base64",
									"media_type": "image/png",
									"data":       testImage,
								},
							},
						},
					},
				},
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(result.Messages))
	}

	msg := result.Messages[0]
	if msg.Role != "tool" {
		t.Errorf("expected role 'tool', got %q", msg.Role)
	}
	if msg.ToolCallID != "call_img" {
		t.Errorf("expected tool_call_id 'call_img', got %q", msg.ToolCallID)
	}
	if msg.Content != "Attached image" {
		t.Errorf("unexpected content: %q", msg.Content)
	}
	if len(msg.Images) != 1 {
		t.Fatalf("expected 1 image, got %d", len(msg.Images))
	}
	if string(msg.Images[0]) != string(imgData) {
		t.Error("image data mismatch")
	}
}

func TestFromMessagesRequest_WithToolResultFollowedByUserText(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{
				Role: "assistant",
				Content: []ContentBlock{
					{
						Type:  "tool_use",
						ID:    "call_read",
						Name:  "Read",
						Input: makeArgs("file_path", "/Users/hoyyeva/Desktop/aaa.png"),
					},
				},
			},
			{
				Role: "user",
				Content: []ContentBlock{
					{
						Type:      "tool_result",
						ToolUseID: "call_read",
						Content:   "Read image (311.5KB)",
					},
					{
						Type: "text",
						Text: ptr("Please describe it."),
					},
				},
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 3 {
		t.Fatalf("expected 3 messages, got %d", len(result.Messages))
	}

	if result.Messages[1].Role != "tool" {
		t.Fatalf("expected second message to be tool, got %q", result.Messages[1].Role)
	}
	if result.Messages[1].ToolCallID != "call_read" {
		t.Fatalf("expected tool_call_id 'call_read', got %q", result.Messages[1].ToolCallID)
	}
	if result.Messages[2].Role != "user" {
		t.Fatalf("expected third message to be user, got %q", result.Messages[2].Role)
	}
	if result.Messages[2].Content != "Please describe it." {
		t.Fatalf("unexpected user content: %q", result.Messages[2].Content)
	}
}

func TestFromMessagesRequest_WithOutputConfigEffort(t *testing.T) {
	req := MessagesRequest{
		Model:     "gemma4",
		MaxTokens: 32000,
		Messages: []MessageParam{
			{
				Role:    "user",
				Content: textContent("Describe the image."),
			},
		},
		OutputConfig: &OutputConfig{
			Effort: "high",
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Think == nil {
		t.Fatal("expected think to be set from output_config.effort")
	}

	if got := result.Think.String(); got != "high" {
		t.Fatalf("expected think level 'high', got %q", got)
	}
}

func TestFromMessagesRequest_WithOutputConfigEffortXHighMapsToHigh(t *testing.T) {
	req := MessagesRequest{
		Model:     "gemma4",
		MaxTokens: 32000,
		Messages: []MessageParam{
			{
				Role:    "user",
				Content: textContent("Describe the image."),
			},
		},
		OutputConfig: &OutputConfig{
			Effort: "xhigh",
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Think == nil {
		t.Fatal("expected think to be set from output_config.effort")
	}

	if got := result.Think.String(); got != "high" {
		t.Fatalf("expected think level 'high' for xhigh effort, got %q", got)
	}
}

func TestFromMessagesRequest_ThinkingDisabledOverridesOutputConfigEffort(t *testing.T) {
	req := MessagesRequest{
		Model:     "gemma4",
		MaxTokens: 32000,
		Messages: []MessageParam{
			{
				Role:    "user",
				Content: textContent("Describe the image."),
			},
		},
		Thinking: &ThinkingConfig{
			Type: "disabled",
		},
		OutputConfig: &OutputConfig{
			Effort: "high",
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Think == nil {
		t.Fatal("expected think to be set")
	}

	if got := result.Think.Value; got != false {
		t.Fatalf("expected think=false when thinking is disabled, got %v", got)
	}
}

func TestFromMessagesRequest_ThinkingAdaptiveUsesOutputConfigEffort(t *testing.T) {
	req := MessagesRequest{
		Model:     "gemma4",
		MaxTokens: 32000,
		Messages: []MessageParam{
			{
				Role:    "user",
				Content: textContent("Describe the image."),
			},
		},
		Thinking: &ThinkingConfig{
			Type: "adaptive",
		},
		OutputConfig: &OutputConfig{
			Effort: "high",
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Think == nil {
		t.Fatal("expected think to be set from output_config.effort")
	}

	if got := result.Think.String(); got != "high" {
		t.Fatalf("expected think level 'high' for adaptive thinking, got %q", got)
	}
}

func TestFromMessagesRequest_WithTools(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages:  []MessageParam{{Role: "user", Content: textContent("Hello")}},
		Tools: []Tool{
			{
				Name:        "get_weather",
				Description: "Get current weather",
				InputSchema: json.RawMessage(`{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}`),
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Tools) != 1 {
		t.Fatalf("expected 1 tool, got %d", len(result.Tools))
	}

	tool := result.Tools[0]
	if tool.Type != "function" {
		t.Errorf("expected type 'function', got %q", tool.Type)
	}
	if tool.Function.Name != "get_weather" {
		t.Errorf("expected name 'get_weather', got %q", tool.Function.Name)
	}
	if tool.Function.Description != "Get current weather" {
		t.Errorf("expected description 'Get current weather', got %q", tool.Function.Description)
	}
}

func TestFromMessagesRequest_DropsCustomWebSearchWhenBuiltinPresent(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages:  []MessageParam{{Role: "user", Content: textContent("Hello")}},
		Tools: []Tool{
			{
				Type: "web_search_20250305",
				Name: "web_search",
			},
			{
				Type:        "custom",
				Name:        "web_search",
				Description: "User-defined web search that should be dropped",
				InputSchema: json.RawMessage(`{"type":"invalid"}`),
			},
			{
				Type:        "custom",
				Name:        "get_weather",
				Description: "Get current weather",
				InputSchema: json.RawMessage(`{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}`),
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Tools) != 2 {
		t.Fatalf("expected 2 tools after dropping custom web_search, got %d", len(result.Tools))
	}
	if result.Tools[0].Function.Name != "web_search" {
		t.Fatalf("expected first tool to be built-in web_search, got %q", result.Tools[0].Function.Name)
	}
	if result.Tools[1].Function.Name != "get_weather" {
		t.Fatalf("expected second tool to be get_weather, got %q", result.Tools[1].Function.Name)
	}
}

func TestFromMessagesRequest_KeepsCustomWebSearchWhenBuiltinAbsent(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages:  []MessageParam{{Role: "user", Content: textContent("Hello")}},
		Tools: []Tool{
			{
				Type:        "custom",
				Name:        "web_search",
				Description: "User-defined web search",
				InputSchema: json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}`),
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Tools) != 1 {
		t.Fatalf("expected 1 custom tool, got %d", len(result.Tools))
	}
	if result.Tools[0].Function.Name != "web_search" {
		t.Fatalf("expected custom tool name web_search, got %q", result.Tools[0].Function.Name)
	}
	if result.Tools[0].Function.Description != "User-defined web search" {
		t.Fatalf("expected custom description preserved, got %q", result.Tools[0].Function.Description)
	}
}

func TestFromMessagesRequest_WithThinking(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages:  []MessageParam{{Role: "user", Content: textContent("Hello")}},
		Thinking:  &ThinkingConfig{Type: "enabled", BudgetTokens: 1000},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if result.Think == nil {
		t.Fatal("expected Think to be set")
	}
	if v, ok := result.Think.Value.(bool); !ok || !v {
		t.Errorf("expected Think.Value to be true, got %v", result.Think.Value)
	}
}

func TestFromMessagesRequest_ThinkingOnlyBlock(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello")},
			{
				Role: "assistant",
				Content: []ContentBlock{
					{
						Type:     "thinking",
						Thinking: ptr("Let me think about this..."),
					},
				},
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(result.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(result.Messages))
	}

	assistantMsg := result.Messages[1]
	if assistantMsg.Thinking != "Let me think about this..." {
		t.Errorf("expected thinking content, got %q", assistantMsg.Thinking)
	}
}

func TestFromMessagesRequest_KeepsEveryThinkingBlock(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello")},
			{
				Role: "assistant",
				Content: []ContentBlock{
					{Type: "thinking", Thinking: ptr("First thought. ")},
					{Type: "text", Text: ptr("Partial answer. ")},
					{Type: "thinking", Thinking: ptr("Second thought. ")},
					{Type: "tool_use", ID: "call_1", Name: "get_weather", Input: api.NewToolCallFunctionArguments()},
					{Type: "thinking", Thinking: ptr("Third thought.")},
				},
			},
		},
	}

	result, err := FromMessagesRequest(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result.Messages) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(result.Messages))
	}

	got := result.Messages[1]
	if want := "First thought. Second thought. Third thought."; got.Thinking != want {
		t.Errorf("thinking = %q, want %q", got.Thinking, want)
	}
	if got.Content != "Partial answer. " || len(got.ToolCalls) != 1 {
		t.Errorf("content = %q with %d tool calls, want the text and one tool call", got.Content, len(got.ToolCalls))
	}
}

func TestFromMessagesRequest_ToolUseMissingID(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{
				Role: "assistant",
				Content: []ContentBlock{
					{
						Type: "tool_use",
						Name: "get_weather",
					},
				},
			},
		},
	}

	_, err := FromMessagesRequest(req)
	if err == nil {
		t.Fatal("expected error for missing tool_use id")
	}
	if err.Error() != "tool_use block missing required 'id' field" {
		t.Errorf("unexpected error message: %v", err)
	}
}

func TestFromMessagesRequest_ToolUseMissingName(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages: []MessageParam{
			{
				Role: "assistant",
				Content: []ContentBlock{
					{
						Type: "tool_use",
						ID:   "call_123",
					},
				},
			},
		},
	}

	_, err := FromMessagesRequest(req)
	if err == nil {
		t.Fatal("expected error for missing tool_use name")
	}
	if err.Error() != "tool_use block missing required 'name' field" {
		t.Errorf("unexpected error message: %v", err)
	}
}

func TestFromMessagesRequest_InvalidToolSchema(t *testing.T) {
	req := MessagesRequest{
		Model:     "test-model",
		MaxTokens: 1024,
		Messages:  []MessageParam{{Role: "user", Content: textContent("Hello")}},
		Tools: []Tool{
			{
				Name:        "bad_tool",
				InputSchema: json.RawMessage(`{invalid json`),
			},
		},
	}

	_, err := FromMessagesRequest(req)
	if err == nil {
		t.Fatal("expected error for invalid tool schema")
	}
}

func TestToMessagesResponse_Basic(t *testing.T) {
	resp := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role:    "assistant",
			Content: "Hello there!",
		},
		Done:       true,
		DoneReason: "stop",
		Metrics: api.Metrics{
			PromptEvalCount:       10,
			PromptEvalCachedCount: testIntPtr(4),
			EvalCount:             5,
		},
	}

	result := ToMessagesResponse("msg_123", resp)

	if result.ID != "msg_123" {
		t.Errorf("expected ID 'msg_123', got %q", result.ID)
	}
	if result.Type != "message" {
		t.Errorf("expected type 'message', got %q", result.Type)
	}
	if result.Role != "assistant" {
		t.Errorf("expected role 'assistant', got %q", result.Role)
	}
	if len(result.Content) != 1 {
		t.Fatalf("expected 1 content block, got %d", len(result.Content))
	}
	if result.Content[0].Type != "text" || result.Content[0].Text == nil || *result.Content[0].Text != "Hello there!" {
		t.Errorf("unexpected content: %+v", result.Content[0])
	}
	if result.StopReason != "end_turn" {
		t.Errorf("expected stop_reason 'end_turn', got %q", result.StopReason)
	}
	if result.Usage.InputTokens != 6 || intValue(result.Usage.CacheReadInputTokens) != 4 || result.Usage.OutputTokens != 5 {
		t.Errorf("unexpected usage: %+v", result.Usage)
	}

	data, err := json.Marshal(result.Usage)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"cache_read_input_tokens":4`) {
		t.Errorf("unexpected usage json: %s", data)
	}
}

func TestToMessagesResponse_PreservesClaudeAutoClassifierOutput(t *testing.T) {
	for _, output := range []string{
		"<block>no",
		"<block>yes</block><category>Synthetic risk</category><reason>Denied by the synthetic fixture.</reason>",
		"malformed classifier output",
	} {
		t.Run(output, func(t *testing.T) {
			result := ToMessagesResponse("msg_classifier", api.ChatResponse{
				Model: "qwen3.5:latest",
				Message: api.Message{
					Role:    "assistant",
					Content: output,
				},
				Done:       true,
				DoneReason: "stop",
				Metrics: api.Metrics{
					PromptEvalCount: 24644,
					EvalCount:       300,
				},
			})

			if result.Model != "qwen3.5:latest" || len(result.Content) != 1 || result.Content[0].Text == nil || *result.Content[0].Text != output {
				t.Fatalf("classifier response = %+v, want opaque output on the selected model", result)
			}
			if result.StopReason != "end_turn" {
				t.Fatalf("stop reason = %q, want end_turn", result.StopReason)
			}
			if result.Usage.InputTokens != 24644 || result.Usage.OutputTokens != 300 {
				t.Fatalf("usage = %+v", result.Usage)
			}
		})
	}
}

func TestToMessagesResponse_WithToolCalls(t *testing.T) {
	resp := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{
					ID: "call_123",
					Function: api.ToolCallFunction{
						Name:      "get_weather",
						Arguments: makeArgs("location", "Paris"),
					},
				},
			},
		},
		Done:       true,
		DoneReason: "stop",
	}

	result := ToMessagesResponse("msg_123", resp)

	if len(result.Content) != 1 {
		t.Fatalf("expected 1 content block, got %d", len(result.Content))
	}
	if result.Content[0].Type != "tool_use" {
		t.Errorf("expected type 'tool_use', got %q", result.Content[0].Type)
	}
	if result.Content[0].ID != "call_123" {
		t.Errorf("expected ID 'call_123', got %q", result.Content[0].ID)
	}
	if result.Content[0].Name != "get_weather" {
		t.Errorf("expected name 'get_weather', got %q", result.Content[0].Name)
	}
	if result.StopReason != "tool_use" {
		t.Errorf("expected stop_reason 'tool_use', got %q", result.StopReason)
	}
}

func TestToMessagesResponse_WithThinking(t *testing.T) {
	resp := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role:     "assistant",
			Content:  "The answer is 42.",
			Thinking: "Let me think about this...",
		},
		Done:       true,
		DoneReason: "stop",
	}

	result := ToMessagesResponse("msg_123", resp)

	if len(result.Content) != 2 {
		t.Fatalf("expected 2 content blocks, got %d", len(result.Content))
	}
	if result.Content[0].Type != "thinking" {
		t.Errorf("expected first block type 'thinking', got %q", result.Content[0].Type)
	}
	if result.Content[0].Thinking == nil || *result.Content[0].Thinking != "Let me think about this..." {
		t.Errorf("unexpected thinking content: %v", result.Content[0].Thinking)
	}
	if result.Content[1].Type != "text" {
		t.Errorf("expected second block type 'text', got %q", result.Content[1].Type)
	}
}

func TestToMessagesResponse_EmptyAtLimit(t *testing.T) {
	result := ToMessagesResponse("msg_123", api.ChatResponse{DoneReason: "model_context_window_exceeded"})
	if result.Content == nil || len(result.Content) != 0 {
		t.Fatal("expected an empty content array")
	}
}

func TestMapStopReason(t *testing.T) {
	tests := []struct {
		reason       string
		hasToolCalls bool
		want         string
	}{
		{"stop", false, "end_turn"},
		{"length", false, "max_tokens"},
		{"model_context_window_exceeded", false, "model_context_window_exceeded"},
		{"model_context_window_exceeded", true, "model_context_window_exceeded"},
		{"stop", true, "tool_use"},
		{"length", true, "max_tokens"},
		{"load", false, "end_turn"},
		{"unload", false, "end_turn"},
		{"", false, ""},
	}

	for _, tt := range tests {
		got := mapStopReason(tt.reason, tt.hasToolCalls)
		if got != tt.want {
			t.Errorf("mapStopReason(%q, %v) = %q, want %q", tt.reason, tt.hasToolCalls, got, tt.want)
		}
	}
}

func TestPromptTooLongMessageFullWindow(t *testing.T) {
	if got := PromptTooLongMessage(16, 16); got != "prompt is too long: 16 tokens > 15 maximum" {
		t.Fatal(got)
	}
}

func TestIsPromptTooLong(t *testing.T) {
	const remote = "The prompt is too long: 5010, model maximum context length: 4096 (ref: fixture)"
	for _, tt := range []struct {
		code    int
		message string
		want    bool
	}{
		{400, remote, true},
		{400, "request (5010 tokens) exceeds the available context size (4096 tokens), try increasing it", false},
		{400, "encoder: input length (4096 tokens) exceeds the model's maximum context length (4096 tokens)", false},
		{400, "The prompt is too long: 42, model maximum context length: 4096", false},
		{400, "invalid model: " + remote, false},
		{400, "invalid tool arguments", false},
		{500, remote, false},
	} {
		err := api.StatusError{StatusCode: tt.code, ErrorMessage: tt.message}
		if got := IsPromptTooLong(err); got != tt.want {
			t.Errorf("IsPromptTooLong(%d, %q) = %t, want %t", tt.code, tt.message, got, tt.want)
		}
	}
}

func TestNewError(t *testing.T) {
	tests := []struct {
		code int
		want string
	}{
		{400, "invalid_request_error"},
		{401, "authentication_error"},
		{403, "permission_error"},
		{404, "not_found_error"},
		{429, "rate_limit_error"},
		{500, "api_error"},
		{503, "overloaded_error"},
		{529, "overloaded_error"},
	}

	for _, tt := range tests {
		result := NewError(tt.code, "test message")
		if result.Type != "error" {
			t.Errorf("NewError(%d) type = %q, want 'error'", tt.code, result.Type)
		}
		if result.Error.Type != tt.want {
			t.Errorf("NewError(%d) error.type = %q, want %q", tt.code, result.Error.Type, tt.want)
		}
		if result.Error.Message != "test message" {
			t.Errorf("NewError(%d) message = %q, want 'test message'", tt.code, result.Error.Message)
		}
		if result.RequestID == "" {
			t.Errorf("NewError(%d) request_id should not be empty", tt.code)
		}
	}
}

func TestGenerateMessageID(t *testing.T) {
	id1 := GenerateMessageID()
	id2 := GenerateMessageID()

	if id1 == "" {
		t.Error("GenerateMessageID returned empty string")
	}
	if id1 == id2 {
		t.Error("GenerateMessageID returned duplicate IDs")
	}
	if len(id1) < 10 {
		t.Errorf("GenerateMessageID returned short ID: %q", id1)
	}
	if id1[:4] != "msg_" {
		t.Errorf("GenerateMessageID should start with 'msg_', got %q", id1[:4])
	}
}

func TestStreamConverter_Basic(t *testing.T) {
	conv := NewStreamConverter("msg_123", "test-model", 0)

	// First chunk
	resp1 := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role:    "assistant",
			Content: "Hello",
		},
		Metrics: api.Metrics{PromptEvalCount: 10, PromptEvalCachedCount: testIntPtr(4)},
	}

	events1 := conv.Process(resp1)
	if len(events1) < 3 {
		t.Fatalf("expected at least 3 events for first chunk, got %d", len(events1))
	}

	// Should have message_start, content_block_start, content_block_delta
	if events1[0].Event != "message_start" {
		t.Errorf("expected first event 'message_start', got %q", events1[0].Event)
	}
	if events1[1].Event != "content_block_start" {
		t.Errorf("expected second event 'content_block_start', got %q", events1[1].Event)
	}
	if events1[2].Event != "content_block_delta" {
		t.Errorf("expected third event 'content_block_delta', got %q", events1[2].Event)
	}

	// Final chunk
	resp2 := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role:    "assistant",
			Content: " world!",
		},
		Done:       true,
		DoneReason: "stop",
		Metrics:    api.Metrics{PromptEvalCount: 10, PromptEvalCachedCount: testIntPtr(4), EvalCount: 5},
	}

	events2 := conv.Process(resp2)

	// Should have content_block_delta, content_block_stop, message_delta, message_stop
	hasStop := false
	for _, e := range events2 {
		if e.Event == "message_delta" {
			if data, ok := e.Data.(MessageDeltaEvent); ok {
				if data.Type != "message_delta" {
					t.Errorf("unexpected data type: %+v", data)
				}

				if data.Delta.StopReason != "end_turn" {
					t.Errorf("unexpected stop reason: %+v", data.Delta.StopReason)
				}

				if data.Usage.InputTokens != 6 || intValue(data.Usage.CacheReadInputTokens) != 4 || data.Usage.OutputTokens != 5 {
					t.Errorf("unexpected usage: %+v", data.Usage)
				}
			} else {
				t.Errorf("unexpected data: %+v", e.Data)
			}
		}

		if e.Event == "message_stop" {
			hasStop = true
		}
	}
	if !hasStop {
		t.Error("expected message_stop event in final chunk")
	}
}

func TestStreamConverter_WithToolCalls(t *testing.T) {
	conv := NewStreamConverter("msg_123", "test-model", 0)

	resp := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{
					ID: "call_123",
					Function: api.ToolCallFunction{
						Name:      "get_weather",
						Arguments: makeArgs("location", "Paris"),
					},
				},
			},
		},
		Done:       true,
		DoneReason: "stop",
		Metrics:    api.Metrics{PromptEvalCount: 10, EvalCount: 5},
	}

	events := conv.Process(resp)

	hasToolStart := false
	hasToolDelta := false
	for _, e := range events {
		if e.Event == "content_block_start" {
			if start, ok := e.Data.(ContentBlockStartEvent); ok {
				if start.ContentBlock.Type == "tool_use" {
					hasToolStart = true
				}
			}
		}
		if e.Event == "content_block_delta" {
			if delta, ok := e.Data.(ContentBlockDeltaEvent); ok {
				if delta.Delta.Type == "input_json_delta" {
					hasToolDelta = true
				}
			}
		}
	}

	if !hasToolStart {
		t.Error("expected tool_use content_block_start event")
	}
	if !hasToolDelta {
		t.Error("expected input_json_delta event")
	}
}

// TestStreamConverter_ThinkingDirectlyFollowedByToolCall verifies that when a
// model emits a thinking block followed directly by a tool_use block (with no
// text block in between), the streaming converter correctly closes the thinking
// block and increments the content index before opening the tool_use block.
// Previously, the converter reused contentIndex=0 for the tool_use block,
// which caused "Content block not found" errors in clients. See #14816.
func TestStreamConverter_ThinkingDirectlyFollowedByToolCall(t *testing.T) {
	conv := NewStreamConverter("msg_123", "test-model", 0)

	// First chunk: thinking content (no text)
	resp1 := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role:     "assistant",
			Thinking: "I should call the tool.",
		},
	}
	events1 := conv.Process(resp1)

	// Should have: message_start, content_block_start(thinking), content_block_delta(thinking)
	if len(events1) < 3 {
		t.Fatalf("expected at least 3 events for thinking chunk, got %d", len(events1))
	}
	if events1[0].Event != "message_start" {
		t.Errorf("expected first event 'message_start', got %q", events1[0].Event)
	}
	thinkingStart, ok := events1[1].Data.(ContentBlockStartEvent)
	if !ok || thinkingStart.ContentBlock.Type != "thinking" {
		t.Errorf("expected content_block_start(thinking) as second event, got %+v", events1[1])
	}
	if thinkingStart.Index != 0 {
		t.Errorf("expected thinking block at index 0, got %d", thinkingStart.Index)
	}

	// Second chunk: tool call (no text between thinking and tool)
	resp2 := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{
					ID: "call_abc",
					Function: api.ToolCallFunction{
						Name:      "ask_user",
						Arguments: makeArgs("question", "cats or dogs?"),
					},
				},
			},
		},
		Done:       true,
		DoneReason: "stop",
		Metrics:    api.Metrics{PromptEvalCount: 10, EvalCount: 5},
	}
	events2 := conv.Process(resp2)

	// Expect: content_block_stop(index=0), content_block_start(tool_use, index=1),
	//         content_block_delta(input_json_delta, index=1), content_block_stop(index=1),
	//         message_delta, message_stop
	var thinkingStop, toolStart, toolDelta, toolStop *StreamEvent
	for i := range events2 {
		e := &events2[i]
		switch e.Event {
		case "content_block_stop":
			if stop, ok := e.Data.(ContentBlockStopEvent); ok {
				if stop.Index == 0 && thinkingStop == nil {
					thinkingStop = e
				} else if stop.Index == 1 {
					toolStop = e
				}
			}
		case "content_block_start":
			if start, ok := e.Data.(ContentBlockStartEvent); ok && start.ContentBlock.Type == "tool_use" {
				toolStart = e
			}
		case "content_block_delta":
			if delta, ok := e.Data.(ContentBlockDeltaEvent); ok && delta.Delta.Type == "input_json_delta" {
				toolDelta = e
			}
		}
	}

	if thinkingStop == nil {
		t.Error("expected content_block_stop for thinking block (index 0)")
	}
	if toolStart == nil {
		t.Fatal("expected content_block_start for tool_use block")
	}
	if start, ok := toolStart.Data.(ContentBlockStartEvent); !ok || start.Index != 1 {
		t.Errorf("expected tool_use block at index 1, got %+v", toolStart.Data)
	}
	if toolDelta == nil {
		t.Fatal("expected input_json_delta event for tool call")
	}
	if delta, ok := toolDelta.Data.(ContentBlockDeltaEvent); !ok || delta.Index != 1 {
		t.Errorf("expected tool delta at index 1, got %+v", toolDelta.Data)
	}
	if toolStop == nil {
		t.Error("expected content_block_stop for tool_use block (index 1)")
	}
}

func TestStreamConverter_TextBeforeThinking(t *testing.T) {
	conv := NewStreamConverter("msg_123", "test-model", 0)

	responses := []api.ChatResponse{
		{Message: api.Message{Role: "assistant", Content: "---\n"}},
		{Message: api.Message{Role: "assistant", Thinking: "Let me think."}},
		{
			Message:    api.Message{Role: "assistant", Content: "The answer."},
			Done:       true,
			DoneReason: "stop",
			Metrics:    api.Metrics{PromptEvalCount: 10, EvalCount: 5},
		},
	}

	var got []string
	for _, response := range responses {
		for _, event := range conv.Process(response) {
			switch data := event.Data.(type) {
			case ContentBlockStartEvent:
				got = append(got, fmt.Sprintf("%s:%s:%d", event.Event, data.ContentBlock.Type, data.Index))
			case ContentBlockDeltaEvent:
				got = append(got, fmt.Sprintf("%s:%s:%d", event.Event, data.Delta.Type, data.Index))
			case ContentBlockStopEvent:
				got = append(got, fmt.Sprintf("%s:%d", event.Event, data.Index))
			default:
				got = append(got, event.Event)
			}
		}
	}

	want := []string{
		"message_start",
		"content_block_start:text:0",
		"content_block_delta:text_delta:0",
		"content_block_stop:0",
		"content_block_start:thinking:1",
		"content_block_delta:thinking_delta:1",
		"content_block_stop:1",
		"content_block_start:text:2",
		"content_block_delta:text_delta:2",
		"content_block_stop:2",
		"message_delta",
		"message_stop",
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("unexpected stream events (-want +got):\n%s", diff)
	}
}

func TestStreamConverter_ToolCallWithUnmarshalableArgs(t *testing.T) {
	// Test that unmarshalable arguments (like channels) are handled gracefully
	// and don't cause a panic or corrupt stream
	conv := NewStreamConverter("msg_123", "test-model", 0)

	// Create a channel which cannot be JSON marshaled
	unmarshalable := make(chan int)
	badArgs := api.NewToolCallFunctionArguments()
	badArgs.Set("channel", unmarshalable)

	resp := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{
					ID: "call_bad",
					Function: api.ToolCallFunction{
						Name:      "bad_function",
						Arguments: badArgs,
					},
				},
			},
		},
		Done:       true,
		DoneReason: "stop",
	}

	// Should not panic and should skip the unmarshalable tool call
	events := conv.Process(resp)

	// Verify no tool_use block was started (since marshal failed before block start)
	hasToolStart := false
	for _, e := range events {
		if e.Event == "content_block_start" {
			if start, ok := e.Data.(ContentBlockStartEvent); ok {
				if start.ContentBlock.Type == "tool_use" {
					hasToolStart = true
				}
			}
		}
	}

	if hasToolStart {
		t.Error("expected no tool_use block when arguments cannot be marshaled")
	}
}

func TestStreamConverter_MultipleToolCallsWithMixedValidity(t *testing.T) {
	// Test that valid tool calls still work when mixed with invalid ones
	conv := NewStreamConverter("msg_123", "test-model", 0)

	unmarshalable := make(chan int)
	badArgs := api.NewToolCallFunctionArguments()
	badArgs.Set("channel", unmarshalable)

	resp := api.ChatResponse{
		Model: "test-model",
		Message: api.Message{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{
					ID: "call_good",
					Function: api.ToolCallFunction{
						Name:      "good_function",
						Arguments: makeArgs("location", "Paris"),
					},
				},
				{
					ID: "call_bad",
					Function: api.ToolCallFunction{
						Name:      "bad_function",
						Arguments: badArgs,
					},
				},
			},
		},
		Done:       true,
		DoneReason: "stop",
	}

	events := conv.Process(resp)

	// Count tool_use blocks - should only have 1 (the valid one)
	toolStartCount := 0
	toolDeltaCount := 0
	for _, e := range events {
		if e.Event == "content_block_start" {
			if start, ok := e.Data.(ContentBlockStartEvent); ok {
				if start.ContentBlock.Type == "tool_use" {
					toolStartCount++
					if start.ContentBlock.Name != "good_function" {
						t.Errorf("expected tool name 'good_function', got %q", start.ContentBlock.Name)
					}
				}
			}
		}
		if e.Event == "content_block_delta" {
			if delta, ok := e.Data.(ContentBlockDeltaEvent); ok {
				if delta.Delta.Type == "input_json_delta" {
					toolDeltaCount++
				}
			}
		}
	}

	if toolStartCount != 1 {
		t.Errorf("expected 1 tool_use block, got %d", toolStartCount)
	}
	if toolDeltaCount != 1 {
		t.Errorf("expected 1 input_json_delta, got %d", toolDeltaCount)
	}
}

func TestContentBlockJSON_EmptyFieldsPresent(t *testing.T) {
	tests := []struct {
		name     string
		block    ContentBlock
		wantKeys []string
	}{
		{
			name: "text block includes empty text field",
			block: ContentBlock{
				Type: "text",
				Text: ptr(""),
			},
			wantKeys: []string{"type", "text"},
		},
		{
			name: "thinking block includes empty thinking field",
			block: ContentBlock{
				Type:     "thinking",
				Thinking: ptr(""),
			},
			wantKeys: []string{"type", "thinking"},
		},
		{
			name: "text block with content",
			block: ContentBlock{
				Type: "text",
				Text: ptr("hello"),
			},
			wantKeys: []string{"type", "text"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := json.Marshal(tt.block)
			if err != nil {
				t.Fatalf("failed to marshal: %v", err)
			}

			var result map[string]any
			if err := json.Unmarshal(data, &result); err != nil {
				t.Fatalf("failed to unmarshal: %v", err)
			}

			for _, key := range tt.wantKeys {
				if _, ok := result[key]; !ok {
					t.Errorf("expected key %q to be present in JSON output, got: %s", key, string(data))
				}
			}
		})
	}
}

func TestContentBlockJSON_NonToolBlocksDoNotIncludeInput(t *testing.T) {
	tests := []struct {
		name  string
		block ContentBlock
	}{
		{
			name: "text block",
			block: ContentBlock{
				Type: "text",
				Text: ptr("hello"),
			},
		},
		{
			name: "thinking block",
			block: ContentBlock{
				Type:     "thinking",
				Thinking: ptr("let me think"),
			},
		},
		{
			name: "image block",
			block: ContentBlock{
				Type: "image",
				Source: &ImageSource{
					Type:      "base64",
					MediaType: "image/png",
					Data:      testImage,
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, err := json.Marshal(tt.block)
			if err != nil {
				t.Fatalf("failed to marshal: %v", err)
			}

			var result map[string]any
			if err := json.Unmarshal(data, &result); err != nil {
				t.Fatalf("failed to unmarshal: %v", err)
			}

			if _, ok := result["input"]; ok {
				t.Fatalf("unexpected input field in non-tool block JSON: %s", string(data))
			}
		})
	}
}

func TestStreamConverter_ContentBlockStartIncludesEmptyFields(t *testing.T) {
	t.Run("text block start includes empty text", func(t *testing.T) {
		conv := NewStreamConverter("msg_123", "test-model", 0)

		resp := api.ChatResponse{
			Model:   "test-model",
			Message: api.Message{Role: "assistant", Content: "hello"},
		}

		events := conv.Process(resp)

		var foundTextStart bool
		for _, e := range events {
			if e.Event == "content_block_start" {
				if start, ok := e.Data.(ContentBlockStartEvent); ok {
					if start.ContentBlock.Type == "text" {
						foundTextStart = true
						// Marshal and verify the text field is present
						data, _ := json.Marshal(start)
						var result map[string]any
						if err := json.Unmarshal(data, &result); err != nil {
							t.Fatalf("failed to unmarshal content_block_start JSON: %v", err)
						}
						cb := result["content_block"].(map[string]any)
						if _, ok := cb["text"]; !ok {
							t.Error("content_block_start for text should include 'text' field")
						}
					}
				}
			}
		}

		if !foundTextStart {
			t.Error("expected text content_block_start event")
		}
	})

	t.Run("thinking block start includes empty thinking", func(t *testing.T) {
		conv := NewStreamConverter("msg_123", "test-model", 0)

		resp := api.ChatResponse{
			Model:   "test-model",
			Message: api.Message{Role: "assistant", Thinking: "let me think..."},
		}

		events := conv.Process(resp)

		var foundThinkingStart bool
		for _, e := range events {
			if e.Event == "content_block_start" {
				if start, ok := e.Data.(ContentBlockStartEvent); ok {
					if start.ContentBlock.Type == "thinking" {
						foundThinkingStart = true
						data, _ := json.Marshal(start)
						var result map[string]any
						json.Unmarshal(data, &result)
						cb := result["content_block"].(map[string]any)
						if _, ok := cb["thinking"]; !ok {
							t.Error("content_block_start for thinking should include 'thinking' field")
						}
					}
				}
			}
		}

		if !foundThinkingStart {
			t.Error("expected thinking content_block_start event")
		}
	})

	t.Run("tool_use block start includes empty input object", func(t *testing.T) {
		conv := NewStreamConverter("msg_123", "test-model", 0)

		resp := api.ChatResponse{
			Model: "test-model",
			Message: api.Message{
				Role: "assistant",
				ToolCalls: []api.ToolCall{
					{
						ID: "call_123",
						Function: api.ToolCallFunction{
							Name:      "get_weather",
							Arguments: makeArgs("location", "Paris"),
						},
					},
				},
			},
		}

		events := conv.Process(resp)

		var foundToolStart bool
		for _, e := range events {
			if e.Event == "content_block_start" {
				if start, ok := e.Data.(ContentBlockStartEvent); ok {
					if start.ContentBlock.Type == "tool_use" {
						foundToolStart = true
						if start.ContentBlock.Input.Len() != 0 {
							t.Errorf("expected empty input object, got len=%d", start.ContentBlock.Input.Len())
						}

						data, _ := json.Marshal(start)
						var result map[string]any
						json.Unmarshal(data, &result)
						cb := result["content_block"].(map[string]any)
						input, ok := cb["input"]
						if !ok {
							t.Error("content_block_start for tool_use should include 'input' field")
							continue
						}
						inputMap, ok := input.(map[string]any)
						if !ok {
							t.Errorf("input field should be an object, got %T", input)
							continue
						}
						if len(inputMap) != 0 {
							t.Errorf("expected empty input object in content_block_start, got %v", inputMap)
						}
					}
				}
			}
		}

		if !foundToolStart {
			t.Error("expected tool_use content_block_start event")
		}
	})
}

func TestEstimateTokens_SimpleMessage(t *testing.T) {
	req := CountTokensRequest{
		Model: "test-model",
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello, world!")},
		},
	}

	tokens := EstimateCountTokens(req)

	// "user" (4) + "Hello, world!" (13) = 17 chars / 4 = 4 tokens
	if tokens < 1 {
		t.Errorf("expected at least 1 token, got %d", tokens)
	}
	// Sanity check: shouldn't be wildly off
	if tokens > 10 {
		t.Errorf("expected fewer than 10 tokens for short message, got %d", tokens)
	}
}

func TestEstimateTokens_WithSystemPrompt(t *testing.T) {
	req := CountTokensRequest{
		Model:  "test-model",
		System: "You are a helpful assistant.",
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello")},
		},
	}

	tokens := EstimateCountTokens(req)

	// System prompt adds to count
	if tokens < 5 {
		t.Errorf("expected at least 5 tokens with system prompt, got %d", tokens)
	}
}

func TestEstimateTokens_WithTools(t *testing.T) {
	req := CountTokensRequest{
		Model: "test-model",
		Messages: []MessageParam{
			{Role: "user", Content: textContent("What's the weather?")},
		},
		Tools: []Tool{
			{
				Name:        "get_weather",
				Description: "Get the current weather for a location",
				InputSchema: json.RawMessage(`{"type":"object","properties":{"location":{"type":"string"}}}`),
			},
		},
	}

	tokens := EstimateCountTokens(req)

	// Tools add significant content
	if tokens < 10 {
		t.Errorf("expected at least 10 tokens with tools, got %d", tokens)
	}
}

func TestEstimateTokens_WithThinking(t *testing.T) {
	req := CountTokensRequest{
		Model: "test-model",
		Messages: []MessageParam{
			{Role: "user", Content: textContent("Hello")},
			{
				Role: "assistant",
				Content: []ContentBlock{
					{
						Type:     "thinking",
						Thinking: ptr("Let me think about this carefully..."),
					},
					{
						Type: "text",
						Text: ptr("Here is my response."),
					},
				},
			},
		},
	}

	tokens := EstimateCountTokens(req)

	// Thinking content should be counted
	if tokens < 10 {
		t.Errorf("expected at least 10 tokens with thinking content, got %d", tokens)
	}
}

func TestEstimateTokens_EmptyContent(t *testing.T) {
	req := CountTokensRequest{
		Model:    "test-model",
		Messages: []MessageParam{},
	}

	tokens := EstimateCountTokens(req)

	if tokens != 0 {
		t.Errorf("expected 0 tokens for empty content, got %d", tokens)
	}
}

// Web Search Tests

func TestConvertTool_WebSearch(t *testing.T) {
	tool := Tool{
		Type:    "web_search_20250305",
		Name:    "web_search",
		MaxUses: 5,
	}

	result, isServerTool, err := convertTool(tool)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if !isServerTool {
		t.Error("expected isServerTool to be true for web_search tool")
	}

	if result.Type != "function" {
		t.Errorf("expected type 'function', got %q", result.Type)
	}

	if result.Function.Name != "web_search" {
		t.Errorf("expected name 'web_search', got %q", result.Function.Name)
	}

	if result.Function.Description == "" {
		t.Error("expected non-empty description for web_search tool")
	}

	// Check that query parameter is defined
	if result.Function.Parameters.Properties == nil {
		t.Fatal("expected properties to be defined")
	}

	queryProp, ok := result.Function.Parameters.Properties.Get("query")
	if !ok {
		t.Error("expected 'query' property to be defined")
	}

	if len(queryProp.Type) == 0 || queryProp.Type[0] != "string" {
		t.Errorf("expected query type to be 'string', got %v", queryProp.Type)
	}
}

func TestConvertTool_RegularTool(t *testing.T) {
	tool := Tool{
		Type:        "custom",
		Name:        "get_weather",
		Description: "Get the weather",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"location":{"type":"string"}}}`),
	}

	result, isServerTool, err := convertTool(tool)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if isServerTool {
		t.Error("expected isServerTool to be false for regular tool")
	}

	if result.Function.Name != "get_weather" {
		t.Errorf("expected name 'get_weather', got %q", result.Function.Name)
	}
}

func TestConvertMessage_ServerToolUse(t *testing.T) {
	msg := MessageParam{
		Role: "assistant",
		Content: []ContentBlock{
			{
				Type:  "server_tool_use",
				ID:    "srvtoolu_123",
				Name:  "web_search",
				Input: makeArgs("query", "test query"),
			},
		},
	}

	messages, err := newMessageConverter(nil).convertMessage(msg)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(messages))
	}

	if len(messages[0].ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %d", len(messages[0].ToolCalls))
	}

	tc := messages[0].ToolCalls[0]
	if tc.ID != "srvtoolu_123" {
		t.Errorf("expected tool call ID 'srvtoolu_123', got %q", tc.ID)
	}

	if tc.Function.Name != "web_search" {
		t.Errorf("expected tool name 'web_search', got %q", tc.Function.Name)
	}
}

func TestConvertMessage_WebSearchToolResult(t *testing.T) {
	msg := MessageParam{
		Role: "user",
		Content: []ContentBlock{
			{
				Type:      "web_search_tool_result",
				ToolUseID: "srvtoolu_123",
				Content: []any{
					map[string]any{
						"type":  "web_search_result",
						"title": "Test Result",
						"url":   "https://example.com",
					},
				},
			},
		},
	}

	messages, err := newMessageConverter(nil).convertMessage(msg)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Should have a tool result message
	if len(messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(messages))
	}

	if messages[0].Role != "tool" {
		t.Errorf("expected role 'tool', got %q", messages[0].Role)
	}

	if messages[0].ToolCallID != "srvtoolu_123" {
		t.Errorf("expected tool_call_id 'srvtoolu_123', got %q", messages[0].ToolCallID)
	}

	if messages[0].Content == "" {
		t.Error("expected non-empty content from web search results")
	}
}

func TestConvertMessage_WebSearchToolResultEmptyStillCreatesToolMessage(t *testing.T) {
	msg := MessageParam{
		Role: "user",
		Content: []ContentBlock{
			{
				Type:      "web_search_tool_result",
				ToolUseID: "srvtoolu_empty",
				Content:   []any{},
			},
		},
	}

	messages, err := newMessageConverter(nil).convertMessage(msg)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(messages))
	}
	if messages[0].Role != "tool" {
		t.Fatalf("expected role tool, got %q", messages[0].Role)
	}
	if messages[0].ToolCallID != "srvtoolu_empty" {
		t.Fatalf("expected tool_call_id srvtoolu_empty, got %q", messages[0].ToolCallID)
	}
	if messages[0].Content != "" {
		t.Fatalf("expected empty content for empty web search results, got %q", messages[0].Content)
	}
}

func TestConvertMessage_WebSearchToolResultErrorStillCreatesToolMessage(t *testing.T) {
	msg := MessageParam{
		Role: "user",
		Content: []ContentBlock{
			{
				Type:      "web_search_tool_result",
				ToolUseID: "srvtoolu_error",
				Content: map[string]any{
					"type":       "web_search_tool_result_error",
					"error_code": "max_uses_exceeded",
				},
			},
		},
	}

	messages, err := newMessageConverter(nil).convertMessage(msg)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(messages) != 1 {
		t.Fatalf("expected 1 message, got %d", len(messages))
	}
	if messages[0].Role != "tool" {
		t.Fatalf("expected role tool, got %q", messages[0].Role)
	}
	if messages[0].ToolCallID != "srvtoolu_error" {
		t.Fatalf("expected tool_call_id srvtoolu_error, got %q", messages[0].ToolCallID)
	}
	if !strings.Contains(messages[0].Content, "max_uses_exceeded") {
		t.Fatalf("expected error code in converted tool content, got %q", messages[0].Content)
	}
}

func TestConvertOllamaToAnthropicResults(t *testing.T) {
	ollamaResp := &OllamaWebSearchResponse{
		Results: []OllamaWebSearchResult{
			{
				Title:   "Test Title",
				URL:     "https://example.com",
				Content: "Test content",
			},
			{
				Title:   "Another Result",
				URL:     "https://example.org",
				Content: "More content",
			},
		},
	}

	results := ConvertOllamaToAnthropicResults(ollamaResp)

	if len(results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(results))
	}

	if results[0].Type != "web_search_result" {
		t.Errorf("expected type 'web_search_result', got %q", results[0].Type)
	}

	if results[0].Title != "Test Title" {
		t.Errorf("expected title 'Test Title', got %q", results[0].Title)
	}

	if results[0].URL != "https://example.com" {
		t.Errorf("expected URL 'https://example.com', got %q", results[0].URL)
	}
}

func TestWebSearchTypes(t *testing.T) {
	// Test that WebSearchResult serializes correctly
	result := WebSearchResult{
		Type:             "web_search_result",
		URL:              "https://example.com",
		Title:            "Test",
		EncryptedContent: "abc123",
		PageAge:          "2025-01-01",
	}

	data, err := json.Marshal(result)
	if err != nil {
		t.Fatalf("failed to marshal WebSearchResult: %v", err)
	}

	var unmarshaled WebSearchResult
	if err := json.Unmarshal(data, &unmarshaled); err != nil {
		t.Fatalf("failed to unmarshal WebSearchResult: %v", err)
	}

	if unmarshaled.Type != result.Type {
		t.Errorf("type mismatch: expected %q, got %q", result.Type, unmarshaled.Type)
	}

	// Test WebSearchToolResultError
	errResult := WebSearchToolResultError{
		Type:      "web_search_tool_result_error",
		ErrorCode: "max_uses_exceeded",
	}

	data, err = json.Marshal(errResult)
	if err != nil {
		t.Fatalf("failed to marshal WebSearchToolResultError: %v", err)
	}

	var unmarshaledErr WebSearchToolResultError
	if err := json.Unmarshal(data, &unmarshaledErr); err != nil {
		t.Fatalf("failed to unmarshal WebSearchToolResultError: %v", err)
	}

	if unmarshaledErr.ErrorCode != "max_uses_exceeded" {
		t.Errorf("error_code mismatch: expected 'max_uses_exceeded', got %q", unmarshaledErr.ErrorCode)
	}
}

func TestCitation(t *testing.T) {
	citation := Citation{
		Type:           "web_search_result_location",
		URL:            "https://example.com",
		Title:          "Example",
		EncryptedIndex: "enc123",
		CitedText:      "Some cited text...",
	}

	data, err := json.Marshal(citation)
	if err != nil {
		t.Fatalf("failed to marshal Citation: %v", err)
	}

	var unmarshaled Citation
	if err := json.Unmarshal(data, &unmarshaled); err != nil {
		t.Fatalf("failed to unmarshal Citation: %v", err)
	}

	if unmarshaled.Type != "web_search_result_location" {
		t.Errorf("type mismatch: expected 'web_search_result_location', got %q", unmarshaled.Type)
	}

	if unmarshaled.CitedText != "Some cited text..." {
		t.Errorf("cited_text mismatch: expected 'Some cited text...', got %q", unmarshaled.CitedText)
	}
}

func TestStreamConverter_ThinkingAfterTextOrToolCallOpensNewBlock(t *testing.T) {
	collect := func(conv *StreamConverter, responses []api.ChatResponse) []string {
		var got []string
		for _, response := range responses {
			for _, event := range conv.Process(response) {
				switch data := event.Data.(type) {
				case ContentBlockStartEvent:
					got = append(got, fmt.Sprintf("%s:%s:%d", event.Event, data.ContentBlock.Type, data.Index))
				case ContentBlockDeltaEvent:
					got = append(got, fmt.Sprintf("%s:%s:%d", event.Event, data.Delta.Type, data.Index))
				case ContentBlockStopEvent:
					got = append(got, fmt.Sprintf("%s:%d", event.Event, data.Index))
				default:
					got = append(got, event.Event)
				}
			}
		}
		return got
	}

	done := api.ChatResponse{
		Message:    api.Message{Role: "assistant", Content: "The answer."},
		Done:       true,
		DoneReason: "stop",
		Metrics:    api.Metrics{PromptEvalCount: 10, EvalCount: 5},
	}

	t.Run("thinking after text", func(t *testing.T) {
		conv := NewStreamConverter("msg_123", "test-model", 0)
		got := collect(conv, []api.ChatResponse{
			{Message: api.Message{Role: "assistant", Thinking: "First thought."}},
			{Message: api.Message{Role: "assistant", Content: "Partial answer."}},
			{Message: api.Message{Role: "assistant", Thinking: "Second thought."}},
			done,
		})

		want := []string{
			"message_start",
			"content_block_start:thinking:0",
			"content_block_delta:thinking_delta:0",
			"content_block_stop:0",
			"content_block_start:text:1",
			"content_block_delta:text_delta:1",
			"content_block_stop:1",
			"content_block_start:thinking:2",
			"content_block_delta:thinking_delta:2",
			"content_block_stop:2",
			"content_block_start:text:3",
			"content_block_delta:text_delta:3",
			"content_block_stop:3",
			"message_delta",
			"message_stop",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("unexpected stream events (-want +got):\n%s", diff)
		}
	})

	t.Run("stream ends right after the second thinking block", func(t *testing.T) {
		conv := NewStreamConverter("msg_123", "test-model", 0)
		got := collect(conv, []api.ChatResponse{
			{Message: api.Message{Role: "assistant", Thinking: "First thought."}},
			{Message: api.Message{Role: "assistant", Content: "Partial answer."}},
			{Message: api.Message{Role: "assistant", Thinking: "Second thought."}},
			{
				Message:    api.Message{Role: "assistant"},
				Done:       true,
				DoneReason: "stop",
				Metrics:    api.Metrics{PromptEvalCount: 10, EvalCount: 5},
			},
		})

		want := []string{
			"message_start",
			"content_block_start:thinking:0",
			"content_block_delta:thinking_delta:0",
			"content_block_stop:0",
			"content_block_start:text:1",
			"content_block_delta:text_delta:1",
			"content_block_stop:1",
			"content_block_start:thinking:2",
			"content_block_delta:thinking_delta:2",
			"content_block_stop:2",
			"message_delta",
			"message_stop",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("unexpected stream events (-want +got):\n%s", diff)
		}
	})

	t.Run("thinking after tool call", func(t *testing.T) {
		conv := NewStreamConverter("msg_123", "test-model", 0)
		got := collect(conv, []api.ChatResponse{
			{Message: api.Message{Role: "assistant", Thinking: "First thought."}},
			{Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
				ID:       "call_1",
				Function: api.ToolCallFunction{Name: "get_weather", Arguments: api.NewToolCallFunctionArguments()},
			}}}},
			{Message: api.Message{Role: "assistant", Thinking: "Second thought."}},
			done,
		})

		want := []string{
			"message_start",
			"content_block_start:thinking:0",
			"content_block_delta:thinking_delta:0",
			"content_block_stop:0",
			"content_block_start:tool_use:1",
			"content_block_delta:input_json_delta:1",
			"content_block_stop:1",
			"content_block_start:thinking:2",
			"content_block_delta:thinking_delta:2",
			"content_block_stop:2",
			"content_block_start:text:3",
			"content_block_delta:text_delta:3",
			"content_block_stop:3",
			"message_delta",
			"message_stop",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("unexpected stream events (-want +got):\n%s", diff)
		}
	})
}
