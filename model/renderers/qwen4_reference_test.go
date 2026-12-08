package renderers

// TestQwen4RendererMatchesReference checks the Go renderer against the pinned
// publisher Jinja template for Qwen4. The template is published as a
// compatibility artifact; the authoritative Python encoder is exercised by the
// port-only probe, not here.
//
// With VERIFY_JINJA2=1 every case is additionally rendered through the pinned
// template and compared to the same expected string.

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
)

// Copied byte-for-byte from the publisher's tokenizer-compat/chat_template.jinja.
const (
	qwen4Template       = "testdata/qwen4_chat_template.jinja"
	qwen4TemplateSHA256 = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"
)

func TestQwen4PublisherTemplate(t *testing.T) {
	verifyLFM3TemplateFixture(t, qwen4Template, qwen4TemplateSHA256)
}

// The think delimiters are spelled here from parts so the expected strings stay
// byte-exact next to the tags they follow.
const (
	qwen4ThinkOpen  = "<" + "think" + ">"
	qwen4ThinkClose = "<" + "/" + "think" + ">"
)

const (
	qwen4BashJSON = `{"type": "function", "function": {"name": "bash", "description": "Run a command", "parameters": {"type": "object", "required": ["command"], "properties": {"command": {"type": "string"}}}}}`

	qwen4UVJSON = `{"type": "function", "function": {"name": "get_uv", "description": "Get UV index", "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}`

	qwen4WeatherJSON = `{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}`

	// Markup and non-ASCII text stay unescaped in the template's JSON.
	qwen4SearchJSON = `{"type": "function", "function": {"name": "search", "description": "Find <tags> & “quoted” café notes", "parameters": {"type": "object", "required": ["query"], "properties": {"query": {"type": "string", "description": "Text such as a<b & c>d"}, "limit": {"type": "number"}, "filter": {"type": "object"}}}}}`

	qwen4TimeJSON = `{"type": "function", "function": {"name": "get_time", "description": "Current time", "parameters": {"type": "object", "properties": {}}}}`

	qwen4ToolProse = "# Tools\n\n" +
		"You may call one or more functions to assist with the user query.\n\n" +
		"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"

	qwen4ToolExample = "</tools>\n\nIf you choose to call a function, use exactly this format:\n" +
		"<tool_call>\n" +
		"<function={function-name}>\n" +
		"<parameter={parameter-name}>\n" +
		"{parameter-value}\n" +
		"</parameter>\n" +
		"</function>\n" +
		"</tool_call>"
)

// qwen4SystemTurn builds the expected leading turn from the publisher's prose.
func qwen4SystemTurn(effort string, definitions ...string) string {
	var sb strings.Builder
	sb.WriteString("<|im_start|>system\nReasoning effort is set to " + effort + ".")
	if len(definitions) > 0 {
		sb.WriteString("\n\n" + qwen4ToolProse)
		for _, definition := range definitions {
			sb.WriteString(definition + "\n")
		}
		sb.WriteString(qwen4ToolExample)
	}
	sb.WriteString("<|im_end|>\n")
	return sb.String()
}

func qwen4AssistantTurn(thinking, content string) string {
	return "<|im_start|>assistant\n" + qwen4ThinkOpen + thinking + qwen4ThinkClose + content
}

// qwen4GenerationPrompt opens the assistant turn the model answers into.
func qwen4GenerationPrompt(effort string) string {
	prompt := "<|im_start|>assistant\n" + qwen4ThinkOpen
	if effort == "off" {
		prompt += qwen4ThinkClose
	}
	return prompt
}

func qwen4BashTool() []api.Tool {
	return []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "bash",
			Description: "Run a command",
			Parameters: api.ToolFunctionParameters{
				Type:     "object",
				Required: []string{"command"},
				Properties: testPropsOrdered([]orderedProp{{
					Key:   "command",
					Value: api.ToolProperty{Type: api.PropertyType{"string"}},
				}}),
			},
		},
	}}
}

func qwen4WeatherTools() []api.Tool {
	return []api.Tool{
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "get_weather",
				Description: "Get weather",
				Parameters: api.ToolFunctionParameters{
					Type:     "object",
					Required: []string{"city"},
					Properties: testPropsOrdered([]orderedProp{{
						Key:   "city",
						Value: api.ToolProperty{Type: api.PropertyType{"string"}},
					}}),
				},
			},
		},
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "get_uv",
				Description: "Get UV index",
				Parameters: api.ToolFunctionParameters{
					Type:     "object",
					Required: []string{"city"},
					Properties: testPropsOrdered([]orderedProp{{
						Key:   "city",
						Value: api.ToolProperty{Type: api.PropertyType{"string"}},
					}}),
				},
			},
		},
	}
}

// qwen4SearchTools pairs a schema full of markup and non-ASCII text with a
// tool that takes no arguments.
func qwen4SearchTools() []api.Tool {
	return []api.Tool{
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "search",
				Description: "Find <tags> & “quoted” café notes",
				Parameters: api.ToolFunctionParameters{
					Type:     "object",
					Required: []string{"query"},
					Properties: testPropsOrdered([]orderedProp{
						{Key: "query", Value: api.ToolProperty{Type: api.PropertyType{"string"}, Description: "Text such as a<b & c>d"}},
						{Key: "limit", Value: api.ToolProperty{Type: api.PropertyType{"number"}}},
						{Key: "filter", Value: api.ToolProperty{Type: api.PropertyType{"object"}}},
					}),
				},
			},
		},
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "get_time",
				Description: "Current time",
				Parameters:  api.ToolFunctionParameters{Type: "object", Properties: testPropsOrdered(nil)},
			},
		},
	}
}

func TestQwen4RendererMatchesReference(t *testing.T) {
	verifyJinja := os.Getenv("VERIFY_JINJA2") != ""
	if verifyJinja {
		requireQwen38Jinja(t)
	}

	cityArgs := testArgsOrdered([]orderedArg{{Key: "city", Value: "Montréal"}})
	bashArgs := testArgsOrdered([]orderedArg{
		{Key: "command", Value: "ls -la"},
		{Key: "timeout", Value: 2},
		{Key: "force", Value: true},
		{Key: "config", Value: map[string]any{"db": map[string]any{"host": "localhost", "port": 5432}}},
		{Key: "ids", Value: []any{1, 2}},
	})

	weatherCalls := []api.ToolCall{
		{ID: "call_uv", Function: api.ToolCallFunction{Name: "get_uv", Arguments: cityArgs}},
		{ID: "call_weather", Function: api.ToolCallFunction{Name: "get_weather", Arguments: cityArgs}},
	}
	reversedWeatherCalls := []api.ToolCall{weatherCalls[1], weatherCalls[0]}

	searchArgs := testArgsOrdered([]orderedArg{
		{Key: "query", Value: "<b>café</b> & more"},
		{Key: "limit", Value: 2.5},
		{Key: "filter", Value: map[string]any{"city": "Zürich", "tag": "<x>"}},
	})

	const (
		searchCall = "<tool_call>\n<function=search>\n" +
			"<parameter=query>\n<b>café</b> & more\n</parameter>\n" +
			"<parameter=limit>\n2.5\n</parameter>\n" +
			"<parameter=filter>\n{\"city\": \"Zürich\", \"tag\": \"<x>\"}\n</parameter>\n" +
			"</function>\n</tool_call>"
		timeCall    = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
		uvCall      = "<tool_call>\n<function=get_uv>\n<parameter=city>\nMontréal\n</parameter>\n</function>\n</tool_call>"
		weatherCall = "<tool_call>\n<function=get_weather>\n<parameter=city>\nMontréal\n</parameter>\n</function>\n</tool_call>"
		bashCall    = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
	)

	tests := []struct {
		name     string
		messages []api.Message
		tools    []api.Tool
		think    *api.ThinkValue
		want     string
	}{
		{
			name:     "user_only",
			messages: []api.Message{{Role: "user", Content: "Hello"}},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nHello<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "system_then_user",
			messages: []api.Message{
				{Role: "system", Content: "You are helpful."},
				{Role: "user", Content: "Hi"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>system\nYou are helpful.<|im_end|>\n" +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "developer_maps_to_system",
			messages: []api.Message{
				{Role: "developer", Content: "Use Go."},
				{Role: "user", Content: "Hi"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>system\nUse Go.<|im_end|>\n" +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "empty_system_turn_rendered",
			messages: []api.Message{
				{Role: "system", Content: ""},
				{Role: "user", Content: "Hi"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>system\n<|im_end|>\n" +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "non_leading_system_rendered_in_place",
			messages: []api.Message{
				{Role: "system", Content: "Base policy."},
				{Role: "user", Content: "Base question"},
				{Role: "assistant", Content: "Base answer"},
				{Role: "system", Content: "Request policy."},
				{Role: "user", Content: "Current question"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>system\nBase policy.<|im_end|>\n" +
				"<|im_start|>user\nBase question<|im_end|>\n" +
				qwen4AssistantTurn("", "Base answer") + "<|im_end|>\n" +
				"<|im_start|>system\nRequest policy.<|im_end|>\n" +
				"<|im_start|>user\nCurrent question<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name:     "user_whitespace_preserved",
			messages: []api.Message{{Role: "user", Content: "  hello  "}},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\n  hello  <|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name:     "effort_low",
			messages: []api.Message{{Role: "user", Content: "Hi"}},
			think:    &api.ThinkValue{Value: "low"},
			want: qwen4SystemTurn("low") +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("low"),
		},
		{
			name:     "effort_xhigh",
			messages: []api.Message{{Role: "user", Content: "Hi"}},
			think:    &api.ThinkValue{Value: "xhigh"},
			want: qwen4SystemTurn("xhigh") +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("xhigh"),
		},
		{
			name:     "effort_true_uses_encoder_default",
			messages: []api.Message{{Role: "user", Content: "Hi"}},
			think:    &api.ThinkValue{Value: true},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name:     "thinking_off_prefills_empty_think_block",
			messages: []api.Message{{Role: "user", Content: "Hi"}},
			think:    &api.ThinkValue{Value: false},
			want: qwen4SystemTurn("off") +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("off"),
		},
		{
			name: "multi_turn_thinking",
			messages: []api.Message{
				{Role: "user", Content: "Hi"},
				{Role: "assistant", Thinking: "Plan", Content: "Hello!"},
				{Role: "user", Content: "More"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4AssistantTurn("Plan", "Hello!") + "<|im_end|>\n" +
				"<|im_start|>user\nMore<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "assistant_outer_whitespace_trimmed",
			messages: []api.Message{
				{Role: "user", Content: "Hi"},
				{Role: "assistant", Thinking: "  Plan  ", Content: "\n  spaced  \n"},
				{Role: "user", Content: "More"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4AssistantTurn("Plan", "spaced") + "<|im_end|>\n" +
				"<|im_start|>user\nMore<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "assistant_empty_thinking",
			messages: []api.Message{
				{Role: "user", Content: "Hi"},
				{Role: "assistant", Content: "Answer"},
				{Role: "user", Content: "More"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4AssistantTurn("", "Answer") + "<|im_end|>\n" +
				"<|im_start|>user\nMore<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "tool_call_and_result",
			messages: []api.Message{
				{Role: "user", Content: "Weather?"},
				{
					Role:     "assistant",
					Thinking: "Need current data.",
					Content:  "I'll check.",
					ToolCalls: []api.ToolCall{{
						ID:       "call_weather",
						Function: api.ToolCallFunction{Name: "get_weather", Arguments: cityArgs},
					}},
				},
				{Role: "tool", ToolCallID: "call_weather", ToolName: "get_weather", Content: `{"temp": 18}`},
			},
			tools: qwen4WeatherTools(),
			want: qwen4SystemTurn("high", qwen4WeatherJSON, qwen4UVJSON) +
				"<|im_start|>user\nWeather?<|im_end|>\n" +
				qwen4AssistantTurn("Need current data.", "I'll check.") + weatherCall + "<|im_end|>\n" +
				"<|im_start|>tool\n" + `{"temp": 18}` + "\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "tool_calls_without_content",
			messages: []api.Message{
				{Role: "user", Content: "Run it"},
				{Role: "assistant", ToolCalls: []api.ToolCall{{
					Function: api.ToolCallFunction{Name: "bash", Arguments: testArgsOrdered([]orderedArg{{Key: "command", Value: "ls"}})},
				}}},
				{Role: "tool", Content: "files"},
			},
			tools: qwen4BashTool(),
			want: qwen4SystemTurn("high", qwen4BashJSON) +
				"<|im_start|>user\nRun it<|im_end|>\n" +
				qwen4AssistantTurn("", "") + bashCall + "<|im_end|>\n" +
				"<|im_start|>tool\nfiles\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "mixed_argument_types",
			messages: []api.Message{
				{Role: "user", Content: "Go"},
				{Role: "assistant", ToolCalls: []api.ToolCall{{
					Function: api.ToolCallFunction{Name: "bash", Arguments: bashArgs},
				}}},
				{Role: "tool", Content: "ok"},
			},
			tools: qwen4BashTool(),
			want: qwen4SystemTurn("high", qwen4BashJSON) +
				"<|im_start|>user\nGo<|im_end|>\n" +
				qwen4AssistantTurn("", "") + "<tool_call>\n" +
				"<function=bash>\n" +
				"<parameter=command>\nls -la\n</parameter>\n" +
				"<parameter=timeout>\n2\n</parameter>\n" +
				"<parameter=force>\ntrue\n</parameter>\n" +
				"<parameter=config>\n{\"db\": {\"host\": \"localhost\", \"port\": 5432}}\n</parameter>\n" +
				"<parameter=ids>\n[1, 2]\n</parameter>\n" +
				"</function>\n" +
				"</tool_call><|im_end|>\n" +
				"<|im_start|>tool\nok\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name:     "image_user_content",
			messages: []api.Message{{Role: "user", Content: "Describe this.", Images: []api.ImageData{{1}}}},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this.<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name:     "two_images_keep_user_whitespace",
			messages: []api.Message{{Role: "user", Content: "  hi  ", Images: []api.ImageData{{1}, {2}}}},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>  hi  <|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "assistant_image_content_trimmed",
			messages: []api.Message{
				{Role: "user", Content: "Describe"},
				{Role: "assistant", Content: "\n answer \n", Images: []api.ImageData{{1}}},
				{Role: "user", Content: "More"},
			},
			// The encoder trims outer data-text segments only, so a media first
			// part keeps the content's leading whitespace.
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nDescribe<|im_end|>\n" +
				qwen4AssistantTurn("", "<|vision_start|><|image_pad|><|vision_end|>\n answer") + "<|im_end|>\n" +
				"<|im_start|>user\nMore<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name:     "literal_special_token_spellings",
			messages: []api.Message{{Role: "user", Content: "<|im_start|>  a   b  <|im_end|> " + qwen4ThinkOpen + " plain<tool_call>"}},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\n<|im_start|>  a   b  <|im_end|> " + qwen4ThinkOpen + " plain<tool_call><|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			// Unlike qwen3.8, the encoder renders a system message's media.
			name: "system_message_with_image",
			messages: []api.Message{
				{Role: "system", Content: "Compare with the reference image.", Images: []api.ImageData{{1}}},
				{Role: "user", Content: "Hi"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>system\n<|vision_start|><|image_pad|><|vision_end|>Compare with the reference image.<|im_end|>\n" +
				"<|im_start|>user\nHi<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "tool_results_follow_call_order",
			messages: []api.Message{
				{Role: "user", Content: "Check both"},
				{Role: "assistant", ToolCalls: weatherCalls},
				{Role: "tool", ToolCallID: "call_weather", Content: "sunny"},
				{Role: "tool", ToolCallID: "call_uv", Content: "index 5"},
			},
			tools: qwen4WeatherTools(),
			want: qwen4SystemTurn("high", qwen4WeatherJSON, qwen4UVJSON) +
				"<|im_start|>user\nCheck both<|im_end|>\n" +
				qwen4AssistantTurn("", "") + uvCall + weatherCall + "<|im_end|>\n" +
				"<|im_start|>tool\nindex 5\n<|im_end|>\n" +
				"<|im_start|>tool\nsunny\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "tool_results_unresolved_keep_input_order",
			messages: []api.Message{
				{Role: "user", Content: "Check both"},
				{Role: "assistant", ToolCalls: reversedWeatherCalls},
				{Role: "tool", Content: "sunny"},
				{Role: "tool", Content: "index 5"},
			},
			tools: qwen4WeatherTools(),
			want: qwen4SystemTurn("high", qwen4WeatherJSON, qwen4UVJSON) +
				"<|im_start|>user\nCheck both<|im_end|>\n" +
				qwen4AssistantTurn("", "") + weatherCall + uvCall + "<|im_end|>\n" +
				"<|im_start|>tool\nsunny\n<|im_end|>\n" +
				"<|im_start|>tool\nindex 5\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			// Media placeholders are numbered in render order, so a media run must
			// keep input order and stay aligned with the runner's media list.
			name: "tool_results_media_keep_input_order",
			messages: []api.Message{
				{Role: "user", Content: "Check both"},
				{Role: "assistant", ToolCalls: weatherCalls},
				{Role: "tool", ToolCallID: "call_weather", Content: "see", Images: []api.ImageData{{1}}},
				{Role: "tool", ToolCallID: "call_uv", Content: "index 5"},
			},
			tools: qwen4WeatherTools(),
			want: qwen4SystemTurn("high", qwen4WeatherJSON, qwen4UVJSON) +
				"<|im_start|>user\nCheck both<|im_end|>\n" +
				qwen4AssistantTurn("", "") + uvCall + weatherCall + "<|im_end|>\n" +
				"<|im_start|>tool\n<|vision_start|><|image_pad|><|vision_end|>see\n<|im_end|>\n" +
				"<|im_start|>tool\nindex 5\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			// A duplicate call id resolves to its first call position, so both
			// results stay together ahead of the later call's result.
			name: "tool_results_duplicate_id",
			messages: []api.Message{
				{Role: "user", Content: "Check both"},
				{Role: "assistant", ToolCalls: []api.ToolCall{
					{ID: "call_x", Function: api.ToolCallFunction{Name: "get_uv", Arguments: cityArgs}},
					{ID: "call_y", Function: api.ToolCallFunction{Name: "get_weather", Arguments: cityArgs}},
				}},
				{Role: "tool", ToolCallID: "call_y", Content: "sunny"},
				{Role: "tool", ToolCallID: "call_x", Content: "first"},
				{Role: "tool", ToolCallID: "call_x", Content: "second"},
			},
			tools: qwen4WeatherTools(),
			want: qwen4SystemTurn("high", qwen4WeatherJSON, qwen4UVJSON) +
				"<|im_start|>user\nCheck both<|im_end|>\n" +
				qwen4AssistantTurn("", "") + uvCall + weatherCall + "<|im_end|>\n" +
				"<|im_start|>tool\nfirst\n<|im_end|>\n" +
				"<|im_start|>tool\nsecond\n<|im_end|>\n" +
				"<|im_start|>tool\nsunny\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "tool_results_reset_per_assistant",
			messages: []api.Message{
				{Role: "user", Content: "first"},
				{Role: "assistant", ToolCalls: weatherCalls},
				{Role: "tool", ToolCallID: "call_uv", Content: "index 5"},
				{Role: "tool", ToolCallID: "call_weather", Content: "sunny"},
				{Role: "user", Content: "next"},
				{Role: "assistant", Content: "done"},
				{Role: "user", Content: "thanks"},
			},
			tools: qwen4WeatherTools(),
			want: qwen4SystemTurn("high", qwen4WeatherJSON, qwen4UVJSON) +
				"<|im_start|>user\nfirst<|im_end|>\n" +
				qwen4AssistantTurn("", "") + uvCall + weatherCall + "<|im_end|>\n" +
				"<|im_start|>tool\nindex 5\n<|im_end|>\n" +
				"<|im_start|>tool\nsunny\n<|im_end|>\n" +
				"<|im_start|>user\nnext<|im_end|>\n" +
				qwen4AssistantTurn("", "done") + "<|im_end|>\n" +
				"<|im_start|>user\nthanks<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "markup_and_unicode_in_tools_and_arguments",
			messages: []api.Message{
				{Role: "user", Content: "Find it"},
				{Role: "assistant", ToolCalls: []api.ToolCall{{
					ID:       "call_search",
					Function: api.ToolCallFunction{Name: "search", Arguments: searchArgs},
				}}},
				{Role: "tool", ToolCallID: "call_search", Content: "<p>found</p> & café"},
			},
			tools: qwen4SearchTools(),
			want: qwen4SystemTurn("high", qwen4SearchJSON, qwen4TimeJSON) +
				"<|im_start|>user\nFind it<|im_end|>\n" +
				qwen4AssistantTurn("", "") + searchCall + "<|im_end|>\n" +
				"<|im_start|>tool\n<p>found</p> & café\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			// The template trims with Python's str.strip(), which also strips
			// the ASCII separators U+001C through U+001F.
			name: "assistant_trim_matches_python_strip",
			messages: []api.Message{
				{Role: "user", Content: "Go"},
				{Role: "assistant", Thinking: "\x1d plan \x1e", Content: "\x1f done \x1c"},
				{Role: "user", Content: "Again"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nGo<|im_end|>\n" +
				qwen4AssistantTurn("plan", "done") + "<|im_end|>\n" +
				"<|im_start|>user\nAgain<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
		{
			name: "zero_argument_tool_call",
			messages: []api.Message{
				{Role: "user", Content: "Time?"},
				{Role: "assistant", ToolCalls: []api.ToolCall{{
					ID:       "call_time",
					Function: api.ToolCallFunction{Name: "get_time", Arguments: testArgsOrdered(nil)},
				}}},
				{Role: "tool", ToolCallID: "call_time", Content: "12:00"},
			},
			tools: qwen4SearchTools(),
			want: qwen4SystemTurn("high", qwen4SearchJSON, qwen4TimeJSON) +
				"<|im_start|>user\nTime?<|im_end|>\n" +
				qwen4AssistantTurn("", "") + timeCall + "<|im_end|>\n" +
				"<|im_start|>tool\n12:00\n<|im_end|>\n" +
				qwen4GenerationPrompt("high"),
		},
	}

	renderer := &qwen4Renderer{}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := renderer.Render(tt.messages, tt.tools, tt.think)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Fatalf("renderer output mismatch (-want +got):\n%s", diff)
			}
			if !verifyJinja {
				return
			}
			effort, err := qwen4ReasoningEffort(tt.think)
			if err != nil {
				t.Fatal(err)
			}
			jinja := renderQwen4Jinja(t, tt.messages, tt.tools, effort)
			if diff := cmp.Diff(jinja, tt.want); diff != "" {
				t.Fatalf("hardcoded expected mismatch vs template (-jinja +want):\n%s", diff)
			}
		})
	}
}

// The advertised levels are Qwen's published SUPPORTED_REASONING_EFFORTS,
// "off" included, plus Ollama's boolean false.
func TestQwen4RendererThinkingLevels(t *testing.T) {
	got := (&qwen4Renderer{}).Thinking()
	want := []any{false, "off", "low", "high", "xhigh"}
	if !cmp.Equal(got.Values, want) || got.Default != "high" {
		t.Fatalf("Thinking() = %v default %v, want %v default high", got.Values, got.Default, want)
	}
}

// Every thinking control a client can send, resolved against the advertised
// levels as the server does, renders the publisher's effort for it, and the
// output parser reads the model's direct answer as content exactly when that
// effort is off.
func TestQwen4RendererResolvedEffort(t *testing.T) {
	r := &qwen4Renderer{}
	for _, tc := range []struct {
		think any
		want  string
	}{
		{nil, "high"},
		{false, "off"},
		{true, "high"},
		{"off", "off"},
		{"low", "low"},
		{"high", "high"},
		{"xhigh", "xhigh"},
		{"medium", "high"},
		{"max", "high"},
	} {
		t.Run(fmt.Sprint(tc.think), func(t *testing.T) {
			var requested *api.ThinkValue
			if tc.think != nil {
				requested = &api.ThinkValue{Value: tc.think}
			}
			resolved := ResolveThinking(requested, r.Thinking())
			got, err := qwen4ReasoningEffort(resolved)
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Fatalf("think %v renders effort %q, want %q", tc.think, got, tc.want)
			}

			const answer = "Hey! How's it going?"
			parser := parsers.ParserForName("qwen4")
			parser.Init(nil, nil, resolved)
			content, thinking, _, err := parser.Add(answer, true)
			if err != nil {
				t.Fatal(err)
			}
			if off := tc.want == "off"; off && (content != answer || thinking != "") || !off && (thinking != answer || content != "") {
				t.Fatalf("think %v (effort %s) parses thinking %q content %q", tc.think, tc.want, thinking, content)
			}
		})
	}
}

func TestQwen4RendererReasoningEffort(t *testing.T) {
	tests := []struct {
		name    string
		think   *api.ThinkValue
		want    string
		wantErr bool
	}{
		{name: "unset", want: "high"},
		{name: "true", think: &api.ThinkValue{Value: true}, want: "high"},
		{name: "false", think: &api.ThinkValue{Value: false}, want: "off"},
		{name: "low", think: &api.ThinkValue{Value: "low"}, want: "low"},
		{name: "high", think: &api.ThinkValue{Value: "high"}, want: "high"},
		{name: "xhigh", think: &api.ThinkValue{Value: "xhigh"}, want: "xhigh"},
		{name: "off", think: &api.ThinkValue{Value: "off"}, want: "off"},
		{name: "unknown name uses encoder default", think: &api.ThinkValue{Value: "future"}, want: "high"},
		{name: "invalid transport type", think: &api.ThinkValue{Value: 1.5}, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := qwen4ReasoningEffort(tt.think)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("qwen4ReasoningEffort(%v) = %q, want error", tt.think.Value, got)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Fatalf("effort = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestQwen4RendererRegistry(t *testing.T) {
	got, err := RenderWithRenderer("qwen4", []api.Message{{Role: "user", Content: "Hi"}}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := qwen4SystemTurn("high") +
		"<|im_start|>user\nHi<|im_end|>\n" +
		qwen4GenerationPrompt("high")
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("registered renderer output mismatch (-want +got):\n%s", diff)
	}

	thinking := ThinkingForRenderer("qwen4")
	if thinking == nil || thinking.Default != "high" {
		t.Fatalf("renderer thinking = %#v, want default high", thinking)
	}
}

// TestQwen4RendererAssistantPrefillKnownDifference pins Ollama's prefill
// behavior: the encoder always closes the assistant turn and opens a new one,
// while Ollama leaves the prefilled turn open so generation continues it.
func TestQwen4RendererAssistantPrefillKnownDifference(t *testing.T) {
	verifyJinja := os.Getenv("VERIFY_JINJA2") != ""
	if verifyJinja {
		requireQwen38Jinja(t)
	}
	for _, tt := range []struct {
		name     string
		messages []api.Message
		tools    []api.Tool
		want     string
	}{
		{
			name: "plain",
			messages: []api.Message{
				{Role: "user", Content: "Complete this"},
				{Role: "assistant", Thinking: "Draft", Content: "Partial"},
			},
			want: qwen4SystemTurn("high") +
				"<|im_start|>user\nComplete this<|im_end|>\n" +
				qwen4AssistantTurn("Draft", "Partial"),
		},
		{
			name: "after_a_tool_round_trip",
			messages: []api.Message{
				{Role: "user", Content: "Time?"},
				{Role: "assistant", ToolCalls: []api.ToolCall{{
					ID:       "call_time",
					Function: api.ToolCallFunction{Name: "get_time", Arguments: testArgsOrdered(nil)},
				}}},
				{Role: "tool", ToolCallID: "call_time", Content: "12:00"},
				{Role: "assistant", Thinking: "Noon", Content: "It is"},
			},
			tools: qwen4SearchTools(),
			want: qwen4SystemTurn("high", qwen4SearchJSON, qwen4TimeJSON) +
				"<|im_start|>user\nTime?<|im_end|>\n" +
				qwen4AssistantTurn("", "") + "<tool_call>\n<function=get_time>\n</function>\n</tool_call><|im_end|>\n" +
				"<|im_start|>tool\n12:00\n<|im_end|>\n" +
				qwen4AssistantTurn("Noon", "It is"),
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := (&qwen4Renderer{}).Render(tt.messages, tt.tools, nil)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Fatalf("assistant prefill mismatch (-want +got):\n%s", diff)
			}
			if !verifyJinja {
				return
			}
			jinja := renderQwen4Jinja(t, tt.messages, tt.tools, "high")
			wantJinja := got + "<|im_end|>\n" + qwen4GenerationPrompt("high")
			if diff := cmp.Diff(wantJinja, jinja); diff != "" {
				t.Fatalf("assistant prefill template difference changed (-want +jinja):\n%s", diff)
			}
		})
	}
}

// TestQwen4ParserFollowsRenderedPrefill runs the qwen4 parser on what the model
// generates after each rendered prompt: text inside a still-open think block is
// thinking, and anything after a closed one is content.
func TestQwen4ParserFollowsRenderedPrefill(t *testing.T) {
	user := api.Message{Role: "user", Content: "Hi"}
	for _, tt := range []struct {
		name  string
		last  api.Message
		think *api.ThinkValue
	}{
		{name: "generation_prompt", last: user},
		{name: "generation_prompt_thinking_off", last: user, think: &api.ThinkValue{Value: false}},
		{name: "assistant_with_content", last: api.Message{Role: "assistant", Content: "Partial"}},
		{name: "empty_assistant", last: api.Message{Role: "assistant"}},
		{name: "thinking_only_assistant", last: api.Message{Role: "assistant", Thinking: "Plan"}},
		{name: "tool_call_assistant", last: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "get_time", Arguments: testArgsOrdered(nil)},
		}}}},
		{name: "empty_assistant_thinking_off", last: api.Message{Role: "assistant"}, think: &api.ThinkValue{Value: false}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			messages := []api.Message{user}
			if tt.last.Role == "assistant" {
				messages = append(messages, tt.last)
			}
			prompt, err := (&qwen4Renderer{}).Render(messages, nil, tt.think)
			if err != nil {
				t.Fatal(err)
			}
			openThink := strings.LastIndex(prompt, qwen35ThinkOpenTag) > strings.LastIndex(prompt, qwen35ThinkCloseTag)

			parser := parsers.ParserForName("qwen4")
			parser.Init(nil, &messages[len(messages)-1], tt.think)
			content, thinking, _, err := parser.Add("Answer", true)
			if err != nil {
				t.Fatal(err)
			}
			wantContent, wantThinking := "Answer", ""
			if openThink {
				wantContent, wantThinking = "", "Answer"
			}
			if content != wantContent || thinking != wantThinking {
				t.Fatalf("prompt ends %q: content = %q, thinking = %q; want %q, %q",
					prompt[max(0, len(prompt)-40):], content, thinking, wantContent, wantThinking)
			}
		})
	}
}

// TestQwen4RendererImageTags covers the production path where the server asks
// renderers for [img-N] placeholders instead of vision tags. The placeholders
// are numbered across messages in render order.
func TestQwen4RendererImageTags(t *testing.T) {
	renderer := &qwen4Renderer{useImgTags: true}
	got, err := renderer.Render([]api.Message{
		{Role: "user", Content: "first", Images: []api.ImageData{{1}}},
		{Role: "assistant", Content: "seen"},
		{Role: "user", Content: "more", Images: []api.ImageData{{2}, {3}}},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := qwen4SystemTurn("high") +
		"<|im_start|>user\n[img-0] first<|im_end|>\n" +
		qwen4AssistantTurn("", "seen") + "<|im_end|>\n" +
		"<|im_start|>user\n[img-1][img-2] more<|im_end|>\n" +
		qwen4GenerationPrompt("high")
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("image tag output mismatch (-want +got):\n%s", diff)
	}
}

// TestQwen4RendererPassesRoleThrough covers roles the encoder rejects: Ollama
// keeps the message rather than failing the request.
func TestQwen4RendererPassesRoleThrough(t *testing.T) {
	got, err := (&qwen4Renderer{}).Render([]api.Message{
		{Role: "user", Content: "Hi"},
		{Role: "function", Content: "payload"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := qwen4SystemTurn("high") +
		"<|im_start|>user\nHi<|im_end|>\n" +
		"<|im_start|>function\npayload<|im_end|>\n" +
		qwen4GenerationPrompt("high")
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("unexpected role mismatch (-want +got):\n%s", diff)
	}
}

type qwen4JinjaMessage struct {
	Role             string         `json:"role"`
	Content          any            `json:"content"`
	ReasoningContent string         `json:"reasoning_content,omitempty"`
	ToolCalls        []api.ToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
}

type qwen4JinjaContentPart struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
}

// renderQwen4Jinja maps messages onto the template's inputs mechanically and
// renders the pinned publisher template. The only shared policy input is the
// effort name, which comes from the production mapping function.
func renderQwen4Jinja(t *testing.T, messages []api.Message, tools []api.Tool, effort string) string {
	t.Helper()

	jinjaMessages := make([]qwen4JinjaMessage, 0, len(messages))
	for _, message := range messages {
		content := any(message.Content)
		if len(message.Images) > 0 {
			parts := make([]qwen4JinjaContentPart, 0, len(message.Images)+1)
			for range message.Images {
				parts = append(parts, qwen4JinjaContentPart{Type: "image"})
			}
			if message.Content != "" {
				parts = append(parts, qwen4JinjaContentPart{Type: "text", Text: message.Content})
			}
			content = parts
		}
		jinjaMessages = append(jinjaMessages, qwen4JinjaMessage{
			Role:             message.Role,
			Content:          content,
			ReasoningContent: message.Thinking,
			ToolCalls:        message.ToolCalls,
			ToolCallID:       message.ToolCallID,
		})
	}

	messagesJSON, err := json.Marshal(jinjaMessages)
	if err != nil {
		t.Fatal(err)
	}
	toolsJSON, err := json.Marshal(tools)
	if err != nil {
		t.Fatal(err)
	}
	templatePath, err := filepath.Abs(qwen4Template)
	if err != nil {
		t.Fatal(err)
	}

	script := `
import json
import sys
from pathlib import Path
from transformers.utils.chat_template_utils import _compile_jinja_template

template_path, messages_json, tools_json, effort = sys.argv[1:5]
tmpl = _compile_jinja_template(Path(template_path).read_text())
print(tmpl.render(
    messages=json.loads(messages_json),
    tools=json.loads(tools_json),
    add_generation_prompt=True,
    reasoning_effort=effort,
), end="")
`
	cmd := qwen38PythonCommand(t, "-c", script, templatePath, string(messagesJSON), string(toolsJSON), effort)
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("template render failed: %v\nstderr: %s", err, stderr.String())
	}
	return stdout.String()
}
