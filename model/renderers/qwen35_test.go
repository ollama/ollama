package renderers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestMolmoWeb2Renderer(t *testing.T) {
	const action = "<tool_call>\n{\"name\":\"computer_use\",\"arguments\":{\"action\":\"wait\"}}\n</tool_call>"
	msgs := []api.Message{
		{Role: "system", Content: "molmoweb"},
		{Role: "user", Content: "Click Continue."},
		{Role: "assistant", Content: action},
		{Role: "user", Images: []api.ImageData{{1}}, Content: "\nHere is the next screenshot."},
	}
	want := "<|im_start|>system\nmolmoweb<|im_end|>\n" +
		"<|im_start|>user\nClick Continue.<|im_end|>\n" +
		"<|im_start|>assistant\n" + action + "<|im_end|>\n" +
		"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\nHere is the next screenshot.<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n\n</think>\n\n"
	for _, think := range []*api.ThinkValue{nil, {Value: false}, {Value: true}} {
		got, err := RenderWithRenderer("molmoweb2", msgs, nil, think)
		if err != nil {
			t.Fatal(err)
		}
		if got != want {
			t.Errorf("think=%v: got %q, want %q", think, got, want)
		}

		const prefix = "<tool_call>"
		prefilled := append(msgs, api.Message{Role: "assistant", Content: prefix})
		got, err = RenderWithRenderer("molmoweb2", prefilled, nil, think)
		if err != nil {
			t.Fatal(err)
		}
		if got != want+prefix {
			t.Errorf("prefill with think=%v: got %q, want %q", think, got, want+prefix)
		}
	}
	if ThinkingForRenderer("molmoweb2") != nil {
		t.Error("MolmoWeb2 must not advertise thinking")
	}
}

func TestMolmoWeb2RendererReplaysLiteralThinkTags(t *testing.T) {
	const action = `<tool_call>{"name":"computer_use","arguments":{"action":"type","text":"<think>label</think>"}}</tool_call>`
	r := &Qwen35Renderer{variant: qwen35RendererMolmoWeb2, emitEmptyThinkOnNoThink: true, useImgTags: true}
	got, err := r.Render([]api.Message{
		{Role: "user", Images: []api.ImageData{{1}}, Content: "Type markup."},
		{Role: "assistant", Content: action},
		{Role: "user", Images: []api.ImageData{{2}}, Content: "Continue."},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := "<|im_start|>user\n[img-0] Type markup.<|im_end|>\n" +
		"<|im_start|>assistant\n" + action + "<|im_end|>\n" +
		"<|im_start|>user\n[img-1] Continue.<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n\n</think>\n\n"
	if got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestQwen35RendererUsesXMLToolCallingFormat(t *testing.T) {
	renderer := &Qwen35Renderer{isThinking: true}
	msgs := []api.Message{
		{Role: "system", Content: "You are a helpful assistant."},
		{Role: "user", Content: "What's the weather in Paris?"},
		{
			Role:    "assistant",
			Content: "I'll check.",
			ToolCalls: []api.ToolCall{
				{
					Function: api.ToolCallFunction{
						Name: "get_weather",
						Arguments: testArgsOrdered([]orderedArg{
							{Key: "location", Value: "Paris"},
						}),
					},
				},
			},
		},
		{Role: "tool", Content: "22C"},
		{Role: "user", Content: "Thanks"},
	}
	tools := []api.Tool{
		{
			Type: "function",
			Function: api.ToolFunction{
				Name: "get_weather",
				Parameters: api.ToolFunctionParameters{
					Type: "object",
					Properties: testPropsOrdered([]orderedProp{
						{
							Key: "location",
							Value: api.ToolProperty{
								Type: api.PropertyType{"string"},
							},
						},
					}),
					Required: []string{"location"},
				},
			},
		},
	}

	got, err := renderer.Render(msgs, tools, nil)
	if err != nil {
		t.Fatalf("render failed: %v", err)
	}

	if !strings.Contains(got, "<tools>") {
		t.Fatalf("expected tools section in prompt, got:\n%s", got)
	}
	if !strings.Contains(got, "<function=example_function_name>") {
		t.Fatalf("expected xml-style tool call instructions, got:\n%s", got)
	}

	wantToolCall := "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>"
	if !strings.Contains(got, wantToolCall) {
		t.Fatalf("expected xml tool call payload, got:\n%s", got)
	}

	toolsIdx := strings.Index(got, "# Tools")
	systemIdx := strings.Index(got, "You are a helpful assistant.")
	if toolsIdx == -1 || systemIdx == -1 || systemIdx < toolsIdx {
		t.Fatalf("expected system prompt appended after tool instructions, got:\n%s", got)
	}
}

func TestQwen35RendererNoThinkPrefill(t *testing.T) {
	renderer := &Qwen35Renderer{isThinking: true, emitEmptyThinkOnNoThink: true}
	msgs := []api.Message{
		{Role: "user", Content: "hello"},
	}

	got, err := renderer.Render(msgs, nil, &api.ThinkValue{Value: false})
	if err != nil {
		t.Fatalf("render failed: %v", err)
	}

	if !strings.HasSuffix(got, "<|im_start|>assistant\n<think>\n\n</think>\n\n") {
		t.Fatalf("expected explicit no-think prefill, got:\n%s", got)
	}
}

// With thinking off, the generation prompt ends in an empty think block, so
// the reference template keeps that block on every assistant turn after the
// last user message. Rendering those turns without it changes the prompt the
// model already saw, which loses the cached prefix on each step of a tool loop.
func TestQwen35RendererNoThinkToolLoopKeepsEmptyThinkBlock(t *testing.T) {
	renderer := rendererForName("qwen3.5")
	noThink := &api.ThinkValue{Value: false}
	user := api.Message{Role: "user", Content: "What is the weather in Paris?"}

	first, err := renderer.Render([]api.Message{user}, qwen35WeatherUVTools(), noThink)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(first, "<|im_start|>assistant\n<think>\n\n</think>\n\n") {
		t.Fatalf("expected an empty think block in the generation prompt, got:\n%s", first)
	}

	call := api.ToolCall{Function: api.ToolCallFunction{
		Name:      "get_weather",
		Arguments: testArgsOrdered([]orderedArg{{Key: "location", Value: "Paris"}}),
	}}
	toolCall := "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>"

	tests := []struct {
		name string
		msgs []api.Message
		want string
	}{
		{
			name: "tool call after the last user message",
			msgs: []api.Message{user, {Role: "assistant", ToolCalls: []api.ToolCall{call}}, {Role: "tool", Content: "sunny"}},
			want: "<|im_start|>assistant\n<think>\n\n</think>\n\n" + toolCall + "<|im_end|>\n",
		},
		{
			name: "answer after the tool result",
			msgs: []api.Message{user, {Role: "assistant", ToolCalls: []api.ToolCall{call}}, {Role: "tool", Content: "sunny"}, {Role: "assistant", Content: "It is sunny."}, {Role: "user", Content: "Thanks"}},
			want: "<|im_start|>assistant\n" + toolCall + "<|im_end|>\n",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := renderer.Render(tt.msgs, qwen35WeatherUVTools(), noThink)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(got, tt.want) {
				t.Fatalf("expected %q in prompt, got:\n%s", tt.want, got)
			}
		})
	}

	// The prompt for the next step must extend the one the model generated from.
	second, err := renderer.Render(tests[0].msgs, qwen35WeatherUVTools(), noThink)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(second, first) {
		t.Fatalf("next prompt does not extend the previous one:\nprevious:\n%s\nnext:\n%s", first, second)
	}
}

func TestQwen35RendererBackToBackToolCallsAndResponses(t *testing.T) {
	renderer := &Qwen35Renderer{isThinking: true}

	msgs := []api.Message{
		{Role: "system", Content: "You are a helpful assistant."},
		{Role: "user", Content: "Run add and multiply."},
		{
			Role:     "assistant",
			Content:  "I'll run both now.",
			Thinking: "Need to call add and multiply.",
			ToolCalls: []api.ToolCall{
				{
					Function: api.ToolCallFunction{
						Name: "add",
						Arguments: testArgsOrdered([]orderedArg{
							{Key: "a", Value: 2},
							{Key: "b", Value: 3},
						}),
					},
				},
				{
					Function: api.ToolCallFunction{
						Name: "multiply",
						Arguments: testArgsOrdered([]orderedArg{
							{Key: "x", Value: 4},
							{Key: "y", Value: 5},
						}),
					},
				},
			},
		},
		{Role: "tool", Content: "5"},
		{Role: "tool", Content: "20"},
		{Role: "user", Content: "Summarize the results."},
	}

	got, err := renderer.Render(msgs, qwen35MathTools(), nil)
	if err != nil {
		t.Fatalf("render failed: %v", err)
	}

	if strings.Contains(got, "Need to call add and multiply.") {
		t.Fatalf("did not expect historical reasoning block in this sequence, got:\n%s", got)
	}

	wantToolCalls := `<tool_call>
<function=add>
<parameter=a>
2
</parameter>
<parameter=b>
3
</parameter>
</function>
</tool_call>
<tool_call>
<function=multiply>
<parameter=x>
4
</parameter>
<parameter=y>
5
</parameter>
</function>
</tool_call>`
	if !strings.Contains(got, wantToolCalls) {
		t.Fatalf("expected back-to-back tool calls, got:\n%s", got)
	}

	wantToolResponses := `<|im_start|>user
<tool_response>
5
</tool_response>
<tool_response>
20
</tool_response><|im_end|>`
	if !strings.Contains(got, wantToolResponses) {
		t.Fatalf("expected grouped back-to-back tool responses, got:\n%s", got)
	}

	if !strings.HasSuffix(got, "<|im_start|>assistant\n<think>\n") {
		t.Fatalf("expected assistant thinking prefill at end, got:\n%s", got)
	}
}

func TestQwen35RendererInterleavedThinkingAndTools(t *testing.T) {
	renderer := &Qwen35Renderer{isThinking: true}

	msgs := []api.Message{
		{Role: "system", Content: "You are a helpful assistant."},
		{Role: "user", Content: "Plan a picnic in Paris."},
		{
			Role:     "assistant",
			Content:  "Checking weather first.",
			Thinking: "Need weather before giving advice.",
			ToolCalls: []api.ToolCall{
				{
					Function: api.ToolCallFunction{
						Name: "get_weather",
						Arguments: testArgsOrdered([]orderedArg{
							{Key: "location", Value: "Paris"},
						}),
					},
				},
			},
		},
		{Role: "tool", Content: "22C"},
		{
			Role:     "assistant",
			Content:  "Checking UV too.",
			Thinking: "Need UV index for sunscreen advice.",
			ToolCalls: []api.ToolCall{
				{
					Function: api.ToolCallFunction{
						Name: "get_uv",
						Arguments: testArgsOrdered([]orderedArg{
							{Key: "location", Value: "Paris"},
						}),
					},
				},
			},
		},
		{Role: "tool", Content: "5"},
	}

	got, err := renderer.Render(msgs, qwen35WeatherUVTools(), nil)
	if err != nil {
		t.Fatalf("render failed: %v", err)
	}

	wantFirstTurn := `<|im_start|>assistant
<think>
Need weather before giving advice.
</think>

Checking weather first.

<tool_call>
<function=get_weather>
<parameter=location>
Paris
</parameter>
</function>
</tool_call><|im_end|>`
	if !strings.Contains(got, wantFirstTurn) {
		t.Fatalf("expected first assistant thinking/tool sequence, got:\n%s", got)
	}

	wantSecondTurn := `<|im_start|>assistant
<think>
Need UV index for sunscreen advice.
</think>

Checking UV too.

<tool_call>
<function=get_uv>
<parameter=location>
Paris
</parameter>
</function>
</tool_call><|im_end|>`
	if !strings.Contains(got, wantSecondTurn) {
		t.Fatalf("expected second assistant thinking/tool sequence, got:\n%s", got)
	}

	if !strings.HasSuffix(got, "<|im_start|>assistant\n<think>\n") {
		t.Fatalf("expected assistant thinking prefill at end, got:\n%s", got)
	}
}

func TestQwen35RendererAssistantPrefillWithThinking(t *testing.T) {
	renderer := &Qwen35Renderer{isThinking: true}
	msgs := []api.Message{
		{Role: "user", Content: "Write two words."},
		{
			Role:     "assistant",
			Thinking: "Keep it short.",
			Content:  "Hello world",
		},
	}

	got, err := renderer.Render(msgs, nil, nil)
	if err != nil {
		t.Fatalf("render failed: %v", err)
	}

	want := `<|im_start|>user
Write two words.<|im_end|>
<|im_start|>assistant
<think>
Keep it short.
</think>

Hello world`
	if got != want {
		t.Fatalf("unexpected prefill output\n--- got ---\n%s\n--- want ---\n%s", got, want)
	}
}

func qwen35MathTools() []api.Tool {
	return []api.Tool{
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "add",
				Description: "Add two numbers",
				Parameters: api.ToolFunctionParameters{
					Type: "object",
					Properties: testPropsOrdered([]orderedProp{
						{
							Key: "a",
							Value: api.ToolProperty{
								Type: api.PropertyType{"integer"},
							},
						},
						{
							Key: "b",
							Value: api.ToolProperty{
								Type: api.PropertyType{"integer"},
							},
						},
					}),
					Required: []string{"a", "b"},
				},
			},
		},
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "multiply",
				Description: "Multiply two numbers",
				Parameters: api.ToolFunctionParameters{
					Type: "object",
					Properties: testPropsOrdered([]orderedProp{
						{
							Key: "x",
							Value: api.ToolProperty{
								Type: api.PropertyType{"integer"},
							},
						},
						{
							Key: "y",
							Value: api.ToolProperty{
								Type: api.PropertyType{"integer"},
							},
						},
					}),
					Required: []string{"x", "y"},
				},
			},
		},
	}
}

func qwen35WeatherUVTools() []api.Tool {
	return []api.Tool{
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "get_weather",
				Description: "Get weather for a location",
				Parameters: api.ToolFunctionParameters{
					Type: "object",
					Properties: testPropsOrdered([]orderedProp{
						{
							Key: "location",
							Value: api.ToolProperty{
								Type: api.PropertyType{"string"},
							},
						},
					}),
					Required: []string{"location"},
				},
			},
		},
		{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "get_uv",
				Description: "Get UV index for a location",
				Parameters: api.ToolFunctionParameters{
					Type: "object",
					Properties: testPropsOrdered([]orderedProp{
						{
							Key: "location",
							Value: api.ToolProperty{
								Type: api.PropertyType{"string"},
							},
						},
					}),
					Required: []string{"location"},
				},
			},
		},
	}
}
