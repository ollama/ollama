package renderers

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

// Prompts from nvidia/Nemotron-Labs-Cascade-3-30B-A3B's chat_template.jinja.
func TestNemotronCascade3(t *testing.T) {
	const name = "nemotron-cascade-3"
	wantThinking := &model.Thinking{Values: []any{false, true}, Default: true}
	if diff := cmp.Diff(wantThinking, ThinkingForRenderer(name)); diff != "" {
		t.Fatalf("thinking options (-want +got):\n%s", diff)
	}
	for _, tc := range []nemotronReferenceCase{
		{
			name: "default thinking and literal toggles",
			messages: []api.Message{
				{Role: "system", Content: "Use /think"},
				{Role: "user", Content: "  Explain /no_think  "},
			},
			expected: "<|im_start|>system\nUse /think<|im_end|>\n" +
				"<|im_start|>user\n  Explain /no_think  <|im_end|>\n" +
				"<|im_start|>assistant\n<think>",
		},
		{
			name: "instruct mode retains inline history",
			messages: []api.Message{
				{Role: "user", Content: "One"},
				{Role: "assistant", Content: "<think>earlier</think>First"},
				{Role: "user", Content: "Two /think"},
			},
			think: thinkFalse(),
			expected: "<|im_start|>system\n<|im_end|>\n" +
				"<|im_start|>user\nOne<|im_end|>\n" +
				"<|im_start|>assistant\n<think>earlier</think>First<|im_end|>\n" +
				"<|im_start|>user\nTwo /think<|im_end|>\n" +
				"<|im_start|>assistant\n<think></think>",
		},
		{
			name: "tool results and reasoning across turns",
			messages: []api.Message{
				{Role: "user", Content: "Look up both"},
				{Role: "assistant", Thinking: "  look up  ", ToolCalls: []api.ToolCall{
					{Function: api.ToolCallFunction{Name: "first"}},
					{Function: api.ToolCallFunction{Name: "second"}},
				}},
				{Role: "tool", Content: "one"},
				{Role: "tool", Content: "two"},
				{Role: "assistant", Thinking: "\ncombine\n", Content: "  Both  "},
				{Role: "user", Content: "Again"},
			},
			think: thinkTrue(),
			expected: "<|im_start|>system\n<|im_end|>\n" +
				"<|im_start|>user\nLook up both<|im_end|>\n" +
				"<|im_start|>assistant\n<think>look up</think>\n" +
				"<tool_call>\n<function=first>\n</function>\n</tool_call>\n" +
				"<tool_call>\n<function=second>\n</function>\n</tool_call>\n<|im_end|>\n" +
				"<|im_start|>tool\n<tool_response>\none\n</tool_response>\n" +
				"<tool_response>\ntwo\n</tool_response>\n<|im_end|>\n" +
				"<|im_start|>assistant\n<think>combine</think>Both<|im_end|>\n" +
				"<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n<think>",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := RenderWithRenderer(name, tc.messages, tc.tools, tc.think)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tc.expected, got); diff != "" {
				t.Fatalf("prompt (-want +got):\n%s", diff)
			}
		})
	}
}
