package renderers

import "testing"

func TestToolCallFramesRequireMatchingParser(t *testing.T) {
	for _, tt := range []struct {
		renderer, parser, open string
	}{
		{"gemma4-small", "gemma4-no-thinking", "<|tool_call>call:"},
		{"gemma4-nemotron", "gemma4", "<|tool_call>call:"},
		{"qwen3.8", "qwen3.5", "<tool_call>\n<function="},
		{"mimo-v2.6", "qwen3.5", "<tool_call><function="},
		{"lfm3-omni", "lfm3-omni", "<tool_call>\n<function="},
		{"gemma4-large", "qwen3.5", ""},
		{"qwen4", "qwen4", ""},
	} {
		t.Run(tt.renderer+"/"+tt.parser, func(t *testing.T) {
			frames := ToolCallFramesForRenderer(tt.renderer, tt.parser)
			if tt.open == "" {
				if frames != nil {
					t.Fatal("unregistered renderer/parser pair returned frames")
				}
			} else if frames == nil || frames.Open != tt.open || frames.Close == "" {
				t.Fatalf("unexpected tool call frames: %+v", frames)
			}
		})
	}
}
