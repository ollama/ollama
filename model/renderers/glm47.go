package renderers

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

// GLM47Renderer renders messages for GLM-4.7 models.
//
// GLM-4.7 Thinking Modes (ref: https://docs.z.ai/guides/capabilities/thinking-mode):
//
//  1. INTERLEAVED THINKING
//     The model thinks between tool calls and after receiving tool results.
//     This enables complex step-by-step reasoning: interpreting each tool output
//     before deciding what to do next. Thinking blocks are preserved and returned
//     with tool results to maintain reasoning continuity.
//
//  2. PRESERVED THINKING
//     The model retains reasoning content from previous assistant turns in context.
//     This preserves reasoning continuity across multi-turn conversations. The
//     upstream API has a "clear_thinking" parameter to control this:
//     - clear_thinking=true:  clears reasoning from previous turns (outputs </think>)
//     - clear_thinking=false: preserves <think>...</think> blocks from previous turns
//
//  3. TURN-LEVEL THINKING
//     Controls whether the model should reason on each turn. The upstream API
//     uses "enable_thinking" parameter:
//     - enable_thinking=true:  outputs <think> to start reasoning
//     - enable_thinking=false: outputs </think> to skip reasoning
//
// OLLAMA DEFAULTS:
//   - Thinking is ENABLED by default (thinkValue=nil or true outputs <think>)
//   - Thinking is PRESERVED by default (reasoning content from previous turns is always
//     included in <think>...</think> blocks, equivalent to clear_thinking=false)
//   - Users can disable thinking per-turn via thinkValue=false
type GLM47Renderer struct{}

func (r *GLM47Renderer) LeadingBOS() string {
	return ""
}

func (r *GLM47Renderer) Render(messages []api.Message, tools []api.Tool, thinkValue *api.ThinkValue) (string, error) {
	var sb strings.Builder

	sb.WriteString("[gMASK]<sop>")

	if len(tools) > 0 {
		if err := renderGLM4ToolList(&sb, tools); err != nil {
			return "", err
		}
		sb.WriteString(glmToolFooter)
	}

	think := true
	if thinkValue != nil && !thinkValue.Bool() {
		think = false
	}

	for i, message := range messages {
		switch message.Role {
		case "user":
			sb.WriteString("<|user|>")
			sb.WriteString(message.Content)
		case "assistant":
			thinking, content := glm4AssistantText(message)
			sb.WriteString("<|assistant|>")
			if thinking != "" {
				sb.WriteString("<think>" + glmStrip(thinking) + "</think>")
			} else {
				sb.WriteString("</think>")
			}
			sb.WriteString(content)
			for _, call := range message.ToolCalls {
				if err := renderGLMToolCall(&sb, call.Function, ""); err != nil {
					return "", err
				}
			}
		case "tool":
			if i == 0 || messages[i-1].Role != "tool" {
				sb.WriteString("<|observation|>")
			}
			sb.WriteString("<tool_response>")
			sb.WriteString(message.Content)
			sb.WriteString("</tool_response>")
		case "system":
			sb.WriteString("<|system|>")
			sb.WriteString(message.Content)
		}
	}

	sb.WriteString("<|assistant|>")
	if think {
		sb.WriteString("<think>")
	} else {
		sb.WriteString("</think>")
	}

	return sb.String(), nil
}

const glmToolHeader = "<|system|>\n# Tools\n\n" +
	"You may call one or more functions to assist with the user query.\n\n" +
	"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"

const glmToolInstructions = "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"

const glmToolFooter = glmToolInstructions +
	"<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>"

func renderGLM4ToolList(out *strings.Builder, tools []api.Tool) error {
	out.WriteString(glmToolHeader)
	for _, tool := range tools {
		text, err := PythonJSON(tool, 0)
		if err != nil {
			return fmt.Errorf("render GLM tool %q: %w", tool.Function.Name, err)
		}
		out.WriteString(text)
		out.WriteByte('\n')
	}
	return nil
}

func glm4AssistantText(message api.Message) (thinking, content string) {
	thinking, content = message.Thinking, message.Content
	if before, _, ok := strings.Cut(content, "</think>"); thinking == "" && ok {
		thinking = strings.TrimRight(before, "\n")
		if start := strings.LastIndex(thinking, "<think>"); start >= 0 {
			thinking = thinking[start+len("<think>"):]
		}
		thinking = strings.TrimLeft(thinking, "\n")
		content = content[strings.LastIndex(content, "</think>")+len("</think>"):]
	}
	return thinking, glmStrip(content)
}

func formatGLM47ToolJSON(raw []byte) string {
	var sb strings.Builder
	sb.Grow(len(raw) + len(raw)/10)

	inString := false
	escaped := false
	for i := range raw {
		ch := raw[i]
		sb.WriteByte(ch)

		if inString {
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == '"' {
				inString = false
			}
			continue
		}

		if ch == '"' {
			inString = true
			continue
		}

		if ch == ':' || ch == ',' {
			sb.WriteByte(' ')
		}
	}

	return sb.String()
}

func (r *GLM47Renderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{false, true}, Default: true}
}
