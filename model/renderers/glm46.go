package renderers

import (
	"strings"

	"github.com/ollama/ollama/api"
)

type GLM46Renderer struct{}

func (r *GLM46Renderer) LeadingBOS() string {
	return ""
}

func (r *GLM46Renderer) Render(messages []api.Message, tools []api.Tool, thinkValue *api.ThinkValue) (string, error) {
	var sb strings.Builder

	sb.WriteString("[gMASK]<sop>")

	lastUserIndex := -1
	for i, message := range messages {
		if message.Role == "user" {
			lastUserIndex = i
		}
	}

	if len(tools) > 0 {
		if err := renderGLM4ToolList(&sb, tools); err != nil {
			return "", err
		}
		sb.WriteString(glmToolInstructions)
		sb.WriteString("<tool_call>{function-name}\n")
		sb.WriteString("<arg_key>{arg-key-1}</arg_key>\n")
		sb.WriteString("<arg_value>{arg-value-1}</arg_value>\n")
		sb.WriteString("<arg_key>{arg-key-2}</arg_key>\n")
		sb.WriteString("<arg_value>{arg-value-2}</arg_value>\n")
		sb.WriteString("...\n")
		sb.WriteString("</tool_call>")
	}

	for i, message := range messages {
		switch message.Role {
		case "user":
			sb.WriteString("<|user|>\n")
			sb.WriteString(message.Content)
			if thinkValue != nil && !thinkValue.Bool() && !strings.HasSuffix(message.Content, "/nothink") {
				sb.WriteString("/nothink")
			}
		case "assistant":
			thinking, content := glm4AssistantText(message)
			sb.WriteString("<|assistant|>\n<think>")
			if i > lastUserIndex {
				sb.WriteString(glmStrip(thinking))
			}
			sb.WriteString("</think>")
			if content != "" {
				sb.WriteString("\n" + content)
			}
			for _, call := range message.ToolCalls {
				if err := renderGLMToolCall(&sb, call.Function, "\n"); err != nil {
					return "", err
				}
			}
		case "tool":
			if i == 0 || messages[i-1].Role != "tool" {
				sb.WriteString("<|observation|>")
			}
			sb.WriteString("\n<tool_response>\n")
			sb.WriteString(message.Content)
			sb.WriteString("\n</tool_response>")
		case "system":
			sb.WriteString("<|system|>\n")
			sb.WriteString(message.Content)
		}
	}

	// Add generation prompt
	sb.WriteString("<|assistant|>")
	if thinkValue != nil && !thinkValue.Bool() {
		sb.WriteString("\n<think></think>")
	}

	return sb.String(), nil
}
