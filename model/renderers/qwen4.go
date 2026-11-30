package renderers

import (
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

const (
	qwen4DefaultEffort = "high"

	qwen4ToolPreamble = "# Tools\n\n" +
		"You may call one or more functions to assist with the user query.\n\n" +
		"You are provided with function signatures within <tools></tools> XML tags:\n" +
		"<tools>\n"
	qwen4ToolPostamble = "</tools>\n\nIf you choose to call a function, use exactly this format:\n" +
		"<tool_call>\n" +
		"<function={function-name}>\n" +
		"<parameter={parameter-name}>\n" +
		"{parameter-value}\n" +
		"</parameter>\n" +
		"</function>\n" +
		"</tool_call>"
)

// qwen4Renderer renders the Qwen4 chat encoding: a leading system turn that
// always carries the reasoning-effort instruction and the tool registry, one
// plain turn per message, tight assistant think blocks, bare tool turns, and a
// generation prompt that opens thinking unless the effort is off.
type qwen4Renderer struct {
	useImgTags bool
}

func (r *qwen4Renderer) LeadingBOS() string {
	return ""
}

func (r *qwen4Renderer) Thinking() *model.Thinking {
	return &model.Thinking{
		Values:  []any{false, "low", "medium", "high", "xhigh", "max"},
		Default: qwen4DefaultEffort,
	}
}

// qwen4ReasoningEffort resolves an Ollama thinking control to one of the effort
// names the Qwen4 encoder accepts. Qwen4 has no "medium" level, so it and the
// boolean default resolve to the encoder default; "max" is Ollama's top tier.
func qwen4ReasoningEffort(think *api.ThinkValue) (string, error) {
	if think == nil || think.Value == nil {
		return qwen4DefaultEffort, nil
	}
	if !think.IsValid() {
		return "", fmt.Errorf("invalid thinking value %v", think.Value)
	}
	switch value := think.Value.(type) {
	case bool:
		if value {
			return "high", nil
		}
		return "off", nil
	case string:
		switch value {
		case "off", "low", "high", "xhigh":
			return value, nil
		case "medium":
			return "high", nil
		case "max":
			return "xhigh", nil
		}
	}
	return qwen4DefaultEffort, nil
}

func qwen4Content(message api.Message, useImgTags bool, imageOffset int) (string, int) {
	if useImgTags {
		return renderContentWithImageTags(message.Content, len(message.Images), imageOffset)
	}

	var sb strings.Builder
	for range message.Images {
		sb.WriteString("<|vision_start|><|image_pad|><|vision_end|>")
	}
	sb.WriteString(message.Content)
	return sb.String(), imageOffset + len(message.Images)
}

// qwen4ArgumentText renders a tool-call argument value the way the encoder's
// data segments do: strings verbatim, everything else Python-style JSON.
func qwen4ArgumentText(value any) (string, error) {
	if text, ok := value.(string); ok {
		return text, nil
	}
	return PythonJSON(value, 0)
}

func writeQwen4Tools(sb *strings.Builder, tools []api.Tool) error {
	sb.WriteString(qwen4ToolPreamble)
	for _, tool := range tools {
		definition, err := PythonJSON(tool, 0)
		if err != nil {
			return fmt.Errorf("render Qwen4 tool %q: %w", tool.Function.Name, err)
		}
		sb.WriteString(definition)
		sb.WriteString("\n")
	}
	sb.WriteString(qwen4ToolPostamble)
	return nil
}

// qwen4Strip is Python's str.strip(), which the template's trim filter uses;
// unlike strings.TrimSpace it also strips U+001C through U+001F.
func qwen4Strip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || r >= 0x1c && r <= 0x1f
	})
}

func writeQwen4AssistantBody(sb *strings.Builder, message api.Message, content string) error {
	sb.WriteString(qwen35ThinkOpenTag + qwen4Strip(message.Thinking) + qwen35ThinkCloseTag)
	sb.WriteString(qwen4Strip(content))
	for _, call := range message.ToolCalls {
		sb.WriteString("<tool_call>\n<function=" + call.Function.Name + ">\n")
		for name, value := range call.Function.Arguments.All() {
			text, err := qwen4ArgumentText(value)
			if err != nil {
				return fmt.Errorf("render Qwen4 tool call %q argument %q: %w", call.Function.Name, name, err)
			}
			sb.WriteString("<parameter=" + name + ">\n" + text + "\n</parameter>\n")
		}
		sb.WriteString("</function>\n</tool_call>")
	}
	return nil
}

// qwen4ReorderToolResults sorts each run of consecutive tool results into the
// order the preceding assistant called them, matching tool_call_id. A run with
// any missing or unknown id keeps its input order, and call ids reset at every
// assistant turn.
func qwen4ReorderToolResults(messages []api.Message) []api.Message {
	out := make([]api.Message, 0, len(messages))
	var byID map[string]int
	for i := 0; i < len(messages); {
		message := messages[i]
		switch message.Role {
		case "assistant":
			byID = make(map[string]int, len(message.ToolCalls))
			for position, call := range message.ToolCalls {
				if call.ID == "" {
					continue
				}
				if _, ok := byID[call.ID]; !ok {
					byID[call.ID] = position
				}
			}
			out = append(out, message)
			i++
		case "tool":
			start := i
			for i < len(messages) && messages[i].Role == "tool" {
				i++
			}
			out = append(out, qwen4SortToolRun(messages[start:i], byID)...)
		default:
			out = append(out, message)
			i++
		}
	}
	return out
}

func qwen4SortToolRun(run []api.Message, byID map[string]int) []api.Message {
	type entry struct {
		position int
		message  api.Message
	}
	entries := make([]entry, len(run))
	for i, message := range run {
		// Media placeholders are numbered in render order while the runner's
		// media list follows input order, so a media run must not move.
		if len(message.Images) > 0 {
			return run
		}
		position, ok := byID[message.ToolCallID]
		if !ok {
			return run
		}
		entries[i] = entry{position: position, message: message}
	}
	sort.SliceStable(entries, func(a, b int) bool {
		return entries[a].position < entries[b].position
	})
	sorted := make([]api.Message, len(entries))
	for i, e := range entries {
		sorted[i] = e.message
	}
	return sorted
}

func (r *qwen4Renderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	effort, err := qwen4ReasoningEffort(think)
	if err != nil {
		return "", err
	}

	var sb strings.Builder
	// The encoder always opens with this turn, ahead of any caller instructions.
	sb.WriteString(imStartTag + "system\nReasoning effort is set to " + effort + ".")
	if len(tools) > 0 {
		sb.WriteString("\n\n")
		if err := writeQwen4Tools(&sb, tools); err != nil {
			return "", err
		}
	}
	sb.WriteString(imEndTag + "\n")

	messages = qwen4ReorderToolResults(messages)

	// The encoder renders a conversation that ends in an assistant turn as a
	// complete turn plus a fresh generation prompt. Ollama prefill instead leaves
	// that turn open; see TestQwen4RendererAssistantPrefillKnownDifference.
	openTurn := len(messages) > 0 && qwen4Role(messages[len(messages)-1].Role) == "assistant"

	imageOffset := 0
	for i, message := range messages {
		content, nextOffset := qwen4Content(message, r.useImgTags, imageOffset)
		imageOffset = nextOffset

		role := qwen4Role(message.Role)
		switch role {
		case "system", "user":
			sb.WriteString(imStartTag + role + "\n" + content + imEndTag + "\n")
		case "assistant":
			sb.WriteString(imStartTag + "assistant\n")
			if err := writeQwen4AssistantBody(&sb, message, content); err != nil {
				return "", err
			}
			if i < len(messages)-1 {
				sb.WriteString(imEndTag + "\n")
			}
		case "tool":
			sb.WriteString(imStartTag + "tool\n" + content + "\n" + imEndTag + "\n")
		default:
			slog.Warn("unexpected message role", "renderer", "qwen4", "role", message.Role)
			sb.WriteString(imStartTag + role + "\n" + content + imEndTag + "\n")
		}
	}

	if !openTurn {
		sb.WriteString(imStartTag + "assistant\n" + qwen35ThinkOpenTag)
		if effort == "off" {
			sb.WriteString(qwen35ThinkCloseTag)
		}
	}

	return sb.String(), nil
}

// qwen4Role maps the developer role onto the system turn the encoder uses.
func qwen4Role(role string) string {
	if role == "developer" {
		return "system"
	}
	return role
}
