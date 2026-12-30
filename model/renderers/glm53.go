package renderers

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolargs"
	"github.com/ollama/ollama/internal/toolsearch"
	"github.com/ollama/ollama/types/model"
)

type glm53Renderer struct {
	vision, imageTags bool
}

func (*glm53Renderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{"low", "high", "max"}, Default: "max"}
}

func (*glm53Renderer) LeadingBOS() string { return "" }

func (r *glm53Renderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	var out strings.Builder
	effort := "Max"
	switch {
	case think.IsBool() && !think.Bool(), think.String() == "low":
		effort = "Low"
	case think.String() == "high":
		effort = "High"
	}
	out.WriteString("[gMASK]<sop><|system|>Reasoning Effort: " + effort)
	if len(tools) > 0 {
		out.WriteString(glmToolHeader)
		if err := writeGLM53Definitions(&out, tools); err != nil {
			return "", err
		}
		out.WriteString(glmToolFooter)
	}
	imageOffset := 0
	var previous api.Message
	for i := 0; i < len(messages); {
		if messages[i].Role == "tool" {
			var results []glm53ToolResult
			for i < len(messages) && messages[i].Role == "tool" {
				msg := messages[i]
				content, definitions := toolsearch.Split(msg)
				msg.Content = content
				results = append(results, glm53ToolResult{
					id:      msg.ToolCallID,
					content: r.content(msg, imageOffset),
					tools:   definitions,
				})
				imageOffset += len(msg.Images)
				i++
			}
			// Media IDs follow request order even when results are displayed
			// in assistant call order.
			if previous.Role == "assistant" {
				orderGLMToolResults(results, previous.ToolCalls)
			}
			out.WriteString("<|observation|>")
			for _, result := range results {
				out.WriteString("<tool_response>")
				out.WriteString(result.content)
				if len(result.tools) > 0 {
					if result.content != "" {
						out.WriteString("</tool_response><tool_response>")
					}
					out.WriteString("<tools>\n")
					if err := writeGLM53Definitions(&out, result.tools); err != nil {
						return "", err
					}
					out.WriteString("</tools>")
				}
				out.WriteString("</tool_response>")
			}
			continue
		}
		msg := messages[i]
		content := r.content(msg, imageOffset)
		imageOffset += len(msg.Images)
		switch msg.Role {
		case "user":
			out.WriteString("<|user|>" + content)
		case "system", "developer":
			out.WriteString("<|system|>" + content)
		case "assistant":
			thinking := msg.Thinking
			if close := strings.Index(content, "</think>"); thinking == "" && close >= 0 {
				start := 0
				if open := strings.LastIndex(content[:close], "<think>"); open >= 0 {
					start = open + len("<think>")
				}
				thinking = content[start:close]
				content = content[strings.LastIndex(content, "</think>")+len("</think>"):]
			}
			out.WriteString("<|assistant|><think>" + thinking + "</think>" + glmStrip(content))
			for _, call := range msg.ToolCalls {
				if err := renderGLMToolCall(&out, call.Function, ""); err != nil {
					return "", err
				}
			}
		}
		previous = msg
		i++
	}
	out.WriteString("<|assistant|><think>")
	return out.String(), nil
}

func glmStrip(s string) string {
	// Python str.strip also removes the four ASCII information separators.
	return strings.TrimFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || r >= '\x1c' && r <= '\x1f'
	})
}

func renderGLMToolCall(out *strings.Builder, function api.ToolCallFunction, newline string) error {
	arguments, err := toolargs.RenderOrderedValues(&function.Arguments)
	if err != nil {
		return fmt.Errorf("render GLM tool call %q: %w", function.Name, err)
	}
	out.WriteString(newline + "<tool_call>" + function.Name + newline)
	for name, value := range arguments.All() {
		var text string
		if value[0] == '"' {
			err = json.Unmarshal(value, &text)
		} else {
			text, err = PythonJSON(value, 0)
		}
		if err != nil {
			return fmt.Errorf("render GLM tool call %q argument %q: %w", function.Name, name, err)
		}
		out.WriteString("<arg_key>" + name + "</arg_key>" + newline + "<arg_value>" + text + "</arg_value>" + newline)
	}
	out.WriteString("</tool_call>")
	return nil
}

func (r *glm53Renderer) content(msg api.Message, offset int) string {
	if !r.vision || len(msg.Images) == 0 {
		return msg.Content
	}
	var prefix strings.Builder
	content := msg.Content
	for i := range msg.Images {
		tag := fmt.Sprintf("[img-%d]", offset+i)
		if strings.Contains(content, tag) {
			if !r.imageTags {
				content = strings.ReplaceAll(content, tag, r.imageTag(offset+i))
			}
			continue
		}
		if !r.imageTags {
			tag = r.imageTag(offset + i)
		}
		if before, after, ok := strings.Cut(content, "[img]"); ok {
			content = before + tag + after
		} else {
			prefix.WriteString(tag)
		}
	}
	return prefix.String() + content
}

func (r *glm53Renderer) imageTag(index int) string {
	if r.imageTags {
		return fmt.Sprintf("[img-%d]", index)
	}
	return "<|begin_of_image|><|image|><|end_of_image|>"
}

func writeGLM53Definitions(out *strings.Builder, tools []api.Tool) error {
	for _, tool := range tools {
		text, err := PythonJSON(tool.Function, 0)
		if err != nil {
			return fmt.Errorf("render GLM tool %q: %w", tool.Function.Name, err)
		}
		out.WriteString(text)
		out.WriteByte('\n')
	}
	return nil
}

type glm53ToolResult struct {
	tools   []api.Tool
	id      string
	content string
}

func orderGLMToolResults(results []glm53ToolResult, calls []api.ToolCall) {
	if len(results) < 2 || len(calls) == 0 {
		return
	}
	positions := make(map[string]int, len(calls))
	for i, call := range calls {
		if _, exists := positions[call.ID]; call.ID == "" || exists {
			return
		}
		positions[call.ID] = i
	}
	seen := make(map[string]bool, len(results))
	for _, result := range results {
		if _, known := positions[result.id]; !known || seen[result.id] {
			return
		}
		seen[result.id] = true
	}
	slices.SortFunc(results, func(a, b glm53ToolResult) int { return positions[a.id] - positions[b.id] })
}
