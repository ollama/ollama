package renderers

import (
	"fmt"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
)

func (r *GlimmerRenderer) formatToolName(name *string) error {
	if r.PreserveToolNames {
		switch *name {
		case "self", "user", "commentary":
			return fmt.Errorf("Tool name '%s' is a reserved Muse recipient", *name)
		}
	} else if *name != "" && !strings.Contains(*name, ".") {
		*name += "." + *name
	}
	return nil
}

// Only the prompt uses wire names. Neither the parser's schema table nor the
// original transcript should see the namespace added by the template adapter.
func (r *GlimmerRenderer) promptTools(tools []api.Tool) ([]api.Tool, error) {
	tools = slices.Clone(tools)
	seen := make(map[string]bool, len(tools))
	for i := range tools {
		if err := r.formatToolName(&tools[i].Function.Name); err != nil {
			return nil, err
		}
		name := tools[i].Function.Name
		if seen[name] {
			return nil, fmt.Errorf("Ambiguous tool names after formatting")
		}
		seen[name] = true
	}
	return tools, nil
}

// Keep the original attachment index when results move within a tool run.
type glimmerHistoryMessage struct {
	api.Message
	firstImage int
}

func (r *GlimmerRenderer) history(source []api.Message) ([]glimmerHistoryMessage, error) {
	messages := make([]glimmerHistoryMessage, len(source))
	names := make(map[string]string)
	image := 0
	for i, src := range source {
		messages[i] = glimmerHistoryMessage{Message: src, firstImage: image}
		image += len(src.Images)
		m := &messages[i]
		m.ToolCalls = slices.Clone(m.ToolCalls)
		for j := range m.ToolCalls {
			call := &m.ToolCalls[j]
			if err := r.formatToolName(&call.Function.Name); err != nil {
				return nil, err
			}
			if call.ID != "" {
				names[call.ID] = call.Function.Name
			}
		}
		if m.Role == "tool" {
			if m.ToolName != "" {
				if err := r.formatToolName(&m.ToolName); err != nil {
					return nil, err
				}
			} else {
				m.ToolName = names[m.ToolCallID]
			}
		}
	}
	for i := 0; i < len(messages); {
		if messages[i].Role != "tool" {
			i++
			continue
		}
		start, end := i, i+1
		for start > 0 && messages[start-1].Role == "assistant" {
			start--
		}
		for end < len(messages) && messages[end].Role == "tool" {
			end++
		}
		if start < i && end > i+1 {
			glimmerOrderResults(messages[start:i], messages[i:end])
		}
		i = end
	}
	// The service resolves against preceding calls first. The template then
	// searches the entire history only for names that are still missing, and
	// falls back to the literal ID (not a formatted function name).
	for i := range messages {
		m := &messages[i]
		if m.Role == "tool" && m.ToolName == "" {
			m.ToolName = names[m.ToolCallID]
			if m.ToolName == "" {
				m.ToolName = m.ToolCallID
			}
		}
	}
	return messages, nil
}

// Only results with a unique ID on both sides and matching rendered names
// participate. Queue them in call order, then fill just those positions.
func glimmerOrderResults(assistants, results []glimmerHistoryMessage) {
	positions := make(map[string]int, len(results))
	for i, m := range results {
		if _, dup := positions[m.ToolCallID]; dup {
			positions[m.ToolCallID] = -1
		} else {
			positions[m.ToolCallID] = i
		}
	}
	counts := make(map[string]int)
	for _, m := range assistants {
		for _, call := range m.ToolCalls {
			counts[call.ID]++
		}
	}
	queues := make(map[string][]glimmerHistoryMessage)
	matched := make([]bool, len(results))
	for _, m := range assistants {
		for _, call := range m.ToolCalls {
			i, ok := positions[call.ID]
			name := call.Function.Name
			if !ok || i < 0 || counts[call.ID] != 1 || name == "" || name != results[i].ToolName {
				continue
			}
			queues[name] = append(queues[name], results[i])
			matched[i] = true
		}
	}
	for i, m := range results {
		if matched[i] {
			queue := queues[m.ToolName]
			results[i] = queue[0]
			queues[m.ToolName] = queue[1:]
		}
	}
}
