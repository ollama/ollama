// Package toolsearch decodes the flat function definitions carried by client
// tool search results. Ordinary tool output is opaque, even when it is JSON.
package toolsearch

import (
	"encoding/json"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
)

// Split separates any accompanying text from a complete set of definitions.
// Keep the original content intact if an entry cannot be rendered.
func Split(m api.Message) (string, []api.Tool) {
	text, tools, complete := decode(m)
	if !complete || len(tools) == 0 {
		return m.Content, nil
	}
	for i := range tools {
		// A parameterless function still needs a valid object schema.
		params := &tools[i].Function.Parameters
		if params.Type == "object" && params.Properties == nil {
			params.Properties = api.NewToolPropertiesMap()
		}
	}
	return text, tools
}

func decode(m api.Message) (string, []api.Tool, bool) {
	if m.Role != "tool" || m.ToolName != "tool_search" {
		return "", nil, false
	}
	var text string
	var entries []json.RawMessage
	if err := json.Unmarshal([]byte(m.Content), &entries); err != nil {
		// Messages appends compact tool_reference definitions after the result text.
		i := strings.LastIndex(m.Content, "\n\n[")
		if i < 0 || json.Unmarshal([]byte(m.Content[i+2:]), &entries) != nil {
			return "", nil, false
		}
		text = m.Content[:i]
	}
	tools := make([]api.Tool, 0, len(entries))
	for _, raw := range entries {
		var def struct {
			Type string `json:"type"`
			api.ToolFunction
		}
		if err := json.Unmarshal(raw, &def); err != nil || def.Type != "function" || def.Name == "" {
			continue
		}
		if def.Parameters.Type == "" {
			def.Parameters.Type = "object"
		}
		tools = append(tools, api.Tool{Type: "function", Function: def.ToolFunction})
	}
	return text, tools, len(tools) == len(entries)
}

// ParserTools keeps eager declarations authoritative. For each other name,
// use its latest usable schema, even when a sibling entry was unrecognized.
func ParserTools(initial []api.Tool, messages []api.Message) []api.Tool {
	tools := slices.Clip(initial)
	var seen map[string]int
	for _, message := range slices.Backward(messages) {
		_, found, _ := decode(message)
		if len(found) > 0 && seen == nil {
			seen = make(map[string]int, len(initial))
			for i, t := range initial {
				seen[t.Function.Name] = i
			}
		}
		for _, tool := range found {
			i, known := seen[tool.Function.Name]
			if !known {
				// A parameterless tool still needs to be found by name.
				seen[tool.Function.Name] = len(tools)
				tools = append(tools, tool)
			} else if i >= len(initial) && tools[i].Function.Parameters.Properties == nil && tool.Function.Parameters.Properties != nil {
				// Prefer an earlier usable schema to a later name alone.
				tools[i] = tool
			}
		}
	}
	return tools
}

// InitParser keeps the renderer's prefix independent of discoveries in history.
// Parsers with a history hook can decide which schemas their dialect accepts.
func InitParser(p interface {
	Init([]api.Tool, *api.Message, *api.ThinkValue) []api.Tool
}, initial []api.Tool, messages []api.Message, think *api.ThinkValue,
) []api.Tool {
	var last *api.Message
	if len(messages) > 0 {
		last = &messages[len(messages)-1]
	}
	if h, ok := p.(interface{ InitMessages([]api.Message) }); ok {
		tools := p.Init(initial, last, think)
		h.InitMessages(messages)
		return tools
	}

	// Init may rename tools (e.g. Harmony), preserving their order. Only the
	// initial declarations belong to the renderer, even when the parser needs
	// the entire tool list for name lookup or argument types.
	tools := ParserTools(initial, messages)
	prepared := p.Init(tools, last, think)
	if len(tools) > len(initial) && len(prepared) > len(initial) {
		return prepared[:len(initial):len(initial)]
	}
	return prepared
}
