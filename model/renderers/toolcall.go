package renderers

import (
	"encoding/json"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

const (
	xmlToolCallTrigger = "<tool_call>"
	xmlToolCallBegin   = xmlToolCallTrigger + "\n<function="
	xmlToolCallArgs    = ">\n"
	xmlToolCallEnd     = "</function>\n</tool_call>"
)

type toolCallRenderer interface {
	Renderer
	toolCallFrames([]api.Tool) *model.ToolCallFrames
}

func registerToolCallRenderer(name string, constructor func() toolCallRenderer, parsers ...string) {
	registry.renderers[name] = rendererRegistration{
		constructor: func() Renderer { return constructor() },
		toolParsers: parsers,
	}
}

// ToolCallFramesForRenderer returns the wire layout of a supported renderer.
func ToolCallFramesForRenderer(name string, tools []api.Tool) *model.ToolCallFrames {
	registered := registry.renderers[name]
	if len(registered.toolParsers) == 0 || len(tools) == 0 {
		return nil
	}
	frames := registered.constructor().(toolCallRenderer).toolCallFrames(tools)
	if frames != nil {
		frames.Parsers = registered.toolParsers
	}
	return frames
}

func taggedToolCalls(tools []api.Tool, trigger, open, args, close, style string) *model.ToolCallFrames {
	frames := &model.ToolCallFrames{Triggers: []string{trigger}, Open: open, Arguments: args}
	names := make(map[string]bool, len(tools))
	for _, tool := range tools {
		name := tool.Function.Name
		if !toolNameFits(name, "\"><{}(),[]") || names[name] {
			return nil
		}
		names[name] = true
		schema, err := toolParametersJSON(tool.Function.Parameters)
		if err != nil {
			return nil
		}
		frames.Calls = append(frames.Calls, model.ToolCallFrame{
			Begin: open + name + args, End: close, Style: style, Schema: schema,
		})
	}
	return frames
}

func toolNameFits(name, delimiters string) bool {
	return name != "" && name == strings.TrimSpace(name) && !strings.ContainsAny(name, delimiters) && !strings.Contains(name, "<|") &&
		strings.IndexFunc(name, unicode.IsControl) < 0
}

func toolParametersJSON(params api.ToolFunctionParameters) (json.RawMessage, error) {
	if params.Type == "" && params.Properties == nil && len(params.Extra) == 0 && params.Defs == nil && params.Items == nil && len(params.Required) == 0 {
		return nil, nil
	}
	if params.Type == "" {
		params.Type = "object"
	}
	if params.Properties == nil {
		params.Properties = api.NewToolPropertiesMap()
	}
	return json.Marshal(params)
}

// excludeToolArgumentMarkers reserves control strings that a model's streaming
// parser interprets independently of the argument quoting.
func excludeToolArgumentMarkers(frames *model.ToolCallFrames, markers ...string) *model.ToolCallFrames {
	if frames != nil {
		for i := range frames.Calls {
			frames.Calls[i].Excludes = markers
		}
	}
	return frames
}
