package renderers

import (
	"slices"

	"github.com/ollama/ollama/internal/gbnf"
)

const (
	xmlToolCallTrigger = "<tool_call>"
	xmlToolCallBegin   = xmlToolCallTrigger + "\n<function="
	xmlToolCallArgs    = ">\n"
	xmlToolCallEnd     = "</function>\n</tool_call>"
)

func registerToolCallRenderer(name string, constructor RendererConstructor, frames gbnf.ToolCallFrames, parsers ...string) {
	registry.renderers[name] = rendererRegistration{
		constructor: constructor,
		toolFrames:  frames,
		toolParsers: parsers,
	}
}

// ToolCallFramesForRenderer returns the registered syntax for a compatible parser.
func ToolCallFramesForRenderer(renderer, parser string) *gbnf.ToolCallFrames {
	registered := registry.renderers[renderer]
	if !slices.Contains(registered.toolParsers, parser) {
		return nil
	}
	return &registered.toolFrames
}

func xmlToolCallFrames(open, arguments, close string) gbnf.ToolCallFrames {
	return gbnf.ToolCallFrames{
		Trigger: xmlToolCallTrigger, Open: open, Arguments: arguments, Close: close, Style: "qwen_xml",
	}
}
