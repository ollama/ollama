package server

import (
	"slices"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
)

func prepareChatToolGrammar(m *Model, parser parsers.Parser, tools api.Tools, req api.ChatRequest) *llm.ToolCallGrammar {
	if !m.IsMLX() || len(tools) == 0 || parser == nil || !parser.HasToolSupport() {
		return nil
	}
	switch string(req.Format) {
	case "", "null", `""`:
	default:
		return nil
	}
	layout := resolveRendererName(m)
	frames := renderers.ToolCallFramesForRenderer(layout, tools)
	if frames == nil || !slices.Contains(frames.Parsers, parserNameForModel(m)) {
		return nil
	}
	return &llm.ToolCallGrammar{Frames: frames, Layout: layout}
}
