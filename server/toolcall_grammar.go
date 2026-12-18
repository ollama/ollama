package server

import (
	"log/slog"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/gbnf"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
)

func prepareChatToolGrammar(m *Model, parser parsers.Parser, tools api.Tools, req api.ChatRequest, prompt string) string {
	if (!m.IsMLX() && (!m.isGGUF() || !usesOllamaRenderedChat(m))) ||
		len(tools) == 0 || parser == nil || !parser.HasToolSupport() {
		return ""
	}
	switch string(req.Format) {
	case "", "null", `""`:
	default:
		return ""
	}
	layout := resolveRendererName(m)
	frames := renderers.ToolCallFramesForRenderer(layout, parserNameForModel(m))
	if frames == nil {
		return ""
	}
	if frames.ThinkingOpen != "" {
		if p, ok := parser.(interface{ ToolCallGrammar(string) string }); ok {
			return p.ToolCallGrammar(prompt)
		}
		return ""
	}
	grammar, err := gbnf.ToolCallFormatGBNF(frames, false)
	if err != nil {
		slog.Debug("tool call format unavailable", "layout", layout, "error", err)
		return ""
	}
	return grammar
}
