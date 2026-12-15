package server

import (
	"log/slog"
	"strings"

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
	thinking, ok := parser.(interface{ ToolCallThinking() bool })
	startsInThought := ok && thinking.ToolCallThinking()
	if frames.ThinkingOpen != "" && startsInThought != strings.HasSuffix(prompt, frames.ThinkingOpen+"thought\n") {
		// Truncation can leave a tool result without its opening assistant turn.
		return ""
	}
	grammar, err := gbnf.ToolCallFormatGBNF(frames, startsInThought)
	if err != nil {
		slog.Debug("tool call format unavailable", "layout", layout, "error", err)
		return ""
	}
	return grammar
}
