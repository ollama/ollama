package server

import (
	"log/slog"
	"net/http"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
)

func prepareChatToolGrammar(m *Model, parser parsers.Parser, tools api.Tools, req api.ChatRequest) (*llm.ToolCallGrammar, *api.StatusError) {
	if !m.IsMLX() || len(tools) == 0 {
		return nil, nil
	}

	layout := resolveRendererName(m)
	logOff := func(reason string) {
		slog.Info("tool call grammar", "model", req.Model, "layout", layout, "tool_level", "off", "tools", len(tools), "compile", 0, "reason", reason)
	}
	switch string(req.Format) {
	case "", "null", `""`:
	default:
		logOff("structured output takes precedence")
		return nil, nil
	}

	level := strings.ToLower(envconfig.ToolStrictLevel())
	switch level {
	case "off":
		logOff("operator level")
		return nil, nil
	case "", "function", "parameter":
	default:
		slog.Warn("invalid OLLAMA_TOOL_STRICT_LEVEL", "tool_level", level)
		logOff("invalid operator level")
		return nil, nil
	}

	frames := renderers.ToolCallFramesForRenderer(layout, tools)
	var reason string
	switch {
	case frames == nil || parser == nil || !parser.HasToolSupport() || !slices.Contains(frames.Parsers, parserNameForModel(m)):
		reason = "no compatible tool-call format"
	case frames.FunctionOnly && level != "function":
		reason = "the tool schema cannot be represented in the model's call format"
	default:
		return &llm.ToolCallGrammar{Frames: frames, Layout: layout, Level: level}, nil
	}
	if level == "parameter" {
		return nil, &api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "cannot constrain tool calls: " + reason}
	}
	slog.Warn("tool call grammar", "model", req.Model, "layout", layout, "tool_level", "off", "reason", reason)
	return nil, nil
}
