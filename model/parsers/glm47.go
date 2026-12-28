package parsers

import (
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/toolsearch"
)

// GLM47Parser extends GLM46Parser with thinking-aware initialization.
// GLM-4.7's prompt ends with <think> when thinking is enabled, so the parser
// must start in CollectingThinking state (the model outputs thinking content directly).
type GLM47Parser struct {
	GLM46Parser
}

func (p *GLM47Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	tools = p.GLM46Parser.Init(tools, lastMessage, thinkValue)
	// When thinking is enabled (nil or true), the prompt ends with <think>,
	// so model output starts directly with thinking content (no opening tag).
	if p.thinkingEnabled {
		p.state = glm46ParserState_CollectingThinking
	}
	return tools
}

// GLM 5.3 uses the same XML calls and always opens a reasoning block,
// including when Ollama maps think=false to low effort.
type glm53Parser struct{ GLM47Parser }

func (p *glm53Parser) Init(tools []api.Tool, lastMessage *api.Message, _ *api.ThinkValue) []api.Tool {
	p.preserveHistory = true
	return p.GLM47Parser.Init(tools, lastMessage, nil)
}

// InitMessages leaves the declarations returned by Init unchanged for rendering.
func (p *glm53Parser) InitMessages(messages []api.Message) {
	p.tools = toolsearch.ParserTools(p.tools, messages)
}
