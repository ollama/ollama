package server

import (
	"context"
	"net/http"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
)

// The standard Add tuple cannot express content -> reasoning -> content in
// one callback. Use the ordered path for both chat and non-raw generation.
type glimmerTurn struct {
	parser   *parsers.GlimmerParser
	stream   bool
	finished bool
	cut      bool
}

func writeGlimmerFailure(w *middleware.ChatWriter, failure gin.H) {
	status, _ := failure["status"].(int)
	if status == 0 {
		status = http.StatusInternalServerError
	}
	code, _ := failure["code"].(string)
	if code == "" {
		code = "server_error"
	}
	msg, _ := failure["error"].(string)
	_ = w.GlimmerFailure(status, code, msg)
}

func glimmerAdmissionError(c *gin.Context, status int, code, message string) {
	if w, ok := c.Writer.(*middleware.ChatWriter); ok {
		w.GlimmerError(status, code, message)
	} else {
		c.JSON(status, gin.H{"error": message})
	}
}

type glimmerRequest struct {
	*parsers.GlimmerParser
	renderer *renderers.GlimmerRenderer
}

func prepareGlimmerChat(c *gin.Context, m *Model, req *api.ChatRequest) (*glimmerRequest, bool) {
	if parserNameForModel(m) != "glimmer" || len(req.Messages) == 0 {
		return nil, true
	}
	parser := parsers.ParserForRenderer("glimmer", m.Config.Renderer).(*parsers.GlimmerParser)
	p := &glimmerRequest{GlimmerParser: parser}
	if name := resolveRendererName(m); name == "glimmer" || name == "glimmer-1.5" {
		renderer, err := renderers.NewGlimmerRenderer(name)
		if err != nil {
			glimmerAdmissionError(c, 400, "invalid_value", err.Error())
			return nil, false
		}
		p.renderer = renderer
	}
	// Resolve visibility without rewriting the generation effort. Only 1.0
	// declares "none" as disabled; 1.5 falls back to its default effort.
	visibility := req.Think
	if w, isChat := c.Writer.(*middleware.ChatWriter); isChat {
		visibility = &api.ThinkValue{Value: w.PrepareGlimmer(req, p.renderer)}
	} else if p.renderer != nil && req.Think.IsString() {
		visibility = renderers.ResolveThinking(req.Think, p.renderer.Thinking())
	}
	p.Init(req.Tools, &req.Messages[len(req.Messages)-1], visibility)
	if err := p.PrepareTools(); err != nil {
		glimmerAdmissionError(c, http.StatusBadRequest, "invalid_tool_schema", err.Error())
		return nil, false
	}
	if w, ok := c.Writer.(*middleware.ChatWriter); ok && !w.PrepareGlimmerContent(req, p.renderer) {
		return nil, false
	}
	if p.renderer != nil {
		if err := p.renderer.ValidateToolNames(req.Tools); err != nil {
			glimmerAdmissionError(c, http.StatusBadRequest, "invalid_value", err.Error())
			return nil, false
		}
	}
	return p, true
}

func beginGlimmer(p parsers.Parser, stream *bool, options map[string]any, opts *api.Options) *glimmerTurn {
	gp, ok := p.(*parsers.GlimmerParser)
	if !ok {
		return nil
	}
	if hasOption(options, "stop") {
		// These stops apply to visible content. A raw runner cannot distinguish
		// them from identical substrings in hidden reasoning.
		gp.SetStops(opts.Stop)
		opts.Stop = nil
	}
	return &glimmerTurn{parser: gp, stream: stream == nil || *stream}
}

func (t *glimmerTurn) feed(r *llm.CompletionResponse, cancel context.CancelFunc) ([]api.Message, error) {
	if t.finished {
		return nil, nil
	}
	reason := ""
	if r.Done {
		reason = r.DoneReason.String()
		t.parser.SetMatchedStop(r.MatchedStop)
	}
	t.parser.SetResponseMode(t.stream, reason)
	events, err := t.parser.AddEvents(r.Content, r.Done)
	if err == nil && t.parser.Stopped() {
		t.cut = true
		r.DoneReason = llm.DoneReasonStop
		if !r.Done {
			// The stop can occur in a callback that carries no worker stats.
			// Finalize the logical stream exactly once and ignore queued bytes.
			t.parser.SetResponseMode(t.stream, "stop")
			var tail []api.Message
			tail, err = t.parser.AddEvents("", true)
			events = append(events, tail...)
			r.Done = true
			cancel()
		}
	}
	t.finished = r.Done || err != nil
	if err != nil {
		cancel()
		if !t.stream {
			return nil, err
		}
	}
	return events, err
}

func (t *glimmerTurn) chat(r llm.CompletionResponse, res api.ChatResponse, cancel context.CancelFunc, send func(api.ChatResponse)) error {
	if t.finished {
		return nil
	}
	events, err := t.feed(&r, cancel)
	for _, msg := range events {
		msg.Role = "assistant"
		for i := range msg.ToolCalls {
			msg.ToolCalls[i].ID = toolCallId()
		}
		send(api.ChatResponse{Model: res.Model, CreatedAt: res.CreatedAt, Message: msg, Logprobs: res.Logprobs})
		res.Logprobs = nil
	}
	if err != nil {
		return err
	}
	if r.Done || len(res.Logprobs) > 0 {
		res.Message = api.Message{Role: "assistant"}
		res.Done = r.Done
		if r.Done {
			res.DoneReason = r.DoneReason.String()
		}
		send(res)
	}
	return nil
}
