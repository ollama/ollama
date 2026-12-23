package middleware

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/openai"
)

// Visibility, model effort and the renderer defaults are independent.
type glimmerInput struct {
	messages []api.Message
	tools    []api.Tool
	visible  bool
	effort   *api.ThinkValue
	topK     *int
	template map[string]json.RawMessage
	parts    map[int][]any
}

// PrepareGlimmer restores inputs not represented by the generic API. It
// returns output visibility, which is independent of generation effort.
func (w *ChatWriter) PrepareGlimmer(req *api.ChatRequest, renderer *renderers.GlimmerRenderer) bool {
	if w.muse == nil {
		return req.Think == nil || req.Think.Bool()
	}
	g := w.muse
	if renderer != nil {
		renderer.TemplateKwargs = g.template
	}
	req.Tools, req.Messages, req.Think = g.tools, g.messages, g.effort
	if g.topK != nil {
		if req.Options == nil {
			req.Options = map[string]any{}
		}
		req.Options["top_k"] = int64(*g.topK)
	}
	return g.visible
}

func (w *ChatWriter) decodeGlimmer(raw json.RawMessage, req *openai.ChatCompletionRequest, renderer string) bool {
	var src struct {
		openai.ChatCompletionRequest
		Include      *bool          `json:"include_reasoning"`
		Kwargs       map[string]any `json:"chat_template_kwargs"`
		Controls     map[string]any `json:"reasoning"`
		ToolChoice   any            `json:"tool_choice"`
		Parallel     *bool          `json:"parallel_tool_calls"`
		IgnoreEOS    bool           `json:"ignore_eos"`
		N            *int           `json:"n"`
		TopK         *int           `json:"top_k"`
		TopLogprobs  *int           `json:"top_logprobs"`
		Bias         map[string]any `json:"logit_bias"`
		Declarations []struct {
			Type     string
			Function *struct {
				Name       any
				Parameters json.RawMessage
			}
		} `json:"tools"`
		History []struct {
			openai.Message
			Thought string `json:"reasoning_content"`
		} `json:"messages"`
	}
	fail := func(status int, code, detail string) bool { w.GlimmerError(status, code, detail); return false }
	invalid := func(msg string) bool { return fail(400, "invalid_value", msg) }
	shape := func(field, message string) bool {
		return fail(422, "invalid_value", "body."+field+": Value error, "+message)
	}
	if err := json.Unmarshal(raw, &src); err != nil {
		var e *json.UnmarshalTypeError
		if errors.As(err, &e) && e.Field == "include_reasoning" {
			return fail(422, "invalid_value", "body.include_reasoning: Input should be a valid boolean")
		}
		return fail(422, "invalid_value", err.Error())
	}
	if len(src.History) == 0 {
		return fail(422, "invalid_value", "body.messages: List should have at least 1 item after validation, not 0")
	}
	g := new(glimmerInput)
	*req = src.ChatCompletionRequest
	// Preserve the exact argument source used by the prompt formatter. Generic
	// conversion uses the SDK map; retaining this first conversion avoids a
	// second float64 round-trip when the intermediate request is encoded.
	for _, msg := range src.History {
		m := msg.Message
		m.Reasoning = msg.Thought
		switch value := m.Content.(type) {
		case nil:
			m.Content = ""
		case []any:
			// Keep each content list as one message. FromChatRequest normally
			// converts every image and text part into a separate turn.
			if g.parts == nil {
				g.parts = make(map[int][]any)
			}
			g.parts[len(req.Messages)] = value
			m.Content = ""
		}
		ids := map[string]bool{}
		for i := range m.ToolCalls {
			call := &m.ToolCalls[i]
			if m.Role != "assistant" || call.ID == "" || call.Function.Name == "" {
				return shape("messages", "historical tool calls require assistant role, id and name")
			}
			if ids[call.ID] {
				return shape("messages", "duplicate historical tool call id")
			}
			ids[call.ID] = true
			if call.Function.Arguments == "" {
				call.Function.Arguments = "{}"
			}
			if !json.Valid([]byte(call.Function.Arguments)) {
				return shape("messages", "historical tool arguments must be valid JSON")
			}
			if !strings.HasPrefix(strings.TrimSpace(call.Function.Arguments), "{") {
				return shape("messages", "historical tool arguments must be an object")
			}
		}
		if m.Role == "tool" && m.ToolCallID == "" {
			return shape("messages", "tool result requires a tool_call_id")
		}
		req.Messages = append(req.Messages, m)
	}
	names := map[string]bool{}
	for _, d := range src.Declarations {
		if d.Type != "function" || d.Function == nil {
			return shape("tools", "tools must contain function declarations")
		}
		name, _ := d.Function.Name.(string)
		if strings.TrimSpace(name) == "" || names[name] {
			return shape("tools", "tool names must be unique nonempty strings")
		}
		names[name] = true
		if b := d.Function.Parameters; len(b) > 0 && b[0] != '{' && string(b) != "null" {
			return shape("tools", "tool parameters must be a JSON schema object")
		}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return invalid(err.Error())
	}
	if raw := fields["chat_template_kwargs"]; len(raw) > 0 {
		if err := json.Unmarshal(raw, &g.template); err != nil {
			return invalid(err.Error())
		}
	}
	if v := fields["tools"]; len(v) > 0 && src.ToolChoice != "none" {
		if err := json.Unmarshal(v, &g.tools); err != nil {
			return fail(400, "invalid_tool_schema", "Invalid or unsupported tool schema: "+err.Error())
		}
	}
	// The generic effort conversion substitutes its own defaults and aliases.
	// Decode only the Muse controls below, independently of that conversion.
	req.ReasoningEffort = nil
	req.Reasoning = nil
	for _, key := range []string{"chat_template", "server_system_profile", "conversation", "tools", "add_generation_prompt", "tokenize"} {
		if _, found := src.Kwargs[key]; found {
			return invalid("chat_template_kwargs." + key + " is reserved for server configuration.")
		}
	}
	var visibility *bool
	if v, present := src.Kwargs["return_reasoning"]; present {
		b, isBool := v.(bool)
		if !isBool {
			return invalid("chat_template_kwargs.return_reasoning must be a boolean.")
		}
		visibility = &b
	}
	if src.Include != nil {
		if visibility != nil && *visibility != *src.Include {
			return invalid("Conflicting reasoning visibility controls")
		}
		visibility = src.Include
	}
	if v := src.Controls["exclude"]; v != nil {
		b, isBool := v.(bool)
		if !isBool {
			return invalid("reasoning.exclude must be a boolean")
		}
		if visibility != nil && *visibility == b {
			return invalid("Conflicting reasoning visibility controls")
		}
		visibility = new(!b)
	}
	var extra []string
	for k := range src.Controls {
		if k != "effort" && k != "enabled" && k != "exclude" {
			extra = append(extra, k)
		}
	}
	if len(extra) > 0 {
		slices.Sort(extra)
		return fail(400, "unsupported_parameter", "Unsupported reasoning keys: "+strings.Join(extra, ", "))
	}
	if e := src.Controls["enabled"]; e != nil {
		b, isBool := e.(bool)
		if !isBool {
			return invalid("reasoning.enabled must be a boolean")
		}
		if !b {
			return fail(400, "unsupported_parameter", "Muse does not support disabling reasoning generation")
		}
	}
	var effort any
	if src.ReasoningEffort != nil {
		effort = *src.ReasoningEffort
	}
	for _, v := range []any{src.Controls["effort"], src.Kwargs["reasoning_effort"], src.Kwargs["reasoning_strength"]} {
		if v == nil {
			continue
		}
		if _, isString := v.(string); !isString {
			return invalid("Invalid reasoning effort")
		}
		if effort != nil && v != effort {
			return invalid("Conflicting reasoning effort controls")
		}
		effort = v
	}
	if effort != nil {
		if effort != "low" && effort != "medium" && effort != "high" {
			if renderer != "glimmer-1.5" {
				return invalid("Muse reasoning effort must be one of low, medium, high")
			}
			if effort != "xhigh" {
				return invalid("Expected reasoning effort low, medium, high or xhigh")
			}
		}
		g.effort = &api.ThinkValue{Value: effort}
	}

	floatText := func(v float64) string {
		s := strconv.FormatFloat(v, 'g', -1, 64)
		if !strings.ContainsAny(s, ".e") {
			s += ".0"
		}
		return s
	}
	if x := src.Temperature; x != nil && (*x < 0 || *x > 2) {
		return invalid(fmt.Sprintf("temperature must be between 0 and 2 (got %s).", floatText(*x)))
	}
	if x := src.TopP; x != nil && (*x <= 0 || *x > 1) {
		return invalid(fmt.Sprintf("top_p must be between 0 (exclusive) and 1 (got %s).", floatText(*x)))
	}
	if x := src.TopK; x != nil && (*x < 0 || *x > 2147483647) {
		return invalid(fmt.Sprintf("top_k must be between 0 and 2147483647 (got %d).", *x))
	}
	if x := src.Seed; x != nil && *x <= 0 {
		return invalid(fmt.Sprintf("seed must be between 1 and 9223372036854775807 (got %d).", *x))
	}
	g.topK = src.TopK
	if src.MaxTokens != nil && *src.MaxTokens <= 0 {
		return invalid(fmt.Sprintf("max_tokens must be a positive integer (got %d).", *src.MaxTokens))
	}
	if src.MaxCompletionTokens != nil && *src.MaxCompletionTokens <= 0 {
		return invalid(fmt.Sprintf("max_completion_tokens must be a positive integer (got %d).", *src.MaxCompletionTokens))
	}

	var unsupported []string
	for _, name := range []string{"thinking_token_budget", "grammar", "guided_json", "guided_regex", "guided_choice", "guided_grammar", "structured_outputs", "regex", "ebnf", "stop_regex", "add_generation_prompt", "continue_final_message", "cache_salt"} {
		v := string(fields[name])
		if v == "" || v == "null" || name == "add_generation_prompt" && v == "true" || name == "continue_final_message" && v == "false" {
			continue
		}
		unsupported = append(unsupported, name)
	}
	if src.IgnoreEOS {
		unsupported = append(unsupported, "ignore_eos (requires an updated multiplexed worker)", "ignore_eos (requires decoded native EOS markers from the worker)")
	}
	if src.N != nil && *src.N != 1 {
		unsupported = append(unsupported, "n>1")
	}
	if src.FrequencyPenalty != nil && *src.FrequencyPenalty != 0 {
		unsupported = append(unsupported, "frequency_penalty")
	}
	if src.PresencePenalty != nil && *src.PresencePenalty != 0 {
		unsupported = append(unsupported, "presence_penalty")
	}
	if len(src.Bias) > 0 {
		unsupported = append(unsupported, "logit_bias")
	}
	if src.ResponseFormat != nil && src.ResponseFormat.Type != "" && src.ResponseFormat.Type != "text" {
		unsupported = append(unsupported, "response_format (only 'text')")
	}
	if req.Logprobs != nil && *req.Logprobs {
		unsupported = append(unsupported, "logprobs")
	}
	if src.TopLogprobs != nil {
		unsupported = append(unsupported, "top_logprobs")
	}
	if src.Parallel != nil && !*src.Parallel {
		unsupported = append(unsupported, "parallel_tool_calls=false")
	}
	switch src.ToolChoice {
	case nil, "auto":
	case "none":
		g.tools = nil
	default:
		unsupported = append(unsupported, "tool_choice (only 'none' or 'auto')")
	}
	if len(unsupported) > 0 {
		return fail(400, "unsupported_parameter", "Unsupported parameter(s): "+strings.Join(unsupported, ", ")+". This server honors temperature, top_p, top_k, seed, max_tokens/max_completion_tokens, stop, and tools for the configured tool-call format.")
	}
	g.visible = visibility == nil || *visibility
	w.muse = g
	return true
}

func glimmerID(kind string) string { return kind + "-" + strings.ReplaceAll(uuid.NewString(), "-", "") }

// GlimmerError is for errors before committing a streaming response.
func (w *ChatWriter) GlimmerError(status int, code, message string) {
	kind := "invalid_request_error"
	if status >= 500 {
		kind = "server_error"
	}
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	w.ResponseWriter.WriteHeader(status)
	_ = json.NewEncoder(w.ResponseWriter).Encode(map[string]any{"error": map[string]string{"message": message, "type": kind, "code": code}})
}

// StartGlimmer commits a role only after admission succeeds. Failure during
// generation is an in-band error, even if there have been no text deltas yet.
func (w *ChatWriter) StartGlimmer(model string) error {
	w.glimmer = true
	w.id = glimmerID("chatcmpl")
	w.createdAt = time.Now().UTC()
	if !w.stream {
		return nil
	}
	w.ResponseWriter.Header().Set("Content-Type", "text/event-stream")
	if err := w.glimmerChunk(model, map[string]any{"role": "assistant"}, "", nil); err != nil {
		return err
	}
	w.ResponseWriter.Flush()
	return nil
}

func (w *ChatWriter) glimmerChunk(model string, delta map[string]any, finish string, usage *openai.Usage) error {
	var choices = []any{}
	if delta != nil {
		choice := map[string]any{"index": 0, "delta": delta}
		if finish != "" {
			choice["finish_reason"] = finish
		}
		choices = append(choices, choice)
	}
	data := map[string]any{"id": w.id, "model": model, "object": "chat.completion.chunk", "created": w.createdAt.Unix(), "choices": choices}
	if usage != nil {
		data["usage"] = usage
	}
	return w.glimmerEvent(data)
}

func (w *ChatWriter) glimmerEvent(data any) error {
	raw, err := json.Marshal(data)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(w.ResponseWriter, "data: %s\n\n", raw)
	return err
}

func (w *ChatWriter) glimmerDone() (int, error) {
	return fmt.Fprint(w.ResponseWriter, "data: [DONE]\n\n")
}

// GlimmerActive is true after admission and before any chat events are written.
func (w *ChatWriter) GlimmerActive() bool { return w.glimmer }

// WriteGlimmerResponse accepts a typed event instead of decoding the Ollama
// JSON representation. The inner function.arguments string must retain its
// original number precision, key order and nesting.
func (w *ChatWriter) WriteGlimmerResponse(res api.ChatResponse) error {
	msg := map[string]any{}
	if res.Message.Thinking != "" {
		msg["reasoning_content"] = res.Message.Thinking
	}
	if res.Message.Content != "" {
		msg["content"] = res.Message.Content
	}
	if len(res.Message.ToolCalls) > 0 {
		calls := make([]openai.ToolCall, 0, len(res.Message.ToolCalls))
		for _, item := range res.Message.ToolCalls {
			f := item.Function
			args, err := renderers.GlimmerArguments(f.Arguments)
			if err != nil {
				return w.GlimmerFailure(502, "invalid_tool_output", fmt.Sprintf("Tool '%s' returned invalid arguments", f.Name))
			}
			call := openai.ToolCall{Index: f.Index, ID: glimmerID("call"), Type: "function"}
			call.Function.Name = f.Name
			call.Function.Arguments = args
			calls = append(calls, call)
		}
		msg["tool_calls"] = calls
		w.toolCallSent = true
	}
	if w.stream && len(msg) != 0 {
		if err := w.glimmerChunk(res.Model, msg, "", nil); err != nil {
			return err
		}
	}
	if !res.Done {
		return nil
	}
	if w.toolCallSent {
		res.DoneReason = "tool_calls"
	} else if res.DoneReason == "" {
		res.DoneReason = "stop"
	}
	usage := openai.ToUsage(api.ChatResponse{Metrics: res.Metrics})
	if usage.PromptTokensDetails == nil {
		usage.PromptTokensDetails = &openai.PromptTokensDetails{}
	}
	if w.stream {
		if err := w.glimmerChunk(res.Model, map[string]any{}, res.DoneReason, nil); err != nil {
			return err
		}
		if w.streamOptions != nil && w.streamOptions.IncludeUsage {
			if err := w.glimmerChunk(res.Model, nil, "", &usage); err != nil {
				return err
			}
		}
		_, err := w.glimmerDone()
		return err
	}
	msg["role"] = "assistant"
	if _, ok := msg["content"]; !ok {
		msg["content"] = nil
	}
	body := map[string]any{"id": w.id, "created": w.createdAt.Unix(), "model": res.Model, "object": "chat.completion", "choices": []any{map[string]any{"index": 0, "message": msg, "finish_reason": res.DoneReason}}, "usage": usage}
	w.ResponseWriter.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w.ResponseWriter).Encode(body)
}

// GlimmerFailure finishes a stream with an error, never a success trailer.
func (w *ChatWriter) GlimmerFailure(status int, code, message string) error {
	if !w.stream {
		w.GlimmerError(status, code, message)
		return nil
	}
	if err := w.glimmerEvent(map[string]any{"error": map[string]string{"message": message, "type": "server_error", "code": code}}); err != nil {
		return err
	}
	_, err := w.glimmerDone()
	return err
}
