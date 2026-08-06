package api

import (
	"bytes"
	"encoding/json"
	"fmt"
	"iter"
	"log/slog"
	"maps"
	"math"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/internal/toolargs"
	"github.com/ollama/ollama/types/model"
)

// StatusError is an error with an HTTP status code and message.
type StatusError struct {
	StatusCode   int
	Status       string
	ErrorMessage string `json:"error"`
}

func (e StatusError) Error() string {
	switch {
	case e.Status != "" && e.ErrorMessage != "":
		return fmt.Sprintf("%s: %s", e.Status, e.ErrorMessage)
	case e.Status != "":
		return e.Status
	case e.ErrorMessage != "":
		return e.ErrorMessage
	default:
		// this should not happen
		return "something went wrong, please see the ollama server logs for details"
	}
}

type AuthorizationError struct {
	StatusCode int
	Status     string
	SigninURL  string `json:"signin_url"`
}

func (e AuthorizationError) Error() string {
	if e.Status != "" {
		return e.Status
	}
	return "something went wrong, please see the ollama server logs for details"
}

// ImageData represents the raw binary data of an image file.
type ImageData []byte

// GenerateRequest describes a request sent by [Client.Generate]. While you
// have to specify the Model and Prompt fields, all the other fields have
// reasonable defaults for basic uses.
type GenerateRequest struct {
	// Model is the model name; it should be a name familiar to Ollama from
	// the library at https://ollama.com/library
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Prompt is the textual prompt to send to the model.
	Prompt string `json:"prompt"`

	// Suffix is the text that comes after the inserted text.
	Suffix string `json:"suffix"`

	// System overrides the model's default system message/prompt.
	System string `json:"system"`

	// Template overrides the model's default prompt template.
	Template string `json:"template"`

	// Context is the context parameter returned from a previous call to
	// [Client.Generate]. It can be used to keep a short conversational memory.
	Context []int `json:"context,omitempty"`

	// Stream specifies whether the response is streaming; it is true by default.
	Stream *bool `json:"stream,omitempty"`

	// Raw set to true means that no formatting will be applied to the prompt.
	Raw bool `json:"raw,omitempty"`

	// Format specifies the format to return a response in.
	Format json.RawMessage `json:"format,omitempty"`

	// KeepAlive controls how long the model will stay loaded in memory following
	// this request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Images is an optional list of raw image bytes accompanying this
	// request, for multimodal models.
	Images []ImageData `json:"images,omitempty"`

	// Options lists model-specific options. For example, temperature can be
	// set through this field, if the model supports it.
	Options map[string]any `json:"options"`

	// Think controls whether thinking/reasoning models will think before
	// responding. Can be a boolean (true/false), a model-defined thinking level,
	// or a positive integer giving an explicit thinking-token budget.
	// Needs to be a pointer so we can distinguish between false (request that
	// thinking _not_ be used) and unset (use the old behavior
	// before this option was introduced)
	Think *ThinkValue `json:"think,omitempty"`

	// Truncate is a boolean that, when set to true, truncates the chat history messages
	// if the rendered prompt exceeds the context length limit.
	Truncate *bool `json:"truncate,omitempty"`

	// Shift is a boolean that, when set to true, shifts the chat history
	// when hitting the context length limit instead of erroring.
	Shift *bool `json:"shift,omitempty"`

	// DebugRenderOnly is a debug option that, when set to true, returns the rendered
	// template instead of calling the model.
	DebugRenderOnly bool `json:"_debug_render_only,omitempty"`

	// Logprobs specifies whether to return log probabilities of the output tokens.
	Logprobs bool `json:"logprobs,omitempty"`

	// TopLogprobs is the number of most likely tokens to return at each token position,
	// each with an associated log probability. Only applies when Logprobs is true.
	// Valid values are 0-20. Default is 0 (only return the selected token's logprob).
	TopLogprobs int `json:"top_logprobs,omitempty"`
}

// ChatRequest describes a request sent by [Client.Chat].
type ChatRequest struct {
	// Model is the model name, as in [GenerateRequest].
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Messages is the messages of the chat - can be used to keep a chat memory.
	Messages []Message `json:"messages"`

	// Stream enables streaming of returned responses; true by default.
	Stream *bool `json:"stream,omitempty"`

	// Format is the format to return the response in (e.g. "json").
	Format json.RawMessage `json:"format,omitempty"`

	// KeepAlive controls how long the model will stay loaded into memory
	// following the request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Tools is an optional list of tools the model has access to.
	Tools `json:"tools,omitempty"`

	// Options lists model-specific options.
	Options map[string]any `json:"options"`

	// Think controls whether thinking/reasoning models will think before
	// responding. Can be a boolean (true/false), a model-defined thinking level,
	// or a positive integer giving an explicit thinking-token budget.
	Think *ThinkValue `json:"think,omitempty"`

	// Truncate is a boolean that, when set to true, truncates the chat history messages
	// if the rendered prompt exceeds the context length limit.
	Truncate *bool `json:"truncate,omitempty"`

	// Shift is a boolean that, when set to true, shifts the chat history
	// when hitting the context length limit instead of erroring.
	Shift *bool `json:"shift,omitempty"`

	// DebugRenderOnly is a debug option that, when set to true, returns the rendered
	// template instead of calling the model.
	DebugRenderOnly bool `json:"_debug_render_only,omitempty"`

	// Logprobs specifies whether to return log probabilities of the output tokens.
	Logprobs bool `json:"logprobs,omitempty"`

	// TopLogprobs is the number of most likely tokens to return at each token position,
	// each with an associated log probability. Only applies when Logprobs is true.
	// Valid values are 0-20. Default is 0 (only return the selected token's logprob).
	TopLogprobs int `json:"top_logprobs,omitempty"`
}

type Tools []Tool

func (t Tools) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

func (t Tool) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

// Message is a single message in a chat sequence. The message contains the
// role ("system", "user", or "assistant"), the content and an optional list
// of images.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// Thinking contains the text that was inside thinking tags in the
	// original model output when ChatRequest.Think is enabled.
	Thinking   string      `json:"thinking,omitempty"`
	Images     []ImageData `json:"images,omitempty"`
	ToolCalls  []ToolCall  `json:"tool_calls,omitempty"`
	ToolName   string      `json:"tool_name,omitempty"`
	ToolCallID string      `json:"tool_call_id,omitempty"`
}

func (m *Message) UnmarshalJSON(b []byte) error {
	type Alias Message
	var a Alias
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}

	*m = Message(a)
	m.Role = strings.ToLower(m.Role)
	return nil
}

type ToolCall struct {
	ID       string           `json:"id,omitempty"`
	Function ToolCallFunction `json:"function"`
}

type ToolCallFunction struct {
	Index     int                       `json:"index"`
	Name      string                    `json:"name"`
	Arguments ToolCallFunctionArguments `json:"arguments"`
}

// ToolCallFunctionArguments holds tool call arguments in insertion order.
type ToolCallFunctionArguments struct {
	om    *orderedmap.Map[string, any]
	order *argumentOrder
	rawState
}

// Embedding this private alias lets internal renderers recover JSON number
// spelling without changing Get, All, or the public Go method set.
type rawState = toolargs.State

// NewToolCallFunctionArguments creates a new empty ToolCallFunctionArguments.
func NewToolCallFunctionArguments() ToolCallFunctionArguments {
	return ToolCallFunctionArguments{om: orderedmap.New[string, any]()}
}

// Get retrieves a value by key.
func (t *ToolCallFunctionArguments) Get(key string) (any, bool) {
	if t == nil || t.om == nil {
		return nil, false
	}
	return t.om.Get(key)
}

// Set sets a key-value pair, preserving insertion order.
func (t *ToolCallFunctionArguments) Set(key string, value any) {
	if t == nil {
		return
	}
	if t.om == nil {
		*t = NewToolCallFunctionArguments()
	}
	t.om.Set(key, value)
	toolargs.Invalidate(&t.rawState, key)
}

// Len returns the number of arguments.
func (t *ToolCallFunctionArguments) Len() int {
	if t == nil || t.om == nil {
		return 0
	}
	return t.om.Len()
}

// All returns an iterator over all key-value pairs in insertion order.
func (t *ToolCallFunctionArguments) All() iter.Seq2[string, any] {
	if t == nil || t.om == nil {
		return func(yield func(string, any) bool) {}
	}
	return t.om.All()
}

// ToMap returns a regular map (order not preserved).
func (t *ToolCallFunctionArguments) ToMap() map[string]any {
	if t == nil || t.om == nil {
		return nil
	}
	return t.om.ToMap()
}

func (t *ToolCallFunctionArguments) String() string {
	if t == nil || t.om == nil {
		return "{}"
	}
	bts, _ := t.MarshalJSON()
	return string(bts)
}

func (t *ToolCallFunctionArguments) UnmarshalJSON(data []byte) error {
	*t = NewToolCallFunctionArguments()
	if err := t.decode(data); err != nil {
		return err
	}
	state, err := toolargs.Decode(data)
	if err != nil {
		return err
	}
	t.rawState = state
	return nil
}

func (t ToolCallFunctionArguments) MarshalJSON() ([]byte, error) {
	if t.om == nil {
		return []byte("{}"), nil
	}
	if t.order == nil {
		return json.Marshal(t.om)
	}
	return t.encode()
}

type Tool struct {
	Type     string       `json:"type"`
	Items    any          `json:"items,omitempty"`
	Function ToolFunction `json:"function"`
}

// PropertyType can be either a string or an array of strings
type PropertyType []string

// UnmarshalJSON implements the json.Unmarshaler interface
func (pt *PropertyType) UnmarshalJSON(data []byte) error {
	// Try to unmarshal as a string first
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*pt = []string{s}
		return nil
	}

	// If that fails, try to unmarshal as an array of strings
	var a []string
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	*pt = a
	return nil
}

// MarshalJSON implements the json.Marshaler interface
func (pt PropertyType) MarshalJSON() ([]byte, error) {
	if len(pt) == 1 {
		// If there's only one type, marshal as a string
		return json.Marshal(pt[0])
	}
	// Otherwise marshal as an array
	return json.Marshal([]string(pt))
}

// String returns a string representation of the PropertyType
func (pt PropertyType) String() string {
	if len(pt) == 0 {
		return ""
	}
	if len(pt) == 1 {
		return pt[0]
	}
	return fmt.Sprintf("%v", []string(pt))
}

// ToolPropertiesMap holds tool properties in insertion order.
type ToolPropertiesMap struct {
	om *orderedmap.Map[string, ToolProperty]
}

// NewToolPropertiesMap creates a new empty ToolPropertiesMap.
func NewToolPropertiesMap() *ToolPropertiesMap {
	return &ToolPropertiesMap{om: orderedmap.New[string, ToolProperty]()}
}

// Get retrieves a property by name.
func (t *ToolPropertiesMap) Get(key string) (ToolProperty, bool) {
	if t == nil || t.om == nil {
		return ToolProperty{}, false
	}
	return t.om.Get(key)
}

// Set sets a property, preserving insertion order.
func (t *ToolPropertiesMap) Set(key string, value ToolProperty) {
	if t == nil {
		return
	}
	if t.om == nil {
		t.om = orderedmap.New[string, ToolProperty]()
	}
	t.om.Set(key, value)
}

// Len returns the number of properties.
func (t *ToolPropertiesMap) Len() int {
	if t == nil || t.om == nil {
		return 0
	}
	return t.om.Len()
}

// All returns an iterator over all properties in insertion order.
func (t *ToolPropertiesMap) All() iter.Seq2[string, ToolProperty] {
	if t == nil || t.om == nil {
		return func(yield func(string, ToolProperty) bool) {}
	}
	return t.om.All()
}

// ToMap returns a regular map (order not preserved).
func (t *ToolPropertiesMap) ToMap() map[string]ToolProperty {
	if t == nil || t.om == nil {
		return nil
	}
	return t.om.ToMap()
}

func (t ToolPropertiesMap) MarshalJSON() ([]byte, error) {
	if t.om == nil {
		return []byte("null"), nil
	}
	return json.Marshal(t.om)
}

func (t *ToolPropertiesMap) UnmarshalJSON(data []byte) error {
	t.om = orderedmap.New[string, ToolProperty]()
	return json.Unmarshal(data, t.om)
}

type ToolProperty struct {
	AnyOf       []ToolProperty     `json:"anyOf,omitempty"`
	Type        PropertyType       `json:"type,omitempty"`
	Items       any                `json:"items,omitempty"`
	Description string             `json:"description,omitempty"`
	Enum        []any              `json:"enum,omitempty"`
	Properties  *ToolPropertiesMap `json:"properties,omitempty"`
	Required    []string           `json:"required,omitempty"`

	Extra map[string]any `json:"-"`
}

var toolPropertyKeys = []string{"anyOf", "type", "items", "description", "enum", "properties", "required"}

func (tp *ToolProperty) UnmarshalJSON(data []byte) error {
	type plain ToolProperty
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := unmodeledSchemaKeys(data, toolPropertyKeys)
	if err != nil {
		return err
	}
	p.Extra = extra
	*tp = ToolProperty(p)
	return nil
}

func (tp ToolProperty) MarshalJSON() ([]byte, error) {
	type plain ToolProperty
	return marshalWithExtra(plain(tp), tp.Extra, toolPropertyKeys)
}

// ToTypeScriptType converts a ToolProperty to a TypeScript type string
func (tp ToolProperty) ToTypeScriptType() string {
	if len(tp.AnyOf) > 0 {
		var types []string
		for _, anyOf := range tp.AnyOf {
			types = append(types, anyOf.ToTypeScriptType())
		}
		return strings.Join(types, " | ")
	}

	if len(tp.Type) == 0 {
		return "any"
	}

	if len(tp.Type) == 1 {
		return mapToTypeScriptType(tp.Type[0])
	}

	var types []string
	for _, t := range tp.Type {
		types = append(types, mapToTypeScriptType(t))
	}
	return strings.Join(types, " | ")
}

// mapToTypeScriptType maps JSON Schema types to TypeScript types
func mapToTypeScriptType(jsonType string) string {
	switch jsonType {
	case "string":
		return "string"
	case "number", "integer":
		return "number"
	case "boolean":
		return "boolean"
	case "array":
		return "any[]"
	case "object":
		return "Record<string, any>"
	case "null":
		return "null"
	default:
		return "any"
	}
}

type ToolFunctionParameters struct {
	Type       string             `json:"type"`
	Defs       any                `json:"$defs,omitempty"`
	Items      any                `json:"items,omitempty"`
	Required   []string           `json:"required,omitempty"`
	Properties *ToolPropertiesMap `json:"properties"`

	Extra map[string]any `json:"-"`
}

var toolFunctionParametersKeys = []string{"type", "$defs", "items", "required", "properties"}

func (t *ToolFunctionParameters) UnmarshalJSON(data []byte) error {
	type plain ToolFunctionParameters
	var p plain
	if err := json.Unmarshal(data, &p); err != nil {
		return err
	}
	extra, err := unmodeledSchemaKeys(data, toolFunctionParametersKeys)
	if err != nil {
		return err
	}
	p.Extra = extra
	*t = ToolFunctionParameters(p)
	return nil
}

func (t ToolFunctionParameters) MarshalJSON() ([]byte, error) {
	type plain ToolFunctionParameters
	return marshalWithExtra(plain(t), t.Extra, toolFunctionParametersKeys)
}

// TODO(jberg5): once go.mod is on Go 1.27, replace isModeledKey,
// unmodeledSchemaKeys and marshalWithExtra with an encoding/json/v2
// `json:",embed"` jsontext.Value field, which also keeps the client's key order.
func isModeledKey(key string, known []string) bool {
	return slices.ContainsFunc(known, func(k string) bool { return strings.EqualFold(k, key) })
}

func unmodeledSchemaKeys(data []byte, known []string) (map[string]any, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, err
	}
	var extra map[string]any
	for k, v := range raw {
		if isModeledKey(k, known) {
			continue
		}
		dec := json.NewDecoder(bytes.NewReader(v))
		dec.UseNumber()
		var val any
		if err := dec.Decode(&val); err != nil {
			return nil, err
		}
		if extra == nil {
			extra = make(map[string]any)
		}
		extra[k] = val
	}
	return extra, nil
}

func marshalWithExtra(v any, extra map[string]any, known []string) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	out := bytes.TrimRight(buf.Bytes(), "\n")
	if len(extra) == 0 {
		return out, nil
	}
	if len(out) < 2 || out[len(out)-1] != '}' {
		return nil, fmt.Errorf("marshalWithExtra: %T did not marshal to a JSON object", v)
	}
	res := bytes.NewBuffer(append([]byte(nil), out[:len(out)-1]...))
	empty := len(out) == 2
	for _, k := range slices.Sorted(maps.Keys(extra)) {
		if isModeledKey(k, known) {
			continue
		}
		var vb bytes.Buffer
		ve := json.NewEncoder(&vb)
		ve.SetEscapeHTML(false)
		if err := ve.Encode(extra[k]); err != nil {
			return nil, fmt.Errorf("marshal schema keyword %q: %w", k, err)
		}
		kb, _ := json.Marshal(k)
		if !empty {
			res.WriteByte(',')
		}
		empty = false
		res.Write(kb)
		res.WriteByte(':')
		res.Write(bytes.TrimRight(vb.Bytes(), "\n"))
	}
	res.WriteByte('}')
	return res.Bytes(), nil
}

func (t *ToolFunctionParameters) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

type ToolFunction struct {
	Name        string                 `json:"name"`
	Description string                 `json:"description,omitempty"`
	Parameters  ToolFunctionParameters `json:"parameters"`
}

func (t *ToolFunction) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

// TokenLogprob represents log probability information for a single token alternative.
type TokenLogprob struct {
	// Token is the text representation of the token.
	Token string `json:"token"`

	// Logprob is the log probability of this token.
	Logprob float64 `json:"logprob"`

	// Bytes contains the raw byte representation of the token
	Bytes []int `json:"bytes,omitempty"`
}

// Logprob contains log probability information for a generated token.
type Logprob struct {
	TokenLogprob

	// TopLogprobs contains the most likely tokens and their log probabilities
	// at this position, if requested via TopLogprobs parameter.
	TopLogprobs []TokenLogprob `json:"top_logprobs,omitempty"`
}

// ChatResponse is the response returned by [Client.Chat]. Its fields are
// similar to [GenerateResponse].
type ChatResponse struct {
	// Model is the model name that generated the response.
	Model string `json:"model"`

	// RemoteModel is the name of the upstream model that generated the response.
	RemoteModel string `json:"remote_model,omitempty"`

	// RemoteHost is the URL of the upstream Ollama host that generated the response.
	RemoteHost string `json:"remote_host,omitempty"`

	// CreatedAt is the timestamp of the response.
	CreatedAt time.Time `json:"created_at"`

	// Message contains the message or part of a message from the model.
	Message Message `json:"message"`

	// Done specifies if the response is complete.
	Done bool `json:"done"`

	// DoneReason is the reason the model stopped generating text.
	DoneReason string `json:"done_reason,omitempty"`

	// ThinkBudget is the budget that applied, in the form it was written: a
	// level such as "medium", or a token count. It is the request's think
	// value when that carried a budget, and the model's own `think_budget`
	// parameter otherwise — which is a budget the caller never sent and has no
	// other way to learn from the wire.
	ThinkBudget *ThinkValue `json:"think_budget,omitempty"`

	// ThinkBudgetTokens is what that budget resolved to for this request.
	//
	// A level is a share of the room the response has — `min(num_predict,
	// num_ctx)` — so it names a different number on every request as the
	// prompt grows, and no client can work it out from the level alone.
	// Reporting it is what lets a caller tell the model what it is actually
	// working within, and tell a truncated answer caused by a thinking bound
	// apart from one caused by the response cap.
	ThinkBudgetTokens int `json:"think_budget_tokens,omitempty"`

	DebugInfo *DebugInfo `json:"_debug_info,omitempty"`

	// Logprobs contains log probability information for the generated tokens,
	// if requested via the Logprobs parameter.
	Logprobs []Logprob `json:"logprobs,omitempty"`

	Metrics
}

// DebugInfo contains debug information for template rendering
type DebugInfo struct {
	RenderedTemplate string `json:"rendered_template"`
	ImageCount       int    `json:"image_count,omitempty"`
}

type Metrics struct {
	TotalDuration         time.Duration `json:"total_duration,omitempty"`
	LoadDuration          time.Duration `json:"load_duration,omitempty"`
	PromptEvalCount       int           `json:"prompt_eval_count,omitempty"`
	PromptEvalCachedCount *int          `json:"prompt_eval_cached_count,omitempty"`
	PromptEvalDuration    time.Duration `json:"prompt_eval_duration,omitempty"`
	EvalCount             int           `json:"eval_count,omitempty"`
	EvalDuration          time.Duration `json:"eval_duration,omitempty"`
}

// Options specified in [GenerateRequest].  If you add a new option here, also
// add it to the API docs.
type Options struct {
	Runner

	// Predict options used at runtime
	NumKeep          int      `json:"num_keep,omitempty"`
	Seed             int      `json:"seed,omitempty"`
	NumPredict       int      `json:"num_predict,omitempty"`
	TopK             int      `json:"top_k,omitempty"`
	TopP             float32  `json:"top_p,omitempty"`
	MinP             float32  `json:"min_p,omitempty"`
	TypicalP         float32  `json:"typical_p,omitempty"` // Deprecated: rejected as a model parameter; still accepted per request with a warning
	RepeatLastN      int      `json:"repeat_last_n,omitempty"`
	Temperature      float32  `json:"temperature,omitempty"`
	RepeatPenalty    float32  `json:"repeat_penalty,omitempty"`
	PresencePenalty  float32  `json:"presence_penalty,omitempty"`
	FrequencyPenalty float32  `json:"frequency_penalty,omitempty"`
	Stop             []string `json:"stop,omitempty"`

	// ThinkBudget bounds how many tokens the model may spend inside a thinking
	// block, as either a token count or an effort level. Models that reason at
	// length by default can ship a bound with `PARAMETER think_budget`; a think
	// value that carries its own budget takes precedence.
	ThinkBudget *ThinkValue `json:"think_budget,omitempty"`

	// ThinkBudgetMessage is written into the thinking block just before the
	// closing tag is forced, so the model reads that it has to answer now
	// rather than being cut off mid-sentence with no explanation. Empty means
	// force the bare closing tag. Only meaningful alongside a budget.
	ThinkBudgetMessage string `json:"think_budget_message,omitempty"`
}

// Runner options which must be set when the model is loaded into memory
type Runner struct {
	NumCtx          int   `json:"num_ctx,omitempty"`
	NumBatch        int   `json:"num_batch,omitempty"`
	NumGPU          int   `json:"num_gpu,omitempty"`
	MainGPU         *int  `json:"main_gpu,omitempty"`
	UseMMap         *bool `json:"use_mmap,omitempty"`
	NumThread       int   `json:"num_thread,omitempty"`
	DraftNumPredict int   `json:"draft_num_predict,omitempty"`
}

// SystemOneRequest is the request passed to [Client.SystemOne]. It asks a
// decision model typed questions about a state.
type SystemOneRequest struct {
	Model     string              `json:"model"`
	Runner    string              `json:"runner,omitempty"`
	State     json.RawMessage     `json:"state"`
	Images    []ImageData         `json:"images,omitempty"`
	Videos    []json.RawMessage   `json:"videos,omitempty"`
	Questions *SystemOneQuestions `json:"questions"`
	KeepAlive *Duration           `json:"keep_alive,omitempty"`
}

// SystemOneQuestions keeps questions in request order, which is the order of
// the answers.
type SystemOneQuestions = orderedmap.Map[string, SystemOneQuestion]

// SystemOneQuestion is a noul (yes/no), choice, or score question. Criteria is
// an object for noul and choice questions and an ordered array for score.
type SystemOneQuestion struct {
	Type         string          `json:"type"`
	Instructions json.RawMessage `json:"instructions"`
	Criteria     json.RawMessage `json:"criteria,omitempty"`
}

// SystemOneResponse is the response returned by [Client.SystemOne]. Each
// answer's type field says which answer fields it has.
type SystemOneResponse struct {
	Model                 string            `json:"model"`
	Answers               *SystemOneAnswers `json:"answers"`
	Usage                 SystemOneUsage    `json:"usage"`
	PromptEvalCachedCount *int              `json:"prompt_eval_cached_count,omitempty"`
}

// SystemOneAnswers keeps answers in request order.
type SystemOneAnswers = orderedmap.Map[string, json.RawMessage]

// SystemOneUsage counts the tokens evaluated and generated to answer.
type SystemOneUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

// EmbedRequest is the request passed to [Client.Embed].
type EmbedRequest struct {
	// Model is the model name.
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Input is the input to embed. Three shapes are accepted:
	//   - a string, or a []string — one text entry per item
	//   - a map with any of "text", "image", "audio" — one multimodal item
	//     (image/audio values are base64-encoded blobs)
	//   - a list mixing strings and those maps — a batch where each item
	//     owns its own media
	Input any `json:"input"`

	// KeepAlive controls how long the model will stay loaded in memory following
	// this request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Truncate truncates the input to fit the model's max sequence length.
	Truncate *bool `json:"truncate,omitempty"`

	// Dimensions truncates the output embedding to the specified dimension.
	Dimensions int `json:"dimensions,omitempty"`

	// Options lists model-specific options.
	Options map[string]any `json:"options"`
}

// EmbedResponse is the response from [Client.Embed].
type EmbedResponse struct {
	Model      string      `json:"model"`
	Embeddings [][]float32 `json:"embeddings"`

	TotalDuration   time.Duration `json:"total_duration,omitempty"`
	LoadDuration    time.Duration `json:"load_duration,omitempty"`
	PromptEvalCount int           `json:"prompt_eval_count,omitempty"`
}

// EmbeddingRequest is the request passed to [Client.Embeddings].
type EmbeddingRequest struct {
	// Model is the model name.
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Prompt is the textual prompt to embed.
	Prompt string `json:"prompt"`

	// KeepAlive controls how long the model will stay loaded in memory following
	// this request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Options lists model-specific options.
	Options map[string]any `json:"options"`
}

// EmbeddingResponse is the response from [Client.Embeddings].
type EmbeddingResponse struct {
	Embedding []float64 `json:"embedding"`
}

// CreateRequest is the request passed to [Client.Create].
type CreateRequest struct {
	// Model is the model name to create.
	Model string `json:"model"`

	// Stream specifies whether the response is streaming; it is true by default.
	Stream *bool `json:"stream,omitempty"`

	// Quantize is the quantization format to apply when importing safetensors weights.
	Quantize string `json:"quantize,omitempty"`

	// DraftQuantize is the quantization format to apply when importing safetensors draft weights.
	DraftQuantize string `json:"draft_quantize,omitempty"`

	// From is the name of the model or file to use as the source.
	From string `json:"from,omitempty"`

	// List is the list of local model tags to include in a manifest list.
	List []string `json:"list,omitempty"`

	// RemoteHost is the URL of the upstream ollama API for the model (if any).
	RemoteHost string `json:"remote_host,omitempty"`

	// Files maps source file names to their SHA-256 digests.
	Files map[string]string `json:"files,omitempty"`

	// DraftFiles maps draft source file names to their SHA-256 digests.
	DraftFiles map[string]string `json:"draft_files,omitempty"`

	// Adapters is a map of LoRA adapters to include when creating the model.
	//
	// Deprecated: LoRA adapters are no longer supported.
	Adapters map[string]string `json:"adapters,omitempty"`

	// Template is the template used when constructing a request to the model.
	Template string `json:"template,omitempty"`

	// License is a string or list of strings for licenses.
	License any `json:"license,omitempty"`

	// System is the system prompt for the model.
	System string `json:"system,omitempty"`

	// Parameters is a map of hyper-parameters which are applied to the model.
	Parameters map[string]any `json:"parameters,omitempty"`

	// Messages is a list of messages added to the model before chat and generation requests.
	Messages []Message `json:"messages,omitempty"`

	// Renderer is the name of the renderer used when constructing a request to the model.
	Renderer string `json:"renderer,omitempty"`

	// Parser is the name of the parser used to parse the output of the request.
	Parser string `json:"parser,omitempty"`

	// Requires is the minimum version of Ollama required by the model.
	Requires string `json:"requires,omitempty"`

	// Capabilities adds to the model's inherited or inferred capabilities.
	Capabilities []string `json:"capabilities,omitempty"`

	// Info is a map of additional information for the model
	Info map[string]any `json:"info,omitempty"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
	// Deprecated: use Quantize instead
	Quantization string `json:"quantization,omitempty"`
}

// DeleteRequest is the request passed to [Client.Delete].
type DeleteRequest struct {
	Model string `json:"model"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
}

// ShowRequest is the request passed to [Client.Show].
type ShowRequest struct {
	Model        string `json:"model"`
	Runner       string `json:"runner,omitempty"`
	AllManifests bool   `json:"all_manifests,omitempty"`
	System       string `json:"system"`

	// Template is deprecated
	Template string `json:"template"`
	Verbose  bool   `json:"verbose"`

	Options map[string]any `json:"options"`

	// Think is the think value the caller intends to send, used only to report
	// the budget it would produce. A level carries a budget of its own and
	// takes precedence over the model's `think_budget` parameter, exactly as it
	// does on a completion — so without it this endpoint can only answer for a
	// model that happens to carry a parameter, and answers nothing for the
	// common case of a caller that sets the level itself.
	Think *ThinkValue `json:"think,omitempty"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
}

// ShowResponse is the response returned from [Client.Show].
type ShowResponse struct {
	Thinking       *model.Thinking    `json:"thinking,omitempty"`
	License        string             `json:"license,omitempty"`  // Deprecated: use Licenses
	Licenses       []string           `json:"licenses,omitempty"` // one entry per license layer; License joins them
	Modelfile      string             `json:"modelfile,omitempty"`
	Parameters     string             `json:"parameters,omitempty"`
	Template       string             `json:"template,omitempty"`
	System         string             `json:"system,omitempty"`
	Renderer       string             `json:"renderer,omitempty"`
	Parser         string             `json:"parser,omitempty"`
	TemplateSource string             `json:"template_source,omitempty"`
	Details        ModelDetails       `json:"details,omitempty"`
	Messages       []Message          `json:"messages,omitempty"`
	RemoteModel    string             `json:"remote_model,omitempty"`
	RemoteHost     string             `json:"remote_host,omitempty"`
	ModelInfo      map[string]any     `json:"model_info"`
	ProjectorInfo  map[string]any     `json:"projector_info,omitempty"`
	Tensors        []Tensor           `json:"tensors,omitempty"`
	Capabilities   []model.Capability `json:"capabilities,omitempty"`
	Voices         []string           `json:"voices,omitempty"`
	Manifests      []ManifestSummary  `json:"manifests,omitempty"`
	ModifiedAt     time.Time          `json:"modified_at,omitempty"`
	Requires       string             `json:"requires,omitempty"`

	// ServingContextLength is the per-request local context limit when an
	// explicit configuration makes it known without loading the model. Zero
	// means unknown; the architecture maximum remains in ModelInfo.
	ServingContextLength int `json:"serving_context_length,omitempty"`

	// ThinkBudget is the model's own `think_budget` parameter, in the form it
	// was written. It also appears in Parameters, but only as a line of text a
	// caller would have to parse; naming it here matches the field on
	// [ChatResponse] and [GenerateResponse] so one name means one thing across
	// the API.
	ThinkBudget *ThinkValue `json:"think_budget,omitempty"`

	// ThinkBudgetTokens is what that budget resolves to against the model's
	// own `num_predict` and `num_ctx`. A request that sets either will resolve
	// to a different number, which is why the responses report their own.
	ThinkBudgetTokens int `json:"think_budget_tokens,omitempty"`
}

// ManifestSummary describes one child manifest available through a model tag.
type ManifestSummary struct {
	Digest   string `json:"digest,omitempty"`
	Runner   string `json:"runner,omitempty"`
	Format   string `json:"format,omitempty"`
	Selected bool   `json:"selected,omitempty"`
}

// ShowManifest is a single manifest summary returned from [Client.ShowManifests].
type ShowManifest struct {
	Runner string `json:"runner,omitempty"`
	ShowResponse
}

// ShowManifestsResponse is the response returned from [Client.ShowManifests].
type ShowManifestsResponse struct {
	Manifests []ShowManifest `json:"manifests"`
	License   string         `json:"license,omitempty"`
}

// CopyRequest is the request passed to [Client.Copy].
type CopyRequest struct {
	Source      string `json:"source"`
	Destination string `json:"destination"`
}

// PullRequest is the request passed to [Client.Pull].
type PullRequest struct {
	Model    string `json:"model"`
	Runner   string `json:"runner,omitempty"`
	Insecure bool   `json:"insecure,omitempty"` // Deprecated: ignored
	Username string `json:"username"`           // Deprecated: ignored
	Password string `json:"password"`           // Deprecated: ignored
	Stream   *bool  `json:"stream,omitempty"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
}

// ProgressResponse is the response passed to progress functions like
// [PullProgressFunc] and [PushProgressFunc].
type ProgressResponse struct {
	Status    string `json:"status"`
	Digest    string `json:"digest,omitempty"`
	Total     int64  `json:"total,omitempty"`
	Completed int64  `json:"completed,omitempty"`
}

// PushRequest is the request passed to [Client.Push].
type PushRequest struct {
	Model    string `json:"model"`
	Insecure bool   `json:"insecure,omitempty"`
	Username string `json:"username"`
	Password string `json:"password"`
	Stream   *bool  `json:"stream,omitempty"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
}

// ListResponse is the response from [Client.List].
type ListResponse struct {
	Models []ListModelResponse `json:"models"`
}

// ModelRecommendationsResponse is the response from [Client.ModelRecommendationsExperimental].
type ModelRecommendationsResponse struct {
	Recommendations []ModelRecommendation        `json:"recommendations"`
	Mappings        *ModelRecommendationMappings `json:"mappings,omitempty"`
}

// ModelRecommendationMapping defines one app-specific route preference.
type ModelRecommendationMapping struct {
	Model        string `json:"model"`
	RequiredPlan string `json:"required_plan,omitempty"`
}

// ModelRecommendationMappings defines the app-specific model routes.
type ModelRecommendationMappings map[string]ModelRecommendationMapping

// ModelRecommendation is a single recommendation entry in [ModelRecommendationsResponse].
type ModelRecommendation struct {
	Model           string                       `json:"model"`
	Description     string                       `json:"description"`
	ContextLength   int                          `json:"context_length,omitempty"`
	MaxOutputTokens int                          `json:"max_output_tokens,omitempty"`
	VRAMBytes       int64                        `json:"vram_bytes,omitempty"`
	RequiredPlan    string                       `json:"required_plan,omitempty"`
	Thinking        *ModelRecommendationThinking `json:"thinking,omitempty"`
}

// ModelRecommendationThinking advertises the controls a model honors and its
// default. Values may be booleans or named effort levels; other strings may
// still be accepted by the endpoint and fall back to the default.
type ModelRecommendationThinking = model.Thinking

// ProcessResponse is the response from [Client.Process].
type ProcessResponse struct {
	Models []ProcessModelResponse `json:"models"`
}

// ListModelResponse is a single model description in [ListResponse].
type ListModelResponse struct {
	Name         string             `json:"name"`
	Model        string             `json:"model"`
	RemoteModel  string             `json:"remote_model,omitempty"`
	RemoteHost   string             `json:"remote_host,omitempty"`
	ModifiedAt   time.Time          `json:"modified_at"`
	Size         int64              `json:"size"`
	Digest       string             `json:"digest"`
	Details      ModelDetails       `json:"details,omitempty"`
	Capabilities []model.Capability `json:"capabilities,omitempty"`
}

// ProcessModelResponse is a single model description in [ProcessResponse].
type ProcessModelResponse struct {
	Name          string       `json:"name"`
	Model         string       `json:"model"`
	Size          int64        `json:"size"`
	Digest        string       `json:"digest"`
	Details       ModelDetails `json:"details,omitempty"`
	ExpiresAt     time.Time    `json:"expires_at"`
	SizeVRAM      int64        `json:"size_vram"`
	ContextLength int          `json:"context_length"`
	Runner        string       `json:"runner,omitempty"`
}

type TokenResponse struct {
	Token string `json:"token"`
}

type CloudStatus struct {
	Disabled bool   `json:"disabled"`
	Source   string `json:"source"`
}

// StatusResponse is the response from [Client.CloudStatusExperimental].
type StatusResponse struct {
	Cloud CloudStatus `json:"cloud"`
}

// WebSearchRequest is the request for [Client.WebSearchExperimental].
type WebSearchRequest struct {
	Query      string `json:"query"`
	MaxResults int    `json:"max_results,omitempty"`
}

// WebSearchResult is a single result from [Client.WebSearchExperimental].
type WebSearchResult struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Content string `json:"content"`
}

// WebSearchResponse is the response from [Client.WebSearchExperimental].
type WebSearchResponse struct {
	Results []WebSearchResult `json:"results"`
}

// WebFetchRequest is the request for [Client.WebFetchExperimental].
type WebFetchRequest struct {
	URL string `json:"url"`
}

// WebFetchResponse is the response from [Client.WebFetchExperimental].
type WebFetchResponse struct {
	Title   string   `json:"title"`
	Content string   `json:"content"`
	Links   []string `json:"links,omitempty"`
}

// GenerateResponse is the response passed into [GenerateResponseFunc].
type GenerateResponse struct {
	// Model is the model name that generated the response.
	Model string `json:"model"`

	// RemoteModel is the name of the upstream model that generated the response.
	RemoteModel string `json:"remote_model,omitempty"`

	// RemoteHost is the URL of the upstream Ollama host that generated the response.
	RemoteHost string `json:"remote_host,omitempty"`

	// CreatedAt is the timestamp of the response.
	CreatedAt time.Time `json:"created_at"`

	// Response is the textual response itself.
	Response string `json:"response"`

	// Thinking contains the text that was inside thinking tags in the
	// original model output when ChatRequest.Think is enabled.
	Thinking string `json:"thinking,omitempty"`

	// Done specifies if the response is complete.
	Done bool `json:"done"`

	// DoneReason is the reason the model stopped generating text.
	DoneReason string `json:"done_reason,omitempty"`

	// Context is an encoding of the conversation used in this response; this
	// can be sent in the next request to keep a conversational memory.
	Context []int `json:"context,omitempty"`

	// ThinkBudget is the budget that applied, in the form it was written. See
	// the field of the same name on [ChatResponse].
	ThinkBudget *ThinkValue `json:"think_budget,omitempty"`

	// ThinkBudgetTokens is what that budget resolved to for this request. See
	// the field of the same name on [ChatResponse].
	ThinkBudgetTokens int `json:"think_budget_tokens,omitempty"`

	Metrics

	ToolCalls []ToolCall `json:"tool_calls,omitempty"`

	DebugInfo *DebugInfo `json:"_debug_info,omitempty"`

	// Logprobs contains log probability information for the generated tokens,
	// if requested via the Logprobs parameter.
	Logprobs []Logprob `json:"logprobs,omitempty"`
}

// ModelDetails provides details about a model.
type ModelDetails struct {
	ParentModel       string   `json:"parent_model"`
	Format            string   `json:"format"`
	Family            string   `json:"family"`
	Families          []string `json:"families"`
	ParameterSize     string   `json:"parameter_size"`
	QuantizationLevel string   `json:"quantization_level"`
	ContextLength     int      `json:"context_length,omitempty"`
	EmbeddingLength   int      `json:"embedding_length,omitempty"`

	// Runner identifies which runner serves this model. Manifest-list models
	// list one row per child manifest; Runner is what distinguishes them.
	Runner string `json:"runner,omitempty"`
}

// UserResponse provides information about a user.
type UserResponse struct {
	ID        uuid.UUID `json:"id"`
	Email     string    `json:"email"`
	Name      string    `json:"name"`
	Bio       string    `json:"bio,omitempty"`
	AvatarURL string    `json:"avatarurl,omitempty"`
	FirstName string    `json:"firstname,omitempty"`
	LastName  string    `json:"lastname,omitempty"`
	Plan      string    `json:"plan,omitempty"`
}

// Tensor describes the metadata for a given tensor.
type Tensor struct {
	Name  string   `json:"name"`
	Type  string   `json:"type"`
	Shape []uint64 `json:"shape"`
}

func (m *Metrics) Summary() {
	for _, line := range m.SummaryLines() {
		fmt.Fprintln(os.Stderr, line)
	}
}

// SummaryLines formats the available timing and token metrics for display.
func (m *Metrics) SummaryLines() []string {
	var lines []string
	if m.TotalDuration > 0 {
		lines = append(lines, fmt.Sprintf("total duration:       %v", m.TotalDuration))
	}

	if m.LoadDuration > 0 {
		lines = append(lines, fmt.Sprintf("load duration:        %v", m.LoadDuration))
	}

	if m.PromptEvalCount > 0 {
		lines = append(lines, fmt.Sprintf("prompt eval count:    %d token(s)", m.PromptEvalCount))
	}

	cached := 0
	if m.PromptEvalCachedCount != nil {
		cached = *m.PromptEvalCachedCount
	}
	if cached > 0 {
		lines = append(lines, fmt.Sprintf("prompt eval cached:   %d token(s)", cached))
	}

	if m.PromptEvalDuration > 0 {
		lines = append(lines, fmt.Sprintf("prompt eval duration: %s", m.PromptEvalDuration))
		uncached := max(0, m.PromptEvalCount-cached)
		lines = append(lines, fmt.Sprintf("prompt eval rate:     %.2f tokens/s", float64(uncached)/m.PromptEvalDuration.Seconds()))
	}

	if m.EvalCount > 0 {
		lines = append(lines, fmt.Sprintf("eval count:           %d token(s)", m.EvalCount))
	}

	if m.EvalDuration > 0 {
		lines = append(lines, fmt.Sprintf("eval duration:        %s", m.EvalDuration))
		lines = append(lines, fmt.Sprintf("eval rate:            %.2f tokens/s", float64(m.EvalCount)/m.EvalDuration.Seconds()))
	}
	return lines
}

func (opts *Options) FromMap(m map[string]any) error {
	valueOpts := reflect.ValueOf(opts).Elem() // names of the fields in the options struct
	typeOpts := reflect.TypeOf(opts).Elem()   // types of the fields in the options struct

	// build map of json struct tags to their types
	jsonOpts := make(map[string]reflect.StructField)
	for _, field := range reflect.VisibleFields(typeOpts) {
		jsonTag := strings.Split(field.Tag.Get("json"), ",")[0]
		if jsonTag != "" {
			jsonOpts[jsonTag] = field
		}
	}

	for key, val := range m {
		opt, ok := jsonOpts[key]
		if !ok {
			slog.Warn("invalid option provided", "option", key)
			continue
		}

		field := valueOpts.FieldByName(opt.Name)
		if field.IsValid() && field.CanSet() {
			if val == nil {
				continue
			}

			// Options that accept more than one JSON type decode themselves,
			// so re-encode the value and hand it to the field's unmarshaler.
			if field.Kind() == reflect.Pointer && field.Type().Implements(jsonUnmarshalerType) {
				data, err := json.Marshal(val)
				if err != nil {
					return fmt.Errorf("option %q could not be re-encoded: %w", key, err)
				}

				decoded := reflect.New(field.Type().Elem())
				if err := json.Unmarshal(data, decoded.Interface()); err != nil {
					return fmt.Errorf("option %q: %w", key, err)
				}
				field.Set(decoded)
				continue
			}

			switch field.Kind() {
			case reflect.Int:
				switch t := val.(type) {
				case int64:
					field.SetInt(t)
				case float64:
					// when JSON unmarshals numbers, it uses float64, not int
					field.SetInt(int64(t))
				default:
					return fmt.Errorf("option %q must be of type integer", key)
				}
			case reflect.Bool:
				val, ok := val.(bool)
				if !ok {
					return fmt.Errorf("option %q must be of type boolean", key)
				}
				field.SetBool(val)
			case reflect.Float32:
				// JSON unmarshals to float64
				val, ok := val.(float64)
				if !ok {
					return fmt.Errorf("option %q must be of type float32", key)
				}
				field.SetFloat(val)
			case reflect.String:
				val, ok := val.(string)
				if !ok {
					return fmt.Errorf("option %q must be of type string", key)
				}
				field.SetString(val)
			case reflect.Slice:
				// JSON unmarshals to []any, not []string
				val, ok := val.([]any)
				if !ok {
					return fmt.Errorf("option %q must be of type array", key)
				}
				// convert []any to []string
				slice := make([]string, len(val))
				for i, item := range val {
					str, ok := item.(string)
					if !ok {
						return fmt.Errorf("option %q must be of an array of strings", key)
					}
					slice[i] = str
				}
				field.Set(reflect.ValueOf(slice))
			case reflect.Pointer:
				switch field.Type().Elem().Kind() {
				case reflect.Bool:
					val, ok := val.(bool)
					if !ok {
						return fmt.Errorf("option %q must be of type boolean", key)
					}
					field.Set(reflect.ValueOf(&val))
				case reflect.Int:
					var i int
					switch t := val.(type) {
					case int64:
						i = int(t)
					case float64:
						i = int(t)
					default:
						return fmt.Errorf("option %q must be of type integer", key)
					}
					field.Set(reflect.ValueOf(&i))
				default:
					return fmt.Errorf("unknown type loading config params: %v %v", field.Kind(), field.Type())
				}
			default:
				return fmt.Errorf("unknown type loading config params: %v", field.Kind())
			}
		}
	}

	return nil
}

// DefaultOptions is the default set of options for [GenerateRequest]; these
// values are used unless the user specifies other values explicitly.
func DefaultOptions() Options {
	return Options{
		// options set on request to runner
		NumPredict: -1,

		// set a minimal num_keep to avoid issues on context shifts
		NumKeep:          4,
		Temperature:      0.8,
		TopK:             40,
		TopP:             0.9,
		TypicalP:         1.0,
		RepeatLastN:      64,
		RepeatPenalty:    1.0,
		PresencePenalty:  0.0,
		FrequencyPenalty: 0.0,
		Seed:             -1,

		Runner: Runner{
			// options set when the model is loaded
			NumCtx:          int(envconfig.ContextLength()),
			NumBatch:        512,
			NumGPU:          -1, // -1 here indicates that NumGPU should be set dynamically
			NumThread:       0,  // let the runtime decide
			DraftNumPredict: 4,
			UseMMap:         nil,
		},
	}
}

// ThinkValue represents a boolean, a model-defined thinking level, or a
// positive integer thinking-token budget.
type ThinkValue = model.ThinkValue

// ValidateLegacyThinking checks named levels for models without thinking metadata.
// Transport types are checked by ThinkValue.UnmarshalJSON or IsValid.
func ValidateLegacyThinking(think *ThinkValue) error {
	if !think.IsString() {
		return nil
	}
	if IsThinkLevel(think.String()) {
		return nil
	}
	return fmt.Errorf("invalid think value: %q (must be one of %q, true, false, or a positive thinking-token budget)", think.String(), ThinkLevels())
}

// ThinkLevels returns the effort levels that carry a thinking budget, weakest
// first. The OpenAI- and Anthropic-compatible endpoints validate their own
// effort fields against this for models without thinking metadata, so a level
// cannot be accepted by one entry point and rejected by another.
func ThinkLevels() []string {
	return model.ThinkLevels()
}

// IsThinkLevel reports whether a string is an effort level with a budget.
func IsThinkLevel(level string) bool {
	return model.IsThinkLevel(level)
}

// ThinkBudgetWindow returns the room a level is a share of. A level bounds
// thinking so a model still has room left to answer, which makes the response
// length the thing to divide: when the caller caps it with num_predict, a share
// of the context length can equal or exceed that cap and then bounds nothing —
// the model can spend the whole response thinking and stop at the cap with no
// answer. Prefer num_predict when it is set, and never exceed the context.
func ThinkBudgetWindow(numCtx, numPredict int) int {
	if numPredict <= 0 {
		return numCtx
	}
	if numCtx > 0 {
		return min(numPredict, numCtx)
	}
	return numPredict
}

type Duration struct {
	time.Duration
}

func (d Duration) MarshalJSON() ([]byte, error) {
	if d.Duration < 0 {
		return []byte("-1"), nil
	}
	return []byte("\"" + d.Duration.String() + "\""), nil
}

func (d *Duration) UnmarshalJSON(b []byte) (err error) {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}

	d.Duration = 5 * time.Minute

	switch t := v.(type) {
	case float64:
		if t < 0 {
			d.Duration = time.Duration(math.MaxInt64)
		} else {
			d.Duration = time.Duration(t * float64(time.Second))
		}
	case string:
		d.Duration, err = time.ParseDuration(t)
		if err != nil {
			return err
		}
		if d.Duration < 0 {
			d.Duration = time.Duration(math.MaxInt64)
		}
	default:
		return fmt.Errorf("Unsupported type: '%s'", reflect.TypeOf(v))
	}

	return nil
}

var jsonUnmarshalerType = reflect.TypeOf((*json.Unmarshaler)(nil)).Elem()

// FormatParams converts specified parameter options to their correct types
func FormatParams(params map[string][]string) (map[string]any, error) {
	opts := Options{}
	valueOpts := reflect.ValueOf(&opts).Elem() // names of the fields in the options struct
	typeOpts := reflect.TypeOf(opts)           // types of the fields in the options struct

	// build map of json struct tags to their types
	jsonOpts := make(map[string]reflect.StructField)
	for _, field := range reflect.VisibleFields(typeOpts) {
		jsonTag := strings.Split(field.Tag.Get("json"), ",")[0]
		if jsonTag != "" {
			jsonOpts[jsonTag] = field
		}
	}

	out := make(map[string]any)
	// iterate params and set values based on json struct tags
	for key, vals := range params {
		if opt, ok := jsonOpts[key]; !ok {
			return nil, fmt.Errorf("unknown parameter '%s'", key)
		} else {
			field := valueOpts.FieldByName(opt.Name)
			if field.IsValid() && field.CanSet() {
				switch field.Kind() {
				case reflect.Float32:
					floatVal, err := strconv.ParseFloat(vals[0], 32)
					if err != nil {
						return nil, fmt.Errorf("invalid float value %s", vals)
					}

					out[key] = float32(floatVal)
				case reflect.Int:
					intVal, err := strconv.ParseInt(vals[0], 10, 64)
					if err != nil {
						return nil, fmt.Errorf("invalid int value %s", vals)
					}

					out[key] = intVal
				case reflect.Bool:
					boolVal, err := strconv.ParseBool(vals[0])
					if err != nil {
						return nil, fmt.Errorf("invalid bool value %s", vals)
					}

					out[key] = boolVal
				case reflect.String:
					out[key] = vals[0]
				case reflect.Slice:
					// TODO: only string slices are supported right now
					out[key] = vals
				case reflect.Pointer:
					if field.Type().Implements(jsonUnmarshalerType) {
						// Either a number or a word, decided by the field
						if intVal, err := strconv.ParseInt(vals[0], 10, 64); err == nil {
							out[key] = intVal
						} else {
							out[key] = vals[0]
						}
						break
					}

					switch field.Type().Elem().Kind() {
					case reflect.Bool:
						boolVal, err := strconv.ParseBool(vals[0])
						if err != nil {
							return nil, fmt.Errorf("invalid bool value %s", vals)
						}
						out[key] = &boolVal
					case reflect.Int:
						intVal, err := strconv.ParseInt(vals[0], 10, 64)
						if err != nil {
							return nil, fmt.Errorf("invalid int value %s", vals)
						}
						out[key] = intVal
					default:
						return nil, fmt.Errorf("unknown type %s for %s", field.Kind(), key)
					}
				default:
					return nil, fmt.Errorf("unknown type %s for %s", field.Kind(), key)
				}
			}
		}
	}

	return out, nil
}
