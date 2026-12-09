package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/google/uuid"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/modelref"
)

type ChatClient interface {
	Chat(context.Context, *api.ChatRequest, api.ChatResponseFunc) error
}

type Session struct {
	Client           ChatClient
	EventSinks       []EventSink
	Tools            *Registry
	Skills           *SkillCatalog
	DisableTools     bool
	ApprovalPrompter ApprovalPrompter
	ApprovalState    *ApprovalState
	WorkingDir       string
	Compactor        Compactor
	// SupportsImages reports whether the active model accepts image input.
	// It is forwarded to tools via ToolContext so tools like read can return
	// image files as image data on the tool result message.
	SupportsImages bool
}

type RunOptions struct {
	IgnoreModelMessages bool
	ChatID              string
	Model               string
	SystemPrompt        string
	Messages            []api.Message
	NewMessages         []api.Message
	Format              string
	Options             map[string]any
	Think               *api.ThinkValue
	KeepAlive           *api.Duration
	// SkillName loads a catalog skill as an ordered synthetic tool call/result
	// before the first model request for this run.
	SkillName string
	// MaxToolRounds limits consecutive model/tool cycles. A positive value is
	// an explicit limit. Zero selects the model-specific default: local models
	// use the default guard and cloud models are unlimited. A negative value
	// disables the guard for tests or special callers.
	MaxToolRounds int
}

type RunResult struct {
	Status     RunStatus
	Messages   []api.Message
	Latest     api.ChatResponse
	WorkingDir string
}

const (
	defaultMaxToolRounds              = 300
	maxToolResultRunes                = 60000
	smallContextToolResultRunes       = 6000
	tinyContextToolResultRunes        = 3200
	smallContextToolResultTokenWindow = 8192
	tinyContextToolResultTokenWindow  = 4096
	toolTruncationMarkerReserveTokens = 64
	toolOutputFullOmissionPrefix      = "[tool output truncated: output omitted because the context is full]"
)

type toolOutputOverflow struct {
	toolName   string
	toolCallID string
	content    string
}

type toolBatchResult struct {
	messages  []api.Message
	stop      toolExecutionStop
	overflows []toolOutputOverflow
}

// toolExecutionStop is the batch-level outcome for a group of tool calls,
// distinct from per-call Event.Status values. The values overlap with
// runFinish.status ("denied", "canceled") because a denied or canceled
// batch also terminates the run with the matching status.
type toolExecutionStop string

const (
	toolExecutionDenied   toolExecutionStop = "denied"
	toolExecutionCanceled toolExecutionStop = "canceled"
)

const toolExecutionDisabledMessage = "Tool execution disabled."

type runPhase int

const (
	runPhaseModel runPhase = iota
	runPhaseTools
	runPhaseCompact
	runPhaseDone
)

// run owns the mutable state for a single Session.Run invocation.
type run struct {
	session *Session

	runID string
	opts  RunOptions

	phase runPhase

	messages []api.Message
	latest   api.ChatResponse

	budget PromptBudget

	assistant        api.Message
	pendingToolCalls []api.ToolCall
	canceled         bool

	toolBatch *toolBatchResult

	consecutiveModelErrors int
	modelRetries           int
	recoveredContext       bool
	toolRounds             int
	maxToolRounds          int
	compactionSkipNotified bool

	finish runFinish

	// deniedTools refuses re-asking about calls a human already denied in
	// this run, keyed by toolArgsKey; the value is the model-facing denial
	// text. Denials keep the run alive, so a model that retries the same
	// call must get the refusal back instead of another prompt.
	deniedTools map[string]string
}

type runFinish struct {
	status         RunStatus
	ignoreCanceled bool
	err            error
}

func (r *run) finishDone() {
	r.finish = runFinish{status: RunStatusDone}
	r.phase = runPhaseDone
}

func (r *run) finishDenied() {
	r.finish = runFinish{status: RunStatusDenied}
	r.phase = runPhaseDone
}

func (r *run) finishCanceled() {
	r.finish = runFinish{status: RunStatusCanceled, ignoreCanceled: true}
	r.phase = runPhaseDone
}

func (r *run) finishError(err error) {
	r.finish = runFinish{err: err}
	r.phase = runPhaseDone
}

func (s *Session) Run(ctx context.Context, opts RunOptions) (*RunResult, error) {
	if err := s.validateRun(opts); err != nil {
		return nil, err
	}
	if s.ApprovalState == nil {
		s.ApprovalState = &ApprovalState{}
	}
	runID := uuid.NewString()

	budget := s.runBudget(opts)
	messages, err := s.buildRunMessages(ctx, runID, opts, budget)
	if err != nil {
		return nil, err
	}
	activatedSkill, err := s.activateSkill(ctx, runID, opts)
	if err != nil {
		s.emit(newErrorEvent(newEventMetadata(runID, opts), err.Error()))
		return nil, err
	}
	if len(activatedSkill) > 0 {
		messages = append(messages, activatedSkill...)
		if err := s.checkPreflightPromptBudget(budget, opts, messages); err != nil {
			s.emit(newErrorEvent(newEventMetadata(runID, opts), err.Error()))
			return nil, err
		}
	}

	r := &run{
		session:       s,
		runID:         runID,
		opts:          opts,
		phase:         runPhaseModel,
		messages:      messages,
		budget:        budget,
		maxToolRounds: resolvedMaxToolRounds(opts.Model, opts.MaxToolRounds),
		deniedTools:   make(map[string]string),
	}
	return r.run(ctx)
}

func (r *run) run(ctx context.Context) (*RunResult, error) {
	for {
		var err error
		switch r.phase {
		case runPhaseModel:
			err = r.runModelStep(ctx)
		case runPhaseTools:
			err = r.runToolStep(ctx)
		case runPhaseCompact:
			err = r.runCompactionStep(ctx)
		case runPhaseDone:
			return r.finishRun(ctx)
		}
		if err != nil {
			r.abort(ctx, err)
		}
	}
}

func (r *run) abort(ctx context.Context, err error) {
	r.messages = append(r.messages, unansweredToolResults(r.messages, "Tool execution aborted: "+err.Error())...)
	if isContextCanceledError(ctx, err) {
		r.finishCanceled()
		return
	}
	r.finishError(err)
}

// unansweredToolResults returns a tool result for every tool call in the
// trailing assistant turn that has no result yet.
func unansweredToolResults(messages []api.Message, content string) []api.Message {
	last := -1
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "assistant" {
			last = i
			break
		}
	}
	if last < 0 || len(messages[last].ToolCalls) == 0 {
		return nil
	}
	answered := make(map[string]bool)
	for _, msg := range messages[last+1:] {
		if msg.Role == "tool" {
			answered[msg.ToolCallID] = true
		}
	}
	var out []api.Message
	for _, call := range messages[last].ToolCalls {
		if !answered[call.ID] {
			out = append(out, toolMessage(call.Function.Name, call.ID, content))
		}
	}
	return out
}

// validateRun checks the preconditions for a run.
func (s *Session) validateRun(opts RunOptions) error {
	if s == nil {
		return errors.New("nil session")
	}
	if s.Client == nil {
		return errors.New("agent session requires a chat client")
	}
	if opts.Model == "" {
		return errors.New("agent session requires a model")
	}
	return nil
}

// buildRunMessages sanitizes the provided message history, runs the preflight
// prompt-budget check, and returns the initial message list for the run. It
// emits an EventError and returns it if the preflight check fails.
func (s *Session) buildRunMessages(ctx context.Context, runID string, opts RunOptions, budget PromptBudget) ([]api.Message, error) {
	messages := make([]api.Message, 0, len(opts.Messages)+len(opts.NewMessages))
	for _, msg := range opts.Messages {
		messages = append(messages, sanitizeMessageForRun(msg))
	}
	for _, msg := range opts.NewMessages {
		msg = sanitizeMessageForRun(msg)
		messages = append(messages, msg)
	}

	if n := len(opts.Messages); n > 0 && len(opts.NewMessages) > 0 && budget.Threshold() > 0 && budget.Estimate(messages) >= budget.ContextWindow() && budget.Estimate(opts.NewMessages) < budget.Threshold() {
		if history, ok := s.summarizeHistory(ctx, runID, opts, budget, messages[:n]); ok {
			messages = append(history, messages[n:]...)
		}
	}
	if err := s.checkPreflightPromptBudget(budget, opts, messages); err != nil {
		s.emit(newErrorEvent(newEventMetadata(runID, opts), err.Error()))
		return nil, err
	}
	return messages, nil
}

// runBudget builds the per-run PromptBudget from the compactor's configured
// capacity (resolved against runtime options) and binds the run's prompt
// shape (system prompt, tools, format) so estimation needs only messages. A
// nil compactor yields a budget with the prompt shape bound but a zero context
// window, which disables sizing, matching the previous behavior.
// ResolveCompactionThreshold is applied so a zero configured threshold falls
// back to the default fraction, preserving the former compactionThresholdTokens
// behavior relied on by compactor implementations that report 0.
func (s *Session) runBudget(opts RunOptions) PromptBudget {
	if s.Compactor == nil {
		return NewPromptBudget(0, 0, opts.SystemPrompt, s.availableTools(), opts.Format)
	}
	return NewPromptBudget(s.Compactor.ContextWindowTokens(opts.Options), ResolveCompactionThreshold(s.Compactor.Threshold()), opts.SystemPrompt, s.availableTools(), opts.Format)
}

func (r *run) runModelStep(ctx context.Context) error {
	opts := r.opts
	meta := newEventMetadata(r.runID, opts)

	assistant, pendingToolCalls, canceled, err := r.session.chatRound(ctx, r.runID, opts, r.messages, &r.latest)
	if err != nil {
		var statusErr api.StatusError
		switch {
		case messageEmpty(assistant) && !r.recoveredContext && contextOverflow(err) && r.recoverContext(ctx, false):
			return nil
		case errors.As(err, &statusErr) && isToolCallParseError(statusErr) && r.consecutiveModelErrors < 2:
			// The model produced output the server could not parse; tell it so
			// it can correct itself, rather than resending the same request.
			r.consecutiveModelErrors++
			r.messages = append(r.messages, api.Message{
				Role:    "user",
				Content: fmt.Sprintf("Your previous response caused an error: %s\n\nPlease try again with a valid response.", statusErr.ErrorMessage),
			})
			return nil
		case messageEmpty(assistant) && isTransientModelError(err) && r.modelRetries < len(modelRetryDelays):
			// Nothing streamed, so the same request can be resent without
			// leaving partial output behind in any UI.
			delay := modelRetryDelays[r.modelRetries]
			r.modelRetries++
			_ = r.session.emit(newModelRetry(meta, r.modelRetries, delay, err.Error()))
			select {
			case <-time.After(delay):
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		r.session.emit(newErrorEvent(meta, err.Error()))
		return err
	}
	r.consecutiveModelErrors = 0
	r.modelRetries = 0
	r.assistant = assistant
	r.pendingToolCalls = pendingToolCalls
	r.canceled = canceled

	if !messageEmpty(assistant) {
		r.messages = append(r.messages, assistant)
	}

	if len(pendingToolCalls) == 0 && !canceled && r.latest.DoneReason == "length" && len(r.session.availableTools()) > 0 && !r.recoveredContext && !hasExplicitOutputLimit(opts.Options) {
		// Continue a truncated answer once, without replaying any completed action.
		if r.recoverContext(ctx, true) {
			return nil
		}
	}
	if len(pendingToolCalls) == 0 {
		r.toolBatch = nil
		r.phase = runPhaseCompact
		return nil
	}

	if canceled {
		skipped, skipErr := r.session.skipToolCalls(ctx, r.runID, opts, r.budget, r.messages, pendingToolCalls, toolSkippedCanceled)
		if skipErr != nil {
			r.session.emit(newErrorEvent(meta, skipErr.Error()))
			return skipErr
		}
		r.messages = append(r.messages, skipped...)
		r.finishCanceled()
		return nil
	}

	if r.session.DisableTools || opts.Format != "" {
		if r.toolRounds > 0 {
			return errors.New("model continued calling tools with tools disabled")
		}
		batch, skipErr := r.session.disabledToolCalls(ctx, r.runID, opts, r.budget, r.messages, pendingToolCalls)
		if skipErr != nil {
			r.session.emit(newErrorEvent(meta, skipErr.Error()))
			return skipErr
		}
		r.messages = append(r.messages, batch.messages...)
		r.toolBatch = &batch
		r.phase = runPhaseCompact
		return nil
	}

	if r.session.Tools == nil {
		r.finishDone()
		return nil
	}

	if r.maxToolRounds >= 0 && r.toolRounds >= r.maxToolRounds {
		content := fmt.Sprintf("Tool execution skipped because the max tool-round limit of %d was reached. Send another message to continue.", r.maxToolRounds)
		toolMessages, skipErr := r.session.skipToolCalls(ctx, r.runID, opts, r.budget, r.messages, pendingToolCalls, content)
		if skipErr != nil {
			r.session.emit(newErrorEvent(meta, skipErr.Error()))
			return skipErr
		}
		r.messages = append(r.messages, toolMessages...)
		err := fmt.Errorf("tool round limit reached after %d rounds; send another message to continue", r.maxToolRounds)
		r.session.emit(newErrorEvent(meta, err.Error()))
		r.finishError(err)
		return nil
	}

	r.phase = runPhaseTools
	return nil
}

func (r *run) runToolStep(ctx context.Context) error {
	batch, err := r.session.executeToolCalls(ctx, r.runID, r.opts, r.budget, r.messages, r.pendingToolCalls, r.deniedTools)
	if err != nil {
		r.session.emit(newErrorEvent(newEventMetadata(r.runID, r.opts), err.Error()))
		return err
	}

	r.messages = append(r.messages, batch.messages...)
	r.toolBatch = &batch
	r.phase = runPhaseCompact
	return nil
}

func (r *run) runCompactionStep(ctx context.Context) error {
	opts := r.opts
	meta := newEventMetadata(r.runID, opts)
	var err error

	var compactedMessages []api.Message
	if r.toolBatch != nil && len(r.toolBatch.overflows) > 0 {
		compactedMessages, _, r.compactionSkipNotified, err = r.session.compactForToolOutputOverflow(ctx, r.runID, opts, r.budget, r.messages, r.latest, r.assistant, r.toolBatch.messages, r.toolBatch.overflows, r.compactionSkipNotified)
	} else {
		compactedMessages, _, r.compactionSkipNotified, err = r.session.maybeCompact(ctx, r.runID, opts, r.budget, r.messages, r.latest, r.compactionSkipNotified)
	}
	r.messages = compactedMessages
	if err != nil {
		r.session.emit(newErrorEvent(meta, err.Error()))
		r.finishError(err)
		return nil
	}

	if r.toolBatch == nil {
		if r.canceled {
			r.finishCanceled()
			return nil
		}
		r.finishDone()
		return nil
	}

	switch r.toolBatch.stop {
	case toolExecutionDenied:
		r.finishDenied()
	case toolExecutionCanceled:
		r.finishCanceled()
	default:
		r.toolRounds++
		r.assistant = api.Message{}
		r.pendingToolCalls = nil
		r.toolBatch = nil
		r.phase = runPhaseModel
	}
	return nil
}

func (r *run) finishRun(ctx context.Context) (*RunResult, error) {
	result := &RunResult{Status: r.finish.status, Messages: r.messages, Latest: r.latest, WorkingDir: r.session.WorkingDir}
	if r.finish.status != "" {
		event := newRunFinished(newEventMetadata(r.runID, r.opts), r.finish.status)
		var err error
		if r.finish.ignoreCanceled {
			err = r.session.emitIgnoringCanceled(ctx, event)
		} else {
			err = r.session.emit(event)
		}
		if err != nil {
			return result, err
		}
	}
	return result, r.finish.err
}

// ChatRequest prepares one model round, including the active tools and context limits.
// The TUI uses the same request builder for its local prompt preview.
func (s *Session) ChatRequest(opts RunOptions, messages []api.Message) api.ChatRequest {
	var tools api.Tools
	if !s.DisableTools && opts.Format == "" {
		tools = s.availableTools()
	}
	req := buildChatRequest(opts, messages, tools)
	if len(tools) > 0 && s.Compactor != nil && !modelref.HasExplicitCloudSource(opts.Model) {
		reject := false
		req.Truncate = &reject
		req.Shift = &reject
		budget := s.runBudget(opts)
		if size := budget.ContextWindow(); size > 0 && size <= 32768 && !hasExplicitOutputLimit(opts.Options) {
			remaining := size - budget.Estimate(messages) - 128
			if remaining > 0 {
				req.Options = maps.Clone(opts.Options)
				if req.Options == nil {
					req.Options = map[string]any{}
				}
				req.Options["num_predict"] = remaining
			}
		}
	}

	return req
}

func (s *Session) chatRound(ctx context.Context, runID string, opts RunOptions, messages []api.Message, latest *api.ChatResponse) (api.Message, []api.ToolCall, bool, error) {
	meta := newEventMetadata(runID, opts)
	req := s.ChatRequest(opts, messages)
	assistant := api.Message{Role: "assistant"}
	var thinking, content strings.Builder
	var pendingToolCalls []api.ToolCall

	err := s.Client.Chat(ctx, &req, func(response api.ChatResponse) error {
		if response.Message.Role != "" {
			assistant.Role = response.Message.Role
		}

		if messageEmpty(response.Message) {
			*latest = response
			return nil
		}

		if response.Message.Thinking != "" {
			thinking.WriteString(response.Message.Thinking)
			if err := s.emit(newThinkingDelta(meta, response.Message.Thinking)); err != nil {
				return err
			}
		}

		if response.Message.Content != "" {
			content.WriteString(response.Message.Content)
			if err := s.emit(newMessageDelta(meta, response.Message.Content)); err != nil {
				return err
			}
		}

		if len(response.Message.ToolCalls) > 0 {
			for i := range response.Message.ToolCalls {
				if response.Message.ToolCalls[i].ID == "" {
					response.Message.ToolCalls[i].ID = uuid.NewString()
				}
			}
			assistant.ToolCalls = append(assistant.ToolCalls, response.Message.ToolCalls...)
			pendingToolCalls = append(pendingToolCalls, response.Message.ToolCalls...)
			if err := s.emit(newToolCallDetected(meta, response.Message.ToolCalls)); err != nil {
				return err
			}
		}

		*latest = response
		return nil
	})
	assistant.Thinking = thinking.String()
	assistant.Content = content.String()
	if err != nil {
		if isContextCanceledError(ctx, err) {
			return assistant, pendingToolCalls, true, nil
		}
		return assistant, pendingToolCalls, false, err
	}

	// Report the round's usage to UIs: the final streaming chunk carries the
	// Ollama metrics (input tokens, output tokens, and cached prompt tokens
	// when the server reports them). Skip rounds with no usage at all —
	// e.g. cloud models that report nothing — so silent UIs stay silent.
	if metrics := latest.Metrics; hasUsageMetrics(metrics) {
		_ = s.emit(newMetricsEvent(meta, &metrics))
	}

	return assistant, pendingToolCalls, false, nil
}

// hasUsageMetrics reports whether the final streaming chunk carried any
// token counts. Metrics that only measure wall-clock durations still count:
// input/output token display is the point, so require at least one count.
func hasUsageMetrics(metrics api.Metrics) bool {
	return metrics.PromptEvalCount > 0 || metrics.EvalCount > 0 ||
		(metrics.PromptEvalCachedCount != nil && *metrics.PromptEvalCachedCount > 0)
}

func buildChatRequest(opts RunOptions, messages []api.Message, tools api.Tools) api.ChatRequest {
	requestMessages := sanitizeMessagesForRequest(messages)
	if strings.TrimSpace(opts.SystemPrompt) != "" {
		withSystem := make([]api.Message, 0, len(requestMessages)+1)
		withSystem = append(withSystem, api.Message{Role: "system", Content: opts.SystemPrompt})
		requestMessages = append(withSystem, requestMessages...)
	}

	format := opts.Format
	if format == "json" {
		format = `"` + format + `"`
	}

	req := api.ChatRequest{
		IgnoreModelMessages: opts.IgnoreModelMessages,
		Model:               opts.Model,
		Messages:            requestMessages,
		Format:              json.RawMessage(format),
		Options:             opts.Options,
		Think:               opts.Think,
	}
	if opts.KeepAlive != nil {
		req.KeepAlive = opts.KeepAlive
	}
	if len(tools) > 0 && opts.Format == "" {
		req.Tools = tools
	}
	return req
}

func (s *Session) currentWorkingDir() string {
	if s.WorkingDir != "" {
		return s.WorkingDir
	}
	wd, err := os.Getwd()
	if err != nil {
		return ""
	}
	s.WorkingDir = wd
	return s.WorkingDir
}

func (s *Session) applyToolWorkingDir(next string) bool {
	next = strings.TrimSpace(next)
	if next == "" {
		return false
	}
	current := s.currentWorkingDir()
	nextAbs, err := canonicalSessionPath(next)
	if err != nil {
		return false
	}
	if current == nextAbs {
		return false
	}
	s.WorkingDir = nextAbs
	return true
}

func canonicalSessionPath(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err == nil {
		return resolved, nil
	}
	return abs, nil
}

func isContextCanceledError(ctx context.Context, err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) {
		return true
	}
	return ctx != nil && errors.Is(ctx.Err(), context.Canceled) && strings.Contains(err.Error(), "context canceled")
}

func resolvedMaxToolRounds(model string, value int) int {
	if value != 0 {
		return value
	}
	if modelref.HasExplicitCloudSource(model) {
		return -1
	}
	return defaultMaxToolRounds
}

func (s *Session) availableTools() api.Tools {
	if s == nil || s.DisableTools || s.Tools == nil {
		return nil
	}
	return s.Tools.Tools()
}

func messageEmpty(msg api.Message) bool {
	return msg.Content == "" && msg.Thinking == "" && len(msg.ToolCalls) == 0
}
