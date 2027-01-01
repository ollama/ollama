package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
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
	ReportRequest    func(context.Context, api.ChatRequest) error
	EventSinks       []EventSink
	Tools            *Registry
	Skills           *SkillCatalog
	DisableTools     bool
	ApprovalPrompter ApprovalPrompter
	ApprovalState    *ApprovalState
	WorkingDir       string
	Compactor        Compactor
	SupportsImages   bool
	// Interject returns messages the user sent since the run started, given the
	// conversation so far. It is called between model rounds, and before the run
	// finishes, which carries on if there are any.
	Interject func(messages []api.Message) []api.Message
}

type RunOptions struct {
	ChatID       string
	Model        string
	SystemPrompt string
	Messages     []api.Message
	NewMessages  []api.Message
	Format       string
	Options      map[string]any
	Think        *api.ThinkValue
	KeepAlive    *api.Duration
	AutoVerify   bool
	// SkillName injects a skill call and result before the first model request.
	SkillName string
	// MaxToolRounds defaults to a local limit or unlimited cloud rounds. Negative values disable the limit.
	MaxToolRounds int
}

type RunResult struct {
	Status     RunStatus
	Messages   []api.Message
	Latest     api.ChatResponse
	WorkingDir string
}

const (
	autoVerifyMinCalls                = 5
	promptReserveTokens               = 128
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
	executed  int
	messages  []api.Message
	stop      toolExecutionStop
	overflows []toolOutputOverflow
}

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

type run struct {
	session *Session

	runID string
	opts  RunOptions

	phase runPhase

	messages  []api.Message
	turnStart int
	latest    api.ChatResponse

	budget PromptBudget

	assistant        api.Message
	pendingToolCalls []api.ToolCall
	canceled         bool

	toolBatch *toolBatchResult

	consecutiveModelErrors int
	modelRetries           int
	recoveredContext       bool
	toolRounds             int
	executedTools          int
	verifyAt               int // Insert one reminder here on the wire while verifying. Zero before the first answer.
	maxToolRounds          int
	compactionSkipNotified bool
	firstTokenCaptured     bool
	firstToken             time.Duration

	finish runFinish

	// Remember refusals for this run so retrying the same call cannot prompt the user again.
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
	r := &run{
		session:       s,
		runID:         uuid.NewString(),
		opts:          opts,
		phase:         runPhaseModel,
		budget:        s.PromptBudget(opts),
		maxToolRounds: resolvedMaxToolRounds(opts.Model, opts.MaxToolRounds),
		deniedTools:   make(map[string]string),
	}
	if err := r.prepareMessages(ctx); err != nil {
		s.emit(newEventMetadata(r.runID, opts).event(&RunError{Error: err.Error()}))
		return nil, err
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
	if !s.SupportsImages {
		for _, msg := range opts.NewMessages {
			if len(msg.Images) > 0 {
				return fmt.Errorf("%s does not support attachments", opts.Model)
			}
		}
	}
	return nil
}

func (r *run) prepareMessages(ctx context.Context) error {
	skill, err := r.session.activateSkill(ctx, r.runID, r.opts)
	if err != nil {
		return err
	}
	r.messages = make([]api.Message, 0, len(r.opts.Messages)+len(r.opts.NewMessages)+len(skill))
	for _, msg := range r.opts.Messages {
		r.messages = append(r.messages, sanitizeMessageForRun(msg))
	}
	r.turnStart = len(r.messages)
	for _, msg := range r.opts.NewMessages {
		r.messages = append(r.messages, sanitizeMessageForRun(msg))
	}
	r.messages = append(r.messages, skill...)

	if err := r.session.checkPreflightPromptBudget(r.budget, r.opts, r.messages); err != nil {
		turn := r.messages[r.turnStart:]
		if len(turn) == 0 || r.budget.Estimate(turn) >= r.budget.Threshold() || !r.compactHistory(ctx, r.messages[:r.turnStart], turn) {
			return err
		}
	}
	return nil
}

func (s *Session) PromptBudget(opts RunOptions) PromptBudget {
	if s.Compactor == nil {
		return NewPromptBudget(0, 0, opts.SystemPrompt, s.availableTools(), opts.Format)
	}
	return NewPromptBudget(s.Compactor.ContextWindowTokens(opts.Options), ResolveCompactionThreshold(s.Compactor.Threshold()), opts.SystemPrompt, s.availableTools(), opts.Format)
}

func (r *run) withVerificationReminder(at int) []api.Message {
	return slices.Insert(slices.Clip(r.messages), at, api.Message{Role: "user", Content: verificationReminder})
}

func (r *run) modelRequest(ctx context.Context) (*api.ChatRequest, error) {
	messages := r.messages
	if r.verifyAt > 0 {
		messages = r.withVerificationReminder(r.verifyAt)
	}
	req := r.session.ChatRequest(r.opts, messages)
	if report := r.session.ReportRequest; report != nil {
		preview := req
		if r.verifyAt > 0 {
			// ChatRequest can prepend the model's system prompt.
			i := r.verifyAt + len(req.Messages) - len(messages)
			preview.Messages = slices.Delete(slices.Clone(req.Messages), i, i+1)
		}
		if err := report(ctx, preview); err != nil {
			return nil, err
		}
	}
	return &req, nil
}

// interject adds messages the user sent during the run, and reports whether there were any.
func (r *run) interject(answered bool) bool {
	if r.session.Interject == nil {
		return false
	}
	added := r.session.Interject(r.messages)
	if len(added) == 0 {
		return false
	}
	r.turnStart = len(r.messages)
	for _, msg := range added {
		r.messages = append(r.messages, sanitizeMessageForRun(msg))
	}
	// Work still under way is for the earlier messages too.
	if answered {
		r.opts.NewMessages = added
	} else {
		r.opts.NewMessages = append(slices.Clip(r.opts.NewMessages), added...)
	}
	// What's verified next is the work these ask for.
	r.toolRounds, r.verifyAt = 0, 0
	if answered {
		r.executedTools = 0
	}
	return true
}

func (r *run) runModelStep(ctx context.Context) error {
	if r.toolRounds > 0 {
		r.interject(false)
	}
	opts := r.opts
	meta := newEventMetadata(r.runID, opts)
	req, err := r.modelRequest(ctx)
	if err != nil {
		return err
	}
	var latest api.ChatResponse
	assistant, pendingToolCalls, canceled, err := r.chatRound(ctx, meta, req, &latest)
	if err != nil {
		var statusErr api.StatusError
		switch {
		case messageEmpty(assistant) && !r.recoveredContext && contextOverflow(err) && r.recoverContext(ctx, false):
			return nil
		case errors.As(err, &statusErr) && isToolCallParseError(statusErr) && r.consecutiveModelErrors < 2:
			r.consecutiveModelErrors++
			r.messages = append(r.messages, api.Message{
				Role:    "user",
				Content: fmt.Sprintf("Your previous response caused an error: %s\n\nPlease try again with a valid response.", statusErr.ErrorMessage),
			})
			return nil
		case messageEmpty(assistant) && isTransientModelError(err) && r.modelRetries < len(modelRetryDelays):
			// Retry only before any output has reached the UI.
			delay := modelRetryDelays[r.modelRetries]
			r.modelRetries++
			_ = r.session.emit(meta.event(&ModelRetry{Attempt: r.modelRetries, RetryDelayMs: delay.Milliseconds(), Error: err.Error()}))
			select {
			case <-time.After(delay):
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		r.session.emit(meta.event(&RunError{Error: err.Error()}))
		return err
	}
	r.consecutiveModelErrors = 0
	r.modelRetries = 0
	r.latest = latest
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
		r.messages = append(r.messages, skipped...)
		if skipErr != nil {
			r.session.emit(meta.event(&RunError{Error: skipErr.Error()}))
			return skipErr
		}
		r.finishCanceled()
		return nil
	}

	if r.session.DisableTools || opts.Format != "" {
		if r.toolRounds > 0 {
			return errors.New("model continued calling tools with tools disabled")
		}
		batch, skipErr := r.session.disabledToolCalls(ctx, r.runID, opts, r.budget, r.messages, pendingToolCalls)
		r.messages = append(r.messages, batch.messages...)
		if skipErr != nil {
			r.session.emit(meta.event(&RunError{Error: skipErr.Error()}))
			return skipErr
		}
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
		r.messages = append(r.messages, toolMessages...)
		if skipErr != nil {
			r.session.emit(meta.event(&RunError{Error: skipErr.Error()}))
			return skipErr
		}
		err := fmt.Errorf("tool round limit reached after %d rounds; send another message to continue", r.maxToolRounds)
		r.session.emit(meta.event(&RunError{Error: err.Error()}))
		r.finishError(err)
		return nil
	}

	r.phase = runPhaseTools
	return nil
}

func (r *run) runToolStep(ctx context.Context) error {
	batch, err := r.session.executeToolCalls(ctx, r.runID, r.opts, r.budget, r.messages, r.pendingToolCalls, r.deniedTools)
	r.messages = append(r.messages, batch.messages...)
	r.executedTools += batch.executed
	if err != nil {
		r.session.emit(newEventMetadata(r.runID, r.opts).event(&RunError{Error: err.Error()}))
		return err
	}

	r.toolBatch = &batch
	r.phase = runPhaseCompact
	return nil
}

func (r *run) runCompactionStep(ctx context.Context) error {
	opts := r.opts
	meta := newEventMetadata(r.runID, opts)
	var err error

	var compactedMessages []api.Message
	var compacted bool
	if r.toolBatch != nil && len(r.toolBatch.overflows) > 0 {
		compactedMessages, compacted, r.compactionSkipNotified, err = r.session.compactForToolOutputOverflow(ctx, r.runID, opts, r.budget, r.messages, r.latest, r.assistant, r.toolBatch.messages, r.toolBatch.overflows, r.compactionSkipNotified)
	} else {
		compactedMessages, compacted, r.compactionSkipNotified, err = r.session.maybeCompact(ctx, r.runID, opts, r.budget, r.messages, r.latest, r.compactionSkipNotified)
	}
	r.messages = compactedMessages
	if compacted && r.verifyAt > 0 {
		r.verifyAt = len(r.messages)
	}
	if err != nil {
		r.session.emit(meta.event(&RunError{Error: err.Error()}))
		r.finishError(err)
		return nil
	}

	if r.toolBatch == nil {
		if r.canceled {
			r.finishCanceled()
			return nil
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if r.interject(true) {
			r.assistant = api.Message{}
			r.phase = runPhaseModel
			return nil
		}
		if r.shouldVerify() {
			r.verifyAt = len(r.messages)
			r.phase = runPhaseModel
			return r.session.emit(meta.event(&VerificationStarted{}))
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

func (r *run) shouldVerify() bool {
	if !r.opts.AutoVerify || r.verifyAt > 0 || r.executedTools < autoVerifyMinCalls || len(r.deniedTools) != 0 {
		return false
	}
	if len(r.messages) == 0 || !completedResponse(r.latest) || strings.TrimSpace(r.assistant.Content) == "" {
		return false
	}
	if r.maxToolRounds >= 0 && r.toolRounds >= r.maxToolRounds {
		return false
	}
	window := r.budget.ContextWindow()
	return window == 0 || r.budget.Estimate(r.withVerificationReminder(len(r.messages)))+promptReserveTokens < window
}

func (r *run) finishRun(ctx context.Context) (*RunResult, error) {
	result := &RunResult{Status: r.finish.status, Messages: r.messages, Latest: r.latest, WorkingDir: r.session.WorkingDir}
	if r.finish.status != "" {
		event := newEventMetadata(r.runID, r.opts).event(&RunFinished{Status: r.finish.status})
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

// ChatRequest builds conversational requests and the TUI's idle preview.
func (s *Session) ChatRequest(opts RunOptions, messages []api.Message) api.ChatRequest {
	var tools api.Tools
	if !s.DisableTools && opts.Format == "" {
		tools = s.availableTools()
	}
	req := buildChatRequest(opts, messages, tools)
	if !s.SupportsImages {
		// Leave history intact for saves and for switching back to a vision model.
		for i, msg := range req.Messages {
			if len(msg.Images) > 0 {
				req.Messages[i].Images = nil
				req.Messages[i].Content = strings.TrimSpace(msg.Content + "\n[Attachments omitted for this text-only model.]")
			}
		}
	}
	if s.DisableTools {
		// Text-only templates may discard tool messages. Rewrite only the
		// request copy so switching back preserves the original exchange.
		req.Messages = textCompactionSummaries(req.Messages)
	}
	if len(tools) > 0 && s.Compactor != nil && !modelref.HasExplicitCloudSource(opts.Model) {
		reject := false
		req.Truncate = &reject
		req.Shift = &reject
		budget := s.PromptBudget(opts)
		if size := budget.ContextWindow(); size > 0 && size <= 32768 && !hasExplicitOutputLimit(opts.Options) {
			remaining := size - budget.Estimate(messages) - promptReserveTokens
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

func completedResponse(resp api.ChatResponse) bool {
	return resp.Done && (resp.DoneReason == "" || resp.DoneReason == "stop")
}

func (r *run) chatRound(ctx context.Context, meta EventMetadata, req *api.ChatRequest, latest *api.ChatResponse) (api.Message, []api.ToolCall, bool, error) {
	s := r.session
	possibleAck := r.verifyAt > 0
	assistant := api.Message{Role: "assistant"}
	var thinking, content strings.Builder
	var pendingToolCalls []api.ToolCall
	started := time.Now()
	var firstToken time.Duration

	err := s.Client.Chat(ctx, req, func(response api.ChatResponse) error {
		if !r.firstTokenCaptured && !started.IsZero() {
			firstToken = time.Since(started)
			started = time.Time{}
		}

		if response.Message.Role != "" {
			assistant.Role = response.Message.Role
		}

		if messageEmpty(response.Message) {
			*latest = response
			return nil
		}

		if response.Message.Thinking != "" {
			thinking.WriteString(response.Message.Thinking)
			if err := s.emit(meta.event(&ThinkingDelta{Thinking: response.Message.Thinking})); err != nil {
				return err
			}
		}

		if response.Message.Content != "" || len(response.Message.ToolCalls) > 0 {
			text := response.Message.Content
			content.WriteString(text)
			// Hold only a possible acknowledgement. Stream corrections immediately.
			if possibleAck {
				text = content.String()
				possibleAck = len(response.Message.ToolCalls) == 0 && len(text) <= len(verificationAck)+8 &&
					strings.HasPrefix(verificationAck, strings.TrimSpace(text))
			}
			if !possibleAck && text != "" {
				if err := s.emit(meta.event(&MessageDelta{Content: text})); err != nil {
					return err
				}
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
			if err := s.emit(meta.event(&ToolCallDetected{ToolCalls: response.Message.ToolCalls})); err != nil {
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
			if possibleAck {
				assistant = api.Message{}
			}
			return assistant, pendingToolCalls, true, nil
		}
		return assistant, pendingToolCalls, false, err
	}

	if possibleAck && content.Len() > 0 {
		if completedResponse(*latest) && ctx.Err() == nil && strings.TrimSpace(assistant.Content) == verificationAck {
			assistant = api.Message{}
			if err := s.emit(meta.event(&VerificationComplete{})); err != nil {
				return assistant, nil, false, err
			}
		} else if err := s.emit(meta.event(&MessageDelta{Content: assistant.Content})); err != nil {
			return assistant, nil, false, err
		}
	}

	if !r.firstTokenCaptured {
		r.firstToken = firstToken
		r.firstTokenCaptured = true
	}
	if metrics := latest.Metrics; hasUsageMetrics(metrics) {
		event := &MetricsEvent{Metrics: &metrics}
		if r.firstToken != 0 {
			event.FirstToken = r.firstToken
			r.firstToken = 0
		}
		_ = s.emit(meta.event(event))
	}

	return assistant, pendingToolCalls, false, nil
}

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
		Model:    opts.Model,
		Messages: requestMessages,
		Format:   json.RawMessage(format),
		Options:  opts.Options,
		Think:    opts.Think,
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
