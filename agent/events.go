package agent

import (
	"context"
	"errors"
	"time"

	"github.com/ollama/ollama/api"
)

type EventType string

const (
	EventMessageDelta       EventType = "message_delta"
	EventThinkingDelta      EventType = "thinking_delta"
	EventToolCallDetected   EventType = "tool_call_detected"
	EventToolOutput         EventType = "tool_output"
	EventToolStarted        EventType = "tool_started"
	EventToolFinished       EventType = "tool_finished"
	EventCompactionStarted  EventType = "compaction_started"
	EventCompactionProgress EventType = "compaction_progress"
	EventCompacted          EventType = "compacted"
	EventCompactionSkipped  EventType = "compaction_skipped"
	EventRunFinished        EventType = "run_finished"
	EventError              EventType = "error"
	// EventMetrics is emitted after each completed Ollama chat POST (one
	// per tool-loop round) with that round's final streaming chunk usage:
	// input tokens evaluated, output tokens generated, and — when the
	// server reports it — how many input tokens were served from the KV
	// cache. UIs use it to keep I/O and cache-hit readouts current.
	EventMetrics EventType = "metrics"
	// EventApprovalReviewed is emitted when auto mode's review model graded
	// a batch of tool calls (allowed or denied). It carries the decision on
	// the Review field.
	EventApprovalReviewed EventType = "approval_reviewed"
	// EventModelRetry is emitted before a model request that failed
	// transiently is resent. Attempt counts retries within the model step,
	// RetryDelayMs is the wait before the resend, and Error is the failure.
	EventModelRetry EventType = "model_retry"
)

// ToolStatus is the typed lifecycle state for a tool call, carried on
// Event.ToolStatus for tool events.
type ToolStatus string

const (
	ToolStatusRunning  ToolStatus = "running"
	ToolStatusDone     ToolStatus = "done"
	ToolStatusFailed   ToolStatus = "failed"
	ToolStatusDenied   ToolStatus = "denied"
	ToolStatusDisabled ToolStatus = "disabled"
	ToolStatusSkipped  ToolStatus = "skipped"
)

// RunStatus is the typed terminal outcome of a run, carried on Event.Status for
// run_finished events.
type RunStatus string

const (
	RunStatusDone     RunStatus = "done"
	RunStatusDenied   RunStatus = "denied"
	RunStatusCanceled RunStatus = "canceled"
)

// CompactionTrigger is the typed reason a compaction ran or was attempted,
// carried on Event.CompactionTrigger for compaction events.
type CompactionTrigger string

const (
	CompactionTriggerForce      CompactionTrigger = "force"
	CompactionTriggerPromptEval CompactionTrigger = "prompt_eval"
	CompactionTriggerEstimate   CompactionTrigger = "estimate"
	CompactionTriggerToolOutput CompactionTrigger = "tool_output"
	CompactionTriggerError      CompactionTrigger = "error"
	CompactionTriggerDue        CompactionTrigger = "due"
)

// ReviewDecision is the auto-review model's verdict on a batch of tool
// calls, surfaced to UIs via approval_reviewed events.
type ReviewDecision struct {
	Model     string        `json:"model,omitempty"`
	Outcome   string        `json:"outcome"` // allow | deny
	Risk      string        `json:"risk"`    // low | medium | high | critical
	Rationale string        `json:"rationale,omitempty"`
	Duration  time.Duration `json:"durationMs,omitempty"`
	Calls     int           `json:"calls,omitempty"`
}

type Event struct {
	Type              EventType         `json:"type"`
	RunID             string            `json:"runId,omitempty"`
	ChatID            string            `json:"chatId,omitempty"`
	Model             string            `json:"model,omitempty"`
	Status            RunStatus         `json:"status,omitempty"`
	ToolStatus        ToolStatus        `json:"toolStatus,omitempty"`
	CompactionTrigger CompactionTrigger `json:"compactionTrigger,omitempty"`
	ToolCallID        string            `json:"toolCallId,omitempty"`
	ToolName          string            `json:"toolName,omitempty"`
	WorkingDir        string            `json:"workingDir,omitempty"`
	Content           string            `json:"content,omitempty"`
	Thinking          string            `json:"thinking,omitempty"`
	ToolCalls         []api.ToolCall    `json:"toolCalls,omitempty"`
	Messages          []api.Message     `json:"messages,omitempty"`
	Args              map[string]any    `json:"args,omitempty"`
	Tokens            int               `json:"tokens,omitempty"`
	// Metrics carries the completed chat POST's usage; set on metrics
	// events only. PromptEvalCachedCount is nil when the server does not
	// report cached tokens.
	Metrics *api.Metrics `json:"metrics,omitempty"`
	Error   string       `json:"error,omitempty"`
	// Review carries the auto-review verdict on approval_reviewed events.
	Review *ReviewDecision `json:"review,omitempty"`
	// Attempt and RetryDelayMs are set on model_retry events.
	Attempt      int   `json:"attempt,omitempty"`
	RetryDelayMs int64 `json:"retryDelayMs,omitempty"`
}

type EventSink interface {
	Emit(Event) error
}

type EventSinkFunc func(Event) error

func (fn EventSinkFunc) Emit(event Event) error {
	if fn == nil {
		return nil
	}
	return fn(event)
}

// eventMetadata carries the run identification fields shared by all events.
type eventMetadata struct {
	runID  string
	chatID string
	model  string
}

func newEventMetadata(runID string, opts RunOptions) eventMetadata {
	return eventMetadata{runID: runID, chatID: opts.ChatID, model: opts.Model}
}

func newMessageDelta(m eventMetadata, content string) Event {
	return Event{Type: EventMessageDelta, RunID: m.runID, ChatID: m.chatID, Model: m.model, Content: content}
}

func newThinkingDelta(m eventMetadata, thinking string) Event {
	return Event{Type: EventThinkingDelta, RunID: m.runID, ChatID: m.chatID, Model: m.model, Thinking: thinking}
}

func newApprovalReviewed(m eventMetadata, review *ReviewDecision) Event {
	return Event{Type: EventApprovalReviewed, RunID: m.runID, ChatID: m.chatID, Model: m.model, Review: review}
}

func newToolCallDetected(m eventMetadata, calls []api.ToolCall) Event {
	return Event{Type: EventToolCallDetected, RunID: m.runID, ChatID: m.chatID, Model: m.model, ToolCalls: calls}
}

func newToolStarted(m eventMetadata, callID, toolName, workingDir string, args map[string]any) Event {
	return Event{Type: EventToolStarted, RunID: m.runID, ChatID: m.chatID, Model: m.model, ToolStatus: ToolStatusRunning, ToolCallID: callID, ToolName: toolName, WorkingDir: workingDir, Args: args}
}

func newToolFinished(m eventMetadata, status ToolStatus, callID, toolName, workingDir string, args map[string]any, content, errMsg string) Event {
	ev := Event{Type: EventToolFinished, RunID: m.runID, ChatID: m.chatID, Model: m.model, ToolStatus: status, ToolCallID: callID, ToolName: toolName, WorkingDir: workingDir, Args: args, Content: content}
	if errMsg != "" {
		ev.Error = errMsg
	}
	return ev
}

func newRunFinished(m eventMetadata, status RunStatus) Event {
	return Event{Type: EventRunFinished, RunID: m.runID, ChatID: m.chatID, Model: m.model, Status: status}
}

// newMetricsEvent carries a completed chat round's usage metrics. It copies
// the metrics so later stream responses cannot mutate the emitted event.
func newMetricsEvent(m eventMetadata, metrics *api.Metrics) Event {
	var copy api.Metrics
	if metrics != nil {
		copy = *metrics
	}
	return Event{Type: EventMetrics, RunID: m.runID, ChatID: m.chatID, Model: m.model, Metrics: &copy}
}

func newModelRetry(m eventMetadata, attempt int, delay time.Duration, errMsg string) Event {
	return Event{Type: EventModelRetry, RunID: m.runID, ChatID: m.chatID, Model: m.model, Attempt: attempt, RetryDelayMs: delay.Milliseconds(), Error: errMsg}
}

func newErrorEvent(m eventMetadata, errMsg string) Event {
	return Event{Type: EventError, RunID: m.runID, ChatID: m.chatID, Model: m.model, Error: errMsg}
}

func newCompactionProgress(m eventMetadata, tokens int) Event {
	return Event{Type: EventCompactionProgress, RunID: m.runID, ChatID: m.chatID, Model: m.model, Tokens: tokens}
}

func newCompactionStarted(m eventMetadata, trigger CompactionTrigger) Event {
	return Event{Type: EventCompactionStarted, RunID: m.runID, ChatID: m.chatID, Model: m.model, CompactionTrigger: trigger}
}

func newCompactionSkipped(m eventMetadata, trigger CompactionTrigger, content string) Event {
	return Event{Type: EventCompactionSkipped, RunID: m.runID, ChatID: m.chatID, Model: m.model, CompactionTrigger: trigger, Content: content}
}

func newCompacted(m eventMetadata, messages []api.Message, trigger CompactionTrigger, content string) Event {
	return Event{Type: EventCompacted, RunID: m.runID, ChatID: m.chatID, Model: m.model, CompactionTrigger: trigger, Content: content, Messages: messages}
}

func (s *Session) emit(event Event) error {
	if s == nil {
		return nil
	}
	var errs []error
	for _, sink := range s.EventSinks {
		if sink == nil {
			continue
		}
		if err := sink.Emit(event); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (s *Session) emitIgnoringCanceled(ctx context.Context, event Event) error {
	err := s.emit(event)
	if err != nil && ctx != nil && ctx.Err() != nil {
		//nolint:nilerr // Event sinks may close during cancellation; cancellation is not a user-facing emit failure.
		return nil
	}
	return err
}
