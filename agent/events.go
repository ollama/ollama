package agent

import (
	"context"
	"errors"
	"time"

	"github.com/ollama/ollama/api"
)

type EventType string

const (
	EventMessageDelta         EventType = "message_delta"
	EventThinkingDelta        EventType = "thinking_delta"
	EventToolCallDetected     EventType = "tool_call_detected"
	EventToolOutput           EventType = "tool_output"
	EventToolStarted          EventType = "tool_started"
	EventToolFinished         EventType = "tool_finished"
	EventCompactionStarted    EventType = "compaction_started"
	EventCompactionProgress   EventType = "compaction_progress"
	EventCompacted            EventType = "compacted"
	EventCompactionSkipped    EventType = "compaction_skipped"
	EventVerificationStarted  EventType = "verification_started"
	EventVerificationComplete EventType = "verification_complete"
	EventRunFinished          EventType = "run_finished"
	EventError                EventType = "error"
	// EventMetrics reports token usage for a completed model round when available.
	EventMetrics          EventType = "metrics"
	EventApprovalReviewed EventType = "approval_reviewed"
	// Attempt counts retries within the current model step.
	EventModelRetry EventType = "model_retry"
)

type ToolStatus string

const (
	ToolStatusRunning  ToolStatus = "running"
	ToolStatusDone     ToolStatus = "done"
	ToolStatusFailed   ToolStatus = "failed"
	ToolStatusDenied   ToolStatus = "denied"
	ToolStatusDisabled ToolStatus = "disabled"
	ToolStatusSkipped  ToolStatus = "skipped"
)

type RunStatus string

const (
	RunStatusDone     RunStatus = "done"
	RunStatusDenied   RunStatus = "denied"
	RunStatusCanceled RunStatus = "canceled"
)

type CompactionTrigger string

const (
	CompactionTriggerForce      CompactionTrigger = "force"
	CompactionTriggerPromptEval CompactionTrigger = "prompt_eval"
	CompactionTriggerEstimate   CompactionTrigger = "estimate"
	CompactionTriggerToolOutput CompactionTrigger = "tool_output"
	CompactionTriggerError      CompactionTrigger = "error"
	CompactionTriggerDue        CompactionTrigger = "due"
)

type ReviewDecision struct {
	Model     string        `json:"model,omitempty"`
	Outcome   string        `json:"outcome"` // allow | deny
	Risk      string        `json:"risk"`    // low | medium | high | critical
	Rationale string        `json:"rationale,omitempty"`
	Duration  time.Duration `json:"durationMs,omitempty"`
	Calls     int           `json:"calls,omitempty"`
}

type Event struct {
	EventMetadata
	Payload EventPayload
}

type EventMetadata struct {
	RunID  string `json:"runId,omitempty"`
	ChatID string `json:"chatId,omitempty"`
	Model  string `json:"model,omitempty"`
}

// EventPayload is the closed set of messages emitted by a session.
type EventPayload interface{ eventType() EventType }

func (e Event) Type() EventType {
	if e.Payload == nil {
		return ""
	}
	return e.Payload.eventType()
}

type MessageDelta struct {
	Content string `json:"content,omitempty"`
}

type ThinkingDelta struct {
	Thinking string `json:"thinking,omitempty"`
}

type ToolCallDetected struct {
	ToolCalls []api.ToolCall `json:"toolCalls,omitempty"`
}

type ToolOutput struct {
	ToolCallID string `json:"toolCallId,omitempty"`
	ToolName   string `json:"toolName,omitempty"`
	Content    string `json:"content,omitempty"`
}

type ToolStarted struct {
	ToolCallID string         `json:"toolCallId,omitempty"`
	ToolName   string         `json:"toolName,omitempty"`
	WorkingDir string         `json:"workingDir,omitempty"`
	Args       map[string]any `json:"args,omitempty"`
	ToolStatus ToolStatus     `json:"toolStatus,omitempty"`
}

type ToolFinished struct {
	ToolCallID string         `json:"toolCallId,omitempty"`
	ToolName   string         `json:"toolName,omitempty"`
	WorkingDir string         `json:"workingDir,omitempty"`
	Args       map[string]any `json:"args,omitempty"`
	ToolStatus ToolStatus     `json:"toolStatus,omitempty"`
	Content    string         `json:"content,omitempty"`
	Error      string         `json:"error,omitempty"`
}

type CompactionStarted struct {
	CompactionTrigger CompactionTrigger `json:"compactionTrigger,omitempty"`
}

type CompactionProgress struct {
	Tokens int `json:"tokens,omitempty"`
}

type Compacted struct {
	CompactionStats
	CompactionTrigger CompactionTrigger `json:"compactionTrigger,omitempty"`
	Messages          []api.Message     `json:"messages,omitempty"`
	Content           string            `json:"content,omitempty"`
}

type CompactionSkipped struct {
	CompactionTrigger CompactionTrigger `json:"compactionTrigger,omitempty"`
	Content           string            `json:"content,omitempty"`
}

type (
	VerificationStarted  struct{}
	VerificationComplete struct{}
)

type RunFinished struct {
	Status RunStatus `json:"status,omitempty"`
}

type RunError struct {
	Error string `json:"error,omitempty"`
}

type MetricsEvent struct {
	Metrics *api.Metrics `json:"metrics,omitempty"`
	// FirstToken is how long the client waited from starting the first model
	// request to receiving its first streamed chunk. It is zero on later
	// model rounds of a reply, such as those after tool calls.
	FirstToken time.Duration `json:"firstToken,omitempty"`
}

type ApprovalReviewed struct {
	Review      *ReviewDecision `json:"review,omitempty"`
	ToolCallIDs []string        `json:"toolCallIds,omitempty"`
}

type ModelRetry struct {
	Attempt      int    `json:"attempt,omitempty"`
	RetryDelayMs int64  `json:"retryDelayMs,omitempty"`
	Error        string `json:"error,omitempty"`
}

func (*MessageDelta) eventType() EventType         { return EventMessageDelta }
func (*ThinkingDelta) eventType() EventType        { return EventThinkingDelta }
func (*ToolCallDetected) eventType() EventType     { return EventToolCallDetected }
func (*ToolOutput) eventType() EventType           { return EventToolOutput }
func (*ToolStarted) eventType() EventType          { return EventToolStarted }
func (*ToolFinished) eventType() EventType         { return EventToolFinished }
func (*CompactionStarted) eventType() EventType    { return EventCompactionStarted }
func (*CompactionProgress) eventType() EventType   { return EventCompactionProgress }
func (*Compacted) eventType() EventType            { return EventCompacted }
func (*CompactionSkipped) eventType() EventType    { return EventCompactionSkipped }
func (*VerificationStarted) eventType() EventType  { return EventVerificationStarted }
func (*VerificationComplete) eventType() EventType { return EventVerificationComplete }
func (*RunFinished) eventType() EventType          { return EventRunFinished }
func (*RunError) eventType() EventType             { return EventError }
func (*MetricsEvent) eventType() EventType         { return EventMetrics }
func (*ApprovalReviewed) eventType() EventType     { return EventApprovalReviewed }
func (*ModelRetry) eventType() EventType           { return EventModelRetry }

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

func newEventMetadata(runID string, opts RunOptions) EventMetadata {
	return EventMetadata{RunID: runID, ChatID: opts.ChatID, Model: opts.Model}
}

func (m EventMetadata) event(payload EventPayload) Event {
	return Event{EventMetadata: m, Payload: payload}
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
