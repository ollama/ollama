package agent

import (
	"context"
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
)

func (s *Session) maybeCompact(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, latest api.ChatResponse, skipNotified bool) ([]api.Message, bool, bool, error) {
	if s.Compactor == nil {
		return messages, false, skipNotified, nil
	}
	req := s.compactionRequest(runID, opts, budget, messages, latest)
	trigger := s.autoCompactionTrigger(req)
	if trigger != "" {
		s.emitCompactionStarted(runID, opts, trigger)
	}
	result, err := s.Compactor.MaybeCompact(ctx, req)
	if err != nil || !result.Compacted {
		if result.Due && !skipNotified {
			if trigger == "" {
				trigger = CompactionTriggerDue
				if err != nil {
					trigger = CompactionTriggerError
				}
			}
			s.emitCompactionSkipped(runID, opts, trigger, result.Reason)
			skipNotified = true
		}
		return messages, false, skipNotified, nil
	}
	if err := s.emitCompacted(runID, opts, budget, trigger, result); err != nil {
		return messages, false, true, err
	}
	return result.Messages, true, skipNotified, nil
}

func (s *Session) compactForToolOutputOverflow(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, latest api.ChatResponse, assistant api.Message, toolMessages []api.Message, overflows []toolOutputOverflow, skipNotified bool) ([]api.Message, bool, bool, error) {
	if s.Compactor == nil {
		return messages, false, skipNotified, nil
	}

	keepUserTurns := 0
	req := s.compactionRequest(runID, opts, budget, messages, latest)
	req.Force = true
	req.KeepUserTurns = &keepUserTurns
	s.emitCompactionStarted(runID, opts, CompactionTriggerToolOutput)

	result, err := s.Compactor.MaybeCompact(ctx, req)
	if err != nil || !result.Compacted {
		if result.Due && !skipNotified {
			s.emitCompactionSkipped(runID, opts, CompactionTriggerToolOutput, result.Reason)
			skipNotified = true
		}
		return messages, false, skipNotified, nil
	}

	overflowByID := make(map[string]toolOutputOverflow, len(overflows))
	for _, overflow := range overflows {
		overflowByID[overflow.toolCallID] = overflow
	}

	compacted := append([]api.Message(nil), result.Messages...)
	if !messageEmpty(assistant) {
		compacted = append(compacted, assistant)
	}

	historyTokens := budget.Estimate(compacted)
	batchTokens := 0
	for _, msg := range toolMessages {
		content := msg.Content
		toolName := msg.ToolName
		if overflow, ok := overflowByID[msg.ToolCallID]; ok {
			content = overflow.content
			if overflow.toolName != "" {
				toolName = overflow.toolName
			}
		}
		refit := budget.FitToolResult(toolName, msg.ToolCallID, content, historyTokens+batchTokens, CeilingContextWindow)
		refit.Images = msg.Images
		compacted = append(compacted, refit)
		batchTokens += estimateMessagesTokens([]api.Message{refit})
	}

	result.Messages = compacted
	if err := s.emitCompacted(runID, opts, budget, CompactionTriggerToolOutput, result); err != nil {
		return messages, false, true, err
	}
	return compacted, true, skipNotified, nil
}

func (s *Session) compactionRequest(runID string, opts RunOptions, budget PromptBudget, messages []api.Message, latest api.ChatResponse) CompactionRequest {
	meta := newEventMetadata(runID, opts)
	return CompactionRequest{
		ChatID:       opts.ChatID,
		Model:        opts.Model,
		Messages:     messages,
		Latest:       latest,
		Options:      opts.Options,
		KeepAlive:    opts.KeepAlive,
		Think:        opts.Think,
		ContinueTask: true,
		Budget:       budget,
		Progress: func(progress CompactionProgress) {
			_ = s.emit(meta.event(&progress))
		},
	}
}

func (s *Session) emitCompactionStarted(runID string, opts RunOptions, trigger CompactionTrigger) {
	_ = s.emit(newEventMetadata(runID, opts).event(&CompactionStarted{CompactionTrigger: trigger}))
}

func (s *Session) emitCompactionSkipped(runID string, opts RunOptions, trigger CompactionTrigger, reason string) {
	_ = s.emit(newEventMetadata(runID, opts).event(&CompactionSkipped{CompactionTrigger: trigger, Content: CompactionSkippedMessage(reason)}))
}

func (s *Session) emitCompacted(runID string, opts RunOptions, budget PromptBudget, trigger CompactionTrigger, result CompactionResult) error {
	// Recovery can reattach the current turn or refit tools after summarization.
	result.AfterTokens = budget.Estimate(result.Messages)
	if window := budget.ContextWindow(); window > 0 && result.AfterTokens >= window {
		err := fmt.Errorf("history is still too large after compaction (~%d/%d tokens). Start a fresh request, reduce the system prompt or history, or use a model with a larger context", result.AfterTokens, window)
		s.emitCompactionSkipped(runID, opts, trigger, err.Error())
		return err
	}
	_ = s.emit(newEventMetadata(runID, opts).event(&Compacted{
		Messages: result.Messages, CompactionTrigger: trigger, Content: result.Summary, CompactionStats: result.CompactionStats,
	}))
	return nil
}

func (s *Session) autoCompactionTrigger(req CompactionRequest) CompactionTrigger {
	if s.Compactor == nil {
		return ""
	}
	trigger, should := s.Compactor.ShouldCompact(req)
	if should {
		return trigger
	}
	return ""
}

func CompactionSkippedMessage(reason string) string {
	reason = strings.TrimSpace(reason)
	if reason == "" {
		reason = "compaction could not run"
	}
	return reason
}

func hasExplicitOutputLimit(options map[string]any) bool {
	_, ok := options["num_predict"]
	return ok
}

func contextOverflow(err error) bool {
	text := strings.ToLower(err.Error())
	return strings.Contains(text, "context length") || strings.Contains(text, "context window") || strings.Contains(text, "input too long") || strings.Contains(text, "prompt too long")
}

// Only publish a summary after the full request, including the active turn, fits.
func (r *run) compactHistory(ctx context.Context, history, turn []api.Message) bool {
	s := r.session
	if s.Compactor == nil || len(history) == 0 {
		return false
	}
	req := s.compactionRequest(r.runID, r.opts, r.budget, history, api.ChatResponse{})
	keep := 0
	req.KeepUserTurns = &keep
	req.ContinueTask = false
	req.Force = true
	s.emitCompactionStarted(r.runID, r.opts, CompactionTriggerForce)
	result, err := s.Compactor.MaybeCompact(ctx, req)
	if err != nil || !result.Compacted {
		s.emitCompactionSkipped(r.runID, r.opts, CompactionTriggerForce, result.Reason)
		return false
	}
	turnStart := len(result.Messages)
	result.BeforeTokens = r.budget.Estimate(r.messages)
	result.Messages = append(result.Messages, turn...)
	if err := s.emitCompacted(r.runID, r.opts, r.budget, CompactionTriggerForce, result); err != nil {
		return false
	}
	r.turnStart = turnStart
	r.messages = result.Messages
	if r.verifyAt > 0 {
		r.verifyAt = len(r.messages)
	}
	return true
}

func (r *run) recoverContext(ctx context.Context, partial bool) bool {
	r.recoveredContext = true
	history := r.messages
	var turn []api.Message
	// Interject can advance turnStart while an earlier image is still part of the task.
	images := userImageCount(r.opts.NewMessages)
	if !partial && r.toolRounds == 0 && images == userImageCount(r.messages[r.turnStart:]) {
		history, turn = r.messages[:r.turnStart], r.messages[r.turnStart:]
	} else {
		instruction := "Continue the current task from the summary. Do not repeat completed actions."
		if partial {
			instruction += " Continue from the last response without repeating text."
		}
		if images == 0 {
			turn = []api.Message{{Role: "user", Content: taskContent(r.opts.NewMessages)}}
		} else {
			// The summary omits images. Keep each one with its original user message.
			for _, msg := range r.opts.NewMessages {
				if msg.Role == "user" {
					turn = append(turn, msg)
				}
			}
		}
		turn[len(turn)-1].Content += "\n" + instruction
	}
	if !r.compactHistory(ctx, history, turn) {
		return false
	}
	r.latest = api.ChatResponse{}
	return true
}

func userImageCount(messages []api.Message) int {
	var count int
	for _, msg := range messages {
		if msg.Role == "user" {
			count += len(msg.Images)
		}
	}
	return count
}
