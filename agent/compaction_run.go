package agent

import (
	"context"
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
	if err != nil {
		if result.Due && !skipNotified {
			if trigger == "" {
				trigger = CompactionTriggerError
			}
			s.emitCompactionSkipped(runID, opts, trigger, result.Reason)
			skipNotified = true
		}
		return messages, false, skipNotified, nil
	}
	if !result.Compacted {
		if result.Due && !skipNotified {
			if trigger == "" {
				trigger = CompactionTriggerDue
			}
			s.emitCompactionSkipped(runID, opts, trigger, result.Reason)
			skipNotified = true
		}
		return messages, false, skipNotified, nil
	}
	s.emitCompacted(runID, opts, result.Messages, trigger, result.Summary)
	if err := s.checkPostCompactionPromptBudget(budget, opts, result.Messages); err != nil {
		return result.Messages, true, skipNotified, err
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
	if err != nil {
		if result.Due && !skipNotified {
			s.emitCompactionSkipped(runID, opts, CompactionTriggerToolOutput, result.Reason)
			skipNotified = true
		}
		return messages, false, skipNotified, nil
	}
	if !result.Compacted {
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

	s.emitCompacted(runID, opts, compacted, CompactionTriggerToolOutput, result.Summary)
	if err := s.checkPostCompactionPromptBudget(budget, opts, compacted); err != nil {
		return compacted, true, skipNotified, err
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

func (s *Session) emitCompacted(runID string, opts RunOptions, messages []api.Message, trigger CompactionTrigger, summary string) {
	_ = s.emit(newEventMetadata(runID, opts).event(&Compacted{Messages: messages, CompactionTrigger: trigger, Content: summary}))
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

// summarizeHistory compacts completed history separately so a new request
// always reaches the model verbatim, even when switching to a smaller model.
func (s *Session) summarizeHistory(ctx context.Context, id string, opts RunOptions, budget PromptBudget, history []api.Message) ([]api.Message, bool) {
	if s.Compactor == nil || len(history) == 0 {
		return history, false
	}
	req := s.compactionRequest(id, opts, budget, history, api.ChatResponse{})
	keep := 0
	req.KeepUserTurns = &keep
	req.ContinueTask = false
	req.Force = true
	s.emitCompactionStarted(id, opts, CompactionTriggerForce)
	result, err := s.Compactor.MaybeCompact(ctx, req)
	if err != nil || !result.Compacted {
		s.emitCompactionSkipped(id, opts, CompactionTriggerForce, result.Reason)
		return history, false
	}
	s.emitCompacted(id, opts, result.Messages, CompactionTriggerForce, result.Summary)
	return result.Messages, true
}

func (r *run) recoverContext(ctx context.Context, partial bool) bool {
	r.recoveredContext = true
	n := len(r.messages)
	if !partial && r.toolRounds == 0 {
		n -= len(r.opts.NewMessages)
	}
	if n <= 0 {
		return false
	}
	summary, ok := r.session.summarizeHistory(ctx, r.runID, r.opts, r.budget, r.messages[:n])
	if !ok {
		return false
	}
	if n < len(r.messages) {
		summary = append(summary, r.messages[n:]...)
	} else {
		task := latestUserMessageContent(r.opts.NewMessages)
		instruction := "Continue the current task from the summary. Do not repeat completed actions."
		if partial {
			instruction += " Continue from the last response without repeating text."
		}
		summary = append(summary, api.Message{Role: "user", Content: task + "\n" + instruction})
	}
	if r.budget.ContextWindow() > 0 && r.budget.Estimate(summary) >= r.budget.ContextWindow() {
		return false
	}
	r.messages = summary
	r.latest = api.ChatResponse{}
	return true
}
