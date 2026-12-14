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
	if err := s.checkPostCompactionPromptBudget(budget, opts, result.Messages); err != nil {
		s.emitCompactionSkipped(runID, opts, trigger, err.Error())
		return messages, false, true, err
	}
	s.emitCompacted(runID, opts, result.Messages, trigger, result.Summary)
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

	if err := s.checkPostCompactionPromptBudget(budget, opts, compacted); err != nil {
		s.emitCompactionSkipped(runID, opts, CompactionTriggerToolOutput, err.Error())
		return messages, false, true, err
	}
	s.emitCompacted(runID, opts, compacted, CompactionTriggerToolOutput, result.Summary)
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
	next := append(result.Messages, turn...)
	if err := s.checkPostCompactionPromptBudget(r.budget, r.opts, next); err != nil {
		s.emitCompactionSkipped(r.runID, r.opts, CompactionTriggerForce, err.Error())
		return false
	}
	r.turnStart = len(result.Messages)
	r.messages = next
	s.emitCompacted(r.runID, r.opts, next, CompactionTriggerForce, result.Summary)
	return true
}

func (r *run) recoverContext(ctx context.Context, partial bool) bool {
	r.recoveredContext = true
	history := r.messages
	var turn []api.Message
	if !partial && r.toolRounds == 0 {
		history, turn = r.messages[:r.turnStart], r.messages[r.turnStart:]
	} else {
		task := latestUserMessageContent(r.opts.NewMessages)
		instruction := "Continue the current task from the summary. Do not repeat completed actions."
		if partial {
			instruction += " Continue from the last response without repeating text."
		}
		turn = []api.Message{{Role: "user", Content: task + "\n" + instruction}}
	}
	if !r.compactHistory(ctx, history, turn) {
		return false
	}
	r.latest = api.ChatResponse{}
	return true
}
