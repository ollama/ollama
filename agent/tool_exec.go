package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/ollama/ollama/api"
	"strings"
)

const (
	toolSkippedCanceled    = "Tool execution skipped because the run was canceled."
	toolSkippedBatchDenied = "Tool execution skipped because another tool call in this batch was denied."
)

// toolCallPlan is one tool call resolved against the registry.
type toolCallPlan struct {
	call     api.ToolCall
	tool     Tool // nil when the model named an unknown tool
	toolName string
	args     map[string]any
	// workingDir is where the call runs: the session directory when its
	// batch started.
	workingDir string
}

func (s *Session) planToolCall(call api.ToolCall, workingDir string) toolCallPlan {
	plan := toolCallPlan{
		call:       call,
		toolName:   call.Function.Name,
		args:       call.Function.Arguments.ToMap(),
		workingDir: workingDir,
	}
	if tool, ok := s.Tools.Get(plan.toolName); ok {
		plan.tool = tool
	}
	return plan
}

type toolSettlement struct {
	status ToolStatus
	// content is the model-facing result before it is fitted to the budget.
	content string
	errMsg  string
	images  []api.ImageData
}

func toolDone(result ToolResult) toolSettlement {
	return toolSettlement{status: ToolStatusDone, content: result.Content, images: result.Images}
}

func toolFailed(err error) toolSettlement {
	return toolSettlement{status: ToolStatusFailed, content: fmt.Sprintf("Error: %v", err), errMsg: err.Error()}
}

func toolUnknown(name string) toolSettlement {
	return toolFailed(fmt.Errorf("unknown tool: %s", name))
}

func toolDenied(reason string) toolSettlement {
	return toolSettlement{status: ToolStatusDenied, content: reason, errMsg: reason}
}

func toolSkipped(reason string) toolSettlement {
	return toolSettlement{status: ToolStatusSkipped, content: reason, errMsg: reason}
}

func toolDisabled() toolSettlement {
	return toolSettlement{status: ToolStatusDisabled, content: toolExecutionDisabledMessage, errMsg: toolExecutionDisabledMessage}
}

// toolBatch settles one batch of tool calls into tool result messages,
// keeping a running token estimate so each result is fitted against the
// history plus the results already settled.
type toolBatch struct {
	session    *Session
	ctx        context.Context
	runID      string
	meta       eventMetadata
	budget     PromptBudget
	baseTokens int
	result     toolBatchResult
}

func (s *Session) newToolBatch(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message) *toolBatch {
	return &toolBatch{
		session:    s,
		ctx:        ctx,
		runID:      runID,
		meta:       newEventMetadata(runID, opts),
		budget:     budget,
		baseTokens: budget.Estimate(messages),
	}
}

// settle records a call's outcome and appends its fitted result message.
func (b *toolBatch) settle(plan toolCallPlan, out toolSettlement) error {
	msg := b.budget.FitToolResult(plan.toolName, plan.call.ID, out.content, b.baseTokens, CeilingThreshold)
	msg.Images = out.images
	if err := b.session.emitIgnoringCanceled(b.ctx, newToolFinished(b.meta, out.status, plan.call.ID, plan.toolName, plan.workingDir, plan.args, msg.Content, out.errMsg)); err != nil {
		return err
	}
	b.result.messages = append(b.result.messages, msg)
	b.baseTokens += estimateMessagesTokens([]api.Message{msg})
	if toolOutputFullyOmitted(msg.Content) {
		b.result.overflows = append(b.result.overflows, toolOutputOverflow{toolName: plan.toolName, toolCallID: plan.call.ID, content: out.content})
	}
	return nil
}

func (b *toolBatch) cancel(plans []toolCallPlan) (toolBatchResult, error) {
	for _, plan := range plans {
		if err := b.settle(plan, toolSkipped(toolSkippedCanceled)); err != nil {
			return toolBatchResult{}, err
		}
	}
	b.result.stop = toolExecutionCanceled
	return b.result, nil
}

func (s *Session) executeToolCalls(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, calls []api.ToolCall, denied map[string]string) (toolBatchResult, error) {
	b := s.newToolBatch(ctx, runID, opts, budget, messages)
	workingDir := s.currentWorkingDir()
	plans := make([]toolCallPlan, 0, len(calls))
	prompted := make([]bool, 0, len(calls))
	approvalReq := ApprovalRequest{RunID: runID, WorkingDir: workingDir, Task: latestUserMessageContent(opts.NewMessages)}
	if approvalReq.Task == "" {
		approvalReq.Task = latestUserMessageContent(messages)
	}
	for _, call := range calls {
		plan := s.planToolCall(call, workingDir)
		plans = append(plans, plan)
		_, wasDenied := denied[toolArgsKey(plan.toolName, plan.args)]
		// Calls already refused this run get the refusal back below
		// without another prompt.
		ask := !wasDenied && plan.tool != nil && s.needsApproval(plan.tool, plan.toolName, plan.args, workingDir)
		prompted = append(prompted, ask)
		if ask {
			approvalReq.AddToolCall(call.ID, plan.toolName, toolApprovalScope(plan.tool, plan.toolName, plan.args, workingDir), plan.args)
		}
	}

	if len(approvalReq.Calls) > 0 {
		approval, err := s.authorizeToolCalls(ctx, approvalReq)
		if err != nil {
			if ctx.Err() != nil {
				return b.cancel(plans)
			}
			return toolBatchResult{}, err
		}
		if approval.Review != nil {
			if err := s.emit(newApprovalReviewed(b.meta, approval.Review)); err != nil {
				return toolBatchResult{}, err
			}
		}
		if !approval.Allow {
			return b.deny(plans, prompted, approval, denied)
		}
	}

	for i, plan := range plans {
		if ctx.Err() != nil {
			return b.cancel(plans[i:])
		}
		if err := b.execute(plan, denied); err != nil {
			return toolBatchResult{}, err
		}
	}
	if ctx.Err() != nil {
		b.result.stop = toolExecutionCanceled
	}
	return b.result, nil
}

// deny settles a batch whose approval was refused. The calls the human saw
// are denied; the rest of the batch is skipped, since running part of a
// batch the model planned as a unit is not what anyone approved.
func (b *toolBatch) deny(plans []toolCallPlan, prompted []bool, approval Approval, denied map[string]string) (toolBatchResult, error) {
	content := deniedToolContent(approval.Reason, approval.Continue)
	if approval.Continue && denied != nil {
		// A continuing deny refuses the calls the human saw for the rest of
		// the run, so a model that retries them gets the refusal back
		// instead of re-prompting.
		for i, plan := range plans {
			if prompted[i] {
				denied[toolArgsKey(plan.toolName, plan.args)] = content
			}
		}
	}
	for i, plan := range plans {
		out := toolSkipped(toolSkippedBatchDenied)
		if prompted[i] {
			out = toolDenied(content)
		} else if reason, ok := denied[toolArgsKey(plan.toolName, plan.args)]; ok {
			out = toolDenied(reason)
		}
		if err := b.settle(plan, out); err != nil {
			return toolBatchResult{}, err
		}
	}
	if !approval.Continue {
		b.result.stop = toolExecutionDenied
	}
	return b.result, nil
}

// execute runs one approved call, or hands back a refusal for calls denied
// earlier in the run.
func (b *toolBatch) execute(plan toolCallPlan, denied map[string]string) error {
	s := b.session
	if plan.tool == nil {
		return b.settle(plan, toolUnknown(plan.toolName))
	}
	key := toolArgsKey(plan.toolName, plan.args)
	if reason, ok := denied[key]; ok {
		return b.settle(plan, toolDenied(reason))
	}
	if err := s.emit(newToolStarted(b.meta, plan.call.ID, plan.toolName, plan.workingDir, plan.args)); err != nil {
		return err
	}
	result, err := s.Tools.Execute(b.ctx, ToolContext{Output: func(chunk string) {
		_ = s.emit(Event{Type: EventToolOutput, RunID: b.runID, Model: b.meta.model, ToolCallID: plan.call.ID, ToolName: plan.toolName, Content: chunk})
	}, WorkingDir: plan.workingDir, SupportsImages: s.SupportsImages, ToolCallID: plan.call.ID}, plan.call)
	if err != nil {
		return b.settle(plan, toolFailed(err))
	}
	s.applyToolWorkingDir(result.WorkingDir)
	return b.settle(plan, toolDone(result))
}

func (s *Session) disabledToolCalls(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, calls []api.ToolCall) (toolBatchResult, error) {
	b := s.newToolBatch(ctx, runID, opts, budget, messages)
	workingDir := s.currentWorkingDir()
	for _, call := range calls {
		if err := b.settle(s.planToolCall(call, workingDir), toolDisabled()); err != nil {
			return toolBatchResult{}, err
		}
	}
	return b.result, nil
}

func (s *Session) skipToolCalls(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, calls []api.ToolCall, reason string) ([]api.Message, error) {
	b := s.newToolBatch(ctx, runID, opts, budget, messages)
	workingDir := s.currentWorkingDir()
	for _, call := range calls {
		if err := b.settle(s.planToolCall(call, workingDir), toolSkipped(reason)); err != nil {
			return nil, err
		}
	}
	return b.result.messages, nil
}

func deniedToolContent(reason string, continuing bool) string {
	reason = strings.TrimSpace(reason)
	if reason == "" {
		reason = "Tool execution denied."
	}
	if !continuing {
		return reason
	}
	return reason + " The tool did not run. Do not retry this call; choose another approach or ask the user how to proceed."
}

func toolArgsKey(name string, args map[string]any) string {
	data, _ := json.Marshal(args)
	return name + "\x00" + string(data)
}
