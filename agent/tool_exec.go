package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
)

const (
	toolSkippedCanceled    = "Tool execution skipped because the run was canceled."
	toolSkippedBatchDenied = "Tool execution skipped because another tool call in this batch was denied."
)

type toolCallPlan struct {
	call     api.ToolCall
	tool     Tool // nil when the model named an unknown tool
	toolName string
	args     map[string]any
	// Snapshot the directory at the start of the batch.
	workingDir    string
	approvalScope string
	projectEdit   projectEditor
}

type projectEditor interface {
	IsProjectEdit(args map[string]any, workingDir string) bool
}

type userApprovalTool interface {
	RequiresUserApproval(scope string) bool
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

func toolFailed(err error, output string) toolSettlement {
	status := ToolStatusFailed
	if errors.Is(err, context.Canceled) {
		status = ToolStatusSkipped
	}
	// Keep the failure visible even when the output is truncated.
	content := "Error: " + err.Error()
	if output != "" {
		content += "\n\n" + output
	}
	return toolSettlement{status: status, content: content, errMsg: err.Error()}
}

func toolUnknown(name string) toolSettlement {
	return toolFailed(fmt.Errorf("unknown tool: %s", name), "")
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

// Count settled results against the space available to the rest of the batch.
type toolBatch struct {
	session    *Session
	meta       EventMetadata
	budget     PromptBudget
	baseTokens int
	result     toolBatchResult
}

func (s *Session) newToolBatch(runID string, opts RunOptions, budget PromptBudget, messages []api.Message) *toolBatch {
	return &toolBatch{
		session:    s,
		meta:       newEventMetadata(runID, opts),
		budget:     budget,
		baseTokens: budget.Estimate(messages),
	}
}

func (b *toolBatch) settle(ctx context.Context, plan toolCallPlan, out toolSettlement) error {
	msg := b.budget.FitToolResult(plan.toolName, plan.call.ID, out.content, b.baseTokens, CeilingThreshold)
	msg.Images = out.images
	// A sink failure cannot undo the tool result. Keep it for the aborted run.
	b.result.messages = append(b.result.messages, msg)
	if err := b.session.emitIgnoringCanceled(ctx, b.meta.event(&ToolFinished{
		ToolStatus: out.status,
		ToolCallID: plan.call.ID,
		ToolName:   plan.toolName,
		WorkingDir: plan.workingDir,
		Args:       plan.args,
		Content:    msg.Content,
		Error:      out.errMsg,
	})); err != nil {
		return err
	}
	b.baseTokens += estimateMessagesTokens([]api.Message{msg})
	if toolOutputFullyOmitted(msg.Content) {
		b.result.overflows = append(b.result.overflows, toolOutputOverflow{toolName: plan.toolName, toolCallID: plan.call.ID, content: out.content})
	}
	return nil
}

func (b *toolBatch) cancel(ctx context.Context, plans []toolCallPlan) (toolBatchResult, error) {
	for _, plan := range plans {
		if err := b.settle(ctx, plan, toolSkipped(toolSkippedCanceled)); err != nil {
			return b.result, err
		}
	}
	b.result.stop = toolExecutionCanceled
	return b.result, nil
}

func (s *Session) executeToolCalls(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, calls []api.ToolCall, denied map[string]string) (toolBatchResult, error) {
	b := s.newToolBatch(runID, opts, budget, messages)
	workingDir := s.currentWorkingDir()
	plans := make([]toolCallPlan, 0, len(calls))
	prompted := make([]bool, len(calls))
	approvalReq := ApprovalRequest{RunID: runID, WorkingDir: workingDir, Task: taskContent(opts.NewMessages)}
	if approvalReq.Task == "" {
		approvalReq.Task = latestUserMessageContent(messages)
	}
	mode := sync.OnceValue(func() ApprovalMode { return s.effectiveApprovalMode(ctx) })
	for i, call := range calls {
		plan := s.planToolCall(call, workingDir)
		plans = append(plans, plan)
		_, wasDenied := denied[toolArgsKey(plan.toolName, plan.args)]
		if wasDenied || plan.tool == nil || !plan.tool.RequiresApproval(plan.args, workingDir) {
			continue
		}
		if editor, ok := plan.tool.(projectEditor); ok && editor.IsProjectEdit(plan.args, workingDir) && mode() == ApprovalModeReview {
			plans[i].projectEdit = editor
			continue
		}
		scope := plan.tool.ApprovalScopeIn(plan.args, workingDir)
		plans[i].approvalScope = scope
		if !s.allows(scope) {
			prompted[i] = true
			pending := approvalReq.AddToolCall(call.ID, plan.toolName, scope, plan.args)
			if tool, ok := plan.tool.(userApprovalTool); ok {
				pending.RequireUser = tool.RequiresUserApproval(scope)
			}
		}
	}

	var ask AskEach
	if len(approvalReq.Calls) > 0 {
		approval, err := s.authorizeToolCalls(ctx, approvalReq)
		if err != nil {
			if ctx.Err() != nil {
				return b.cancel(ctx, plans)
			}
			return toolBatchResult{}, err
		}
		if approval.Review != nil {
			// Trusted and previously granted calls in the same batch weren't reviewed.
			ids := make([]string, len(approvalReq.Calls))
			for i, call := range approvalReq.Calls {
				ids[i] = call.ToolCallID
			}
			if err := s.emit(b.meta.event(&ApprovalReviewed{Review: approval.Review, ToolCallIDs: ids})); err != nil {
				return toolBatchResult{}, err
			}
		}
		ask, _ = approval.Decision.(AskEach)
		if approval.Decision == DenyCalls {
			for i, plan := range plans {
				if prompted[i] {
					denied[toolArgsKey(plan.toolName, plan.args)] = approval.Reason
				}
			}
		} else if ask == nil && !approval.Allowed() {
			return b.deny(ctx, plans, prompted, approval, denied)
		}
	}

	for i, plan := range plans {
		if ctx.Err() != nil {
			return b.cancel(ctx, plans[i:])
		}
		if ask != nil && prompted[i] {
			call := approvalReq.Calls[0]
			approvalReq.Calls = approvalReq.Calls[1:]
			// An earlier answer may have covered this one too.
			if !s.allows(plan.approvalScope) {
				approval, err := ask(ctx, call)
				if err != nil {
					if ctx.Err() != nil {
						return b.cancel(ctx, plans[i:])
					}
					return b.result, err
				}
				if approval = s.applyApproval(approval, []ApprovalToolCall{call}); !approval.Allowed() {
					asked := make([]bool, len(plans)-i)
					asked[0] = true
					return b.deny(ctx, plans[i:], asked, approval, denied)
				}
			}
		}
		if err := b.execute(ctx, plan, denied); err != nil {
			return b.result, err
		}
	}
	if ctx.Err() != nil {
		b.result.stop = toolExecutionCanceled
	}
	return b.result, nil
}

// A refusal skips the rest of the batch too. Approval covered the planned actions as a unit.
func (b *toolBatch) deny(ctx context.Context, plans []toolCallPlan, prompted []bool, approval Approval, denied map[string]string) (toolBatchResult, error) {
	content := deniedToolContent(approval.Reason, approval.Decision == DenyAndContinue)
	if approval.Decision == DenyAndContinue && denied != nil {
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
		if err := b.settle(ctx, plan, out); err != nil {
			return b.result, err
		}
	}
	if approval.Decision != DenyAndContinue {
		b.result.stop = toolExecutionDenied
	}
	return b.result, nil
}

func (b *toolBatch) execute(ctx context.Context, plan toolCallPlan, denied map[string]string) error {
	s := b.session
	if plan.tool == nil {
		return b.settle(ctx, plan, toolUnknown(plan.toolName))
	}
	key := toolArgsKey(plan.toolName, plan.args)
	if reason, ok := denied[key]; ok {
		return b.settle(ctx, plan, toolDenied(reason))
	}
	if plan.projectEdit != nil && !plan.projectEdit.IsProjectEdit(plan.args, plan.workingDir) {
		return b.settle(ctx, plan, toolSkipped("File path changed and now requires approval."))
	}
	if err := s.emit(b.meta.event(&ToolStarted{
		ToolCallID: plan.call.ID,
		ToolName:   plan.toolName,
		WorkingDir: plan.workingDir,
		Args:       plan.args,
		ToolStatus: ToolStatusRunning,
	})); err != nil {
		return err
	}
	b.result.executed++
	result, err := s.Tools.Execute(ctx, ToolContext{
		WorkingDir:     plan.workingDir,
		ApprovedScope:  plan.approvalScope,
		SupportsImages: s.SupportsImages,
		ToolCallID:     plan.call.ID,
		OutputLimit:    b.budget.previewLimit(plan.toolName, plan.call.ID, b.baseTokens),
		Output: func(chunk string) {
			_ = s.emit(b.meta.event(&ToolOutput{ToolCallID: plan.call.ID, ToolName: plan.toolName, Content: chunk}))
		},
	}, plan.call)
	if err != nil {
		return b.settle(ctx, plan, toolFailed(err, result.Content))
	}
	s.applyToolWorkingDir(result.WorkingDir)
	return b.settle(ctx, plan, toolDone(result))
}

func (s *Session) disabledToolCalls(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, calls []api.ToolCall) (toolBatchResult, error) {
	b := s.newToolBatch(runID, opts, budget, messages)
	workingDir := s.currentWorkingDir()
	for _, call := range calls {
		if err := b.settle(ctx, s.planToolCall(call, workingDir), toolDisabled()); err != nil {
			return b.result, err
		}
	}
	return b.result, nil
}

func (s *Session) skipToolCalls(ctx context.Context, runID string, opts RunOptions, budget PromptBudget, messages []api.Message, calls []api.ToolCall, reason string) ([]api.Message, error) {
	b := s.newToolBatch(runID, opts, budget, messages)
	workingDir := s.currentWorkingDir()
	for _, call := range calls {
		if err := b.settle(ctx, s.planToolCall(call, workingDir), toolSkipped(reason)); err != nil {
			return b.result.messages, err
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
