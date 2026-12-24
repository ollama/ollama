package agent

import (
	"context"
	"strings"

	"github.com/google/uuid"

	"github.com/ollama/ollama/api"
)

func (s *Session) activateSkill(ctx context.Context, runID string, opts RunOptions) ([]api.Message, error) {
	name := strings.TrimSpace(opts.SkillName)
	if name == "" {
		return nil, nil
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	default:
	}
	skill, err := s.Skills.Load(name)
	if err != nil {
		return nil, err
	}
	args := api.NewToolCallFunctionArguments()
	args.Set("name", skill.Name)
	call := api.ToolCall{
		ID:       "call_skill_" + uuid.NewString(),
		Function: api.ToolCallFunction{Name: "skill", Arguments: args},
	}
	result := api.Message{
		Role:       "tool",
		ToolName:   "skill",
		ToolCallID: call.ID,
		Content:    skill.Content(),
	}
	meta := newEventMetadata(runID, opts)
	if err := s.emit(meta.event(&ToolCallDetected{ToolCalls: []api.ToolCall{call}})); err != nil {
		return nil, err
	}
	if err := s.emit(meta.event(&ToolStarted{
		ToolCallID: call.ID,
		ToolName:   "skill",
		WorkingDir: s.currentWorkingDir(),
		Args:       args.ToMap(),
		ToolStatus: ToolStatusRunning,
	})); err != nil {
		return nil, err
	}
	if err := s.emitIgnoringCanceled(ctx, meta.event(&ToolFinished{
		ToolStatus: ToolStatusDone,
		ToolCallID: call.ID,
		ToolName:   "skill",
		WorkingDir: s.currentWorkingDir(),
		Args:       args.ToMap(),
		Content:    result.Content,
		Error:      "",
	})); err != nil {
		return nil, err
	}
	return []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{call}},
		result,
	}, nil
}
