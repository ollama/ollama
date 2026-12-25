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

// The summary may replace a skill load. Only carry names from the catalog and
// fixed hints, never instructions copied out of a tool response.
func (c *SkillCatalog) continuation(archive, suffix []api.Message, previous string) string {
	if c == nil {
		return ""
	}
	seen := map[string]bool{}
	var names []string
	const marker = "Active skills: "
	add := func(name string, kept bool) {
		if seen[name] || len(names) >= 3 || len(name) > 40 {
			return
		}
		if _, ok := c.skills[name]; !ok {
			return
		}
		seen[name] = true
		if !kept {
			names = append(names, name)
		}
	}
	scan := func(messages []api.Message, kept bool) {
		for i := len(messages) - 1; i >= 0; i-- {
			m := messages[i]
			if m.Role != "tool" || m.ToolName != "skill" {
				continue
			}
			if rest, ok := strings.CutPrefix(m.Content, `<skill name="`); ok {
				if name, _, ok := strings.Cut(rest, `">`); ok {
					add(name, kept)
				}
			}
		}
	}
	scan(suffix, true)
	scan(archive, false)
	for line := range strings.Lines(previous) {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(line), marker); ok {
			for _, name := range strings.Split(rest, ", ") {
				add(name, false)
			}
		}
	}
	if len(names) == 0 {
		return ""
	}
	hint := marker + strings.Join(names, ", ")
	for _, name := range names {
		if name == "setup-mcp" && c.skills[name].Path == "" {
			hint += "\nUse the shell: mcp search SERVER KEYWORDS, then mcp call SERVER TOOL key=value."
		}
	}
	return hint
}
