package tools

import (
	"context"
	"errors"
	"strings"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

// Model-initiated skill loads need approval because their instructions can steer the run.
// An explicit user activation goes through the session.
type Skill struct{ Catalog *agent.SkillCatalog }

func (t *Skill) Name() string { return "skill" }

func (t *Skill) Description() string {
	return "Load a named Ollama skill and return its instructions."
}

func (t *Skill) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("name", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "Name of the skill to load."})
	return api.ToolFunction{Name: t.Name(), Description: t.Description(), Parameters: api.ToolFunctionParameters{Type: "object", Properties: props, Required: []string{"name"}}}
}

func (t *Skill) RequiresApproval(map[string]any, string) bool { return true }

func (t *Skill) ApprovalScopeIn(args map[string]any, _ string) string {
	if name, ok := args["name"].(string); ok {
		if name = strings.TrimSpace(name); name != "" {
			return t.Name() + "\x00" + name
		}
	}
	return ""
}

func (t *Skill) Execute(_ context.Context, _ agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	name, ok := args["name"].(string)
	if !ok {
		return agent.ToolResult{}, errors.New("name parameter is required")
	}
	skill, err := t.Catalog.Load(name)
	if err != nil {
		return agent.ToolResult{}, err
	}
	return agent.ToolResult{Content: skill.Content()}, nil
}
