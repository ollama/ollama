package tools

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestModelLoadsTrustedSkillWithoutApproval(t *testing.T) {
	args := api.NewToolCallFunctionArguments()
	args.Set("name", "release-notes")
	client := &scriptedToolClient{responses: [][]api.ChatResponse{
		{{Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID:       "call_skill_1",
			Function: api.ToolCallFunction{Name: "skill", Arguments: args},
		}}}}},
		{{Message: api.Message{Role: "assistant", Content: "done"}}},
	}}
	registry := &agent.Registry{}
	registry.Register(&Skill{Catalog: testSkillCatalog(t)})
	prompter := &skillApprovalPrompter{}
	result, err := (&agent.Session{Client: client, Tools: registry, ApprovalPrompter: prompter}).Run(t.Context(), agent.RunOptions{
		Model:       "test",
		NewMessages: []api.Message{{Role: "user", Content: "load the release-notes skill"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(prompter.requests) != 0 || client.calls != 2 {
		t.Fatalf("approval prompts = %d, model calls = %d", len(prompter.requests), client.calls)
	}
	if !slices.ContainsFunc(result.Messages, func(m api.Message) bool {
		return m.ToolCallID == "call_skill_1" && strings.Contains(m.Content, "Use concise bullets.")
	}) {
		t.Fatalf("skill was not loaded: %+v", result.Messages)
	}
}

func TestExplicitSkillActivationBypassesApproval(t *testing.T) {
	catalog := testSkillCatalog(t)
	client := &scriptedToolClient{responses: [][]api.ChatResponse{{{Message: api.Message{Role: "assistant", Content: "done"}}}}}
	prompter := &skillApprovalPrompter{result: agent.Approval{}}
	result, err := (&agent.Session{
		Client:           client,
		Skills:           catalog,
		ApprovalPrompter: prompter,
	}).Run(context.Background(), agent.RunOptions{
		Model:       "test",
		NewMessages: []api.Message{{Role: "user", Content: "draft release notes"}},
		SkillName:   "release-notes",
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(prompter.requests) != 0 {
		t.Fatalf("explicit activation prompted for approval: %#v", prompter.requests)
	}
	if len(result.Messages) != 4 || result.Messages[2].ToolName != "skill" || !strings.Contains(result.Messages[2].Content, "Use concise bullets.") {
		t.Fatalf("synthetic skill activation = %#v", result.Messages)
	}
}

func testSkillCatalog(t *testing.T) *agent.SkillCatalog {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "release-notes")
	if err := os.Mkdir(path, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(path, "SKILL.md"), []byte("---\nname: release-notes\ndescription: Draft release notes.\n---\nUse concise bullets."), 0o644); err != nil {
		t.Fatal(err)
	}
	catalog, err := agent.DiscoverSkills(dir)
	if err != nil {
		t.Fatal(err)
	}
	return catalog
}

type scriptedToolClient struct {
	responses [][]api.ChatResponse
	calls     int
}

func (c *scriptedToolClient) Chat(_ context.Context, _ *api.ChatRequest, fn api.ChatResponseFunc) error {
	if c.calls >= len(c.responses) {
		return nil
	}
	for _, response := range c.responses[c.calls] {
		if err := fn(response); err != nil {
			return err
		}
	}
	c.calls++
	return nil
}

type skillApprovalPrompter struct {
	requests []agent.ApprovalRequest
	result   agent.Approval
}

func (p *skillApprovalPrompter) PromptApproval(_ context.Context, request agent.ApprovalRequest) (agent.Approval, error) {
	p.requests = append(p.requests, request)
	return p.result, nil
}
