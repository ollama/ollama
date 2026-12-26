package agent

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

type skillTestClient struct{ requests []*api.ChatRequest }

func (c *skillTestClient) Chat(_ context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	c.requests = append(c.requests, req)
	return fn(api.ChatResponse{Message: api.Message{Role: "assistant", Content: "Done."}})
}

func testSkillCatalog(t *testing.T) *SkillCatalog {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "release-notes")
	if err := os.Mkdir(path, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(path, "SKILL.md"), []byte("---\nname: release-notes\ndescription: Draft release notes.\n---\nUse concise bullets."), 0o644); err != nil {
		t.Fatal(err)
	}
	catalog, err := DiscoverSkills(dir)
	if err != nil {
		t.Fatal(err)
	}
	return catalog
}

func TestSessionSkillActivationPreservesCallAndResultOrder(t *testing.T) {
	catalog := testSkillCatalog(t)
	client := &skillTestClient{}
	events := &recordingEventSink{}
	result, err := (&Session{Client: client, Skills: catalog, EventSinks: []EventSink{events}}).Run(context.Background(), RunOptions{
		Model:       "test",
		NewMessages: []api.Message{{Role: "user", Content: "draft release notes"}},
		SkillName:   "release-notes",
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Messages) != 4 {
		t.Fatalf("transcript = %#v", result.Messages)
	}
	call, toolTranscript := result.Messages[1], result.Messages[2]
	if call.Role != "assistant" || len(call.ToolCalls) != 1 || call.ToolCalls[0].Function.Name != "skill" || !strings.HasPrefix(call.ToolCalls[0].ID, "call_skill_") {
		t.Fatalf("call message = %#v", call)
	}
	if toolTranscript.Role != "tool" || toolTranscript.ToolName != "skill" || toolTranscript.ToolCallID != call.ToolCalls[0].ID || !strings.Contains(toolTranscript.Content, "Use concise bullets.") {
		t.Fatalf("tool result = %#v", toolTranscript)
	}
	if len(client.requests) != 1 || len(client.requests[0].Messages) != 3 || client.requests[0].Messages[2].ToolCallID != call.ToolCalls[0].ID {
		t.Fatalf("model request did not preserve transcript: %#v", client.requests)
	}
	var skillEvents []EventType
	for _, event := range events.events {
		switch payload := event.Payload.(type) {
		case *ToolCallDetected:
			skillEvents = append(skillEvents, event.Type())
		case *ToolStarted:
			if payload.ToolName == "skill" && payload.ToolCallID == call.ToolCalls[0].ID {
				skillEvents = append(skillEvents, event.Type())
			}
		case *ToolFinished:
			if payload.ToolName == "skill" && payload.ToolCallID == call.ToolCalls[0].ID {
				skillEvents = append(skillEvents, event.Type())
			}
		}
	}
	if len(skillEvents) < 3 {
		t.Fatalf("skill event order = %#v, want tool_call_detected,tool_started,tool_finished", skillEvents)
	}
	if got, want := strings.Join([]string{string(skillEvents[0]), string(skillEvents[1]), string(skillEvents[2])}, ","), "tool_call_detected,tool_started,tool_finished"; got != want {
		t.Fatalf("skill event order = %#v, want %s", skillEvents, want)
	}
}

func TestSkillActivationSurvivesContextRetry(t *testing.T) {
	client := &scriptedClient{steps: []scriptedStep{
		{err: api.StatusError{StatusCode: 400, ErrorMessage: "context window exceeded"}},
		{responses: []api.ChatResponse{{Done: true, Message: api.Message{Content: "prior discussion"}}}},
		{responses: []api.ChatResponse{{Done: true, Message: api.Message{Content: "done"}}}},
	}}
	s := Session{Client: client, Skills: testSkillCatalog(t), Compactor: &SimpleCompactor{Client: client}}
	_, err := s.Run(t.Context(), RunOptions{
		Model: "test", SkillName: "release-notes",
		Messages:    []api.Message{{Role: "user", Content: strings.Repeat("history ", 120)}},
		NewMessages: []api.Message{{Role: "user", Content: "draft release notes"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(client.requests) != 3 {
		t.Fatalf("expected initial request, summary, retry, got %d", len(client.requests))
	}
	turn := client.requests[0].Messages[1:]
	retry := client.requests[2].Messages
	if len(turn) != 3 || len(retry) != 5 || !reflect.DeepEqual(retry[2:], turn) {
		t.Fatalf("retry lost the request or skill exchange: %#v", retry)
	}
	if strings.Contains(client.requests[1].Messages[1].Content, "draft release notes") {
		t.Fatal("the current request was sent to the summarizer")
	}
}

func TestSkillFitsAfterPreflightCompaction(t *testing.T) {
	client := &scriptedClient{steps: []scriptedStep{
		{responses: []api.ChatResponse{{Done: true, Message: api.Message{Content: "earlier work"}}}},
		{responses: []api.ChatResponse{{Done: true, Message: api.Message{Content: "done"}}}},
	}}
	s := Session{Client: client, Skills: testSkillCatalog(t), Compactor: &SimpleCompactor{Client: client}}
	history := api.Message{Role: "user", Content: strings.Repeat("earlier ", 500)}
	task := api.Message{Role: "user", Content: "draft release notes"}
	// The request fits until the skill exchange is added.
	window := PromptBudget{}.Estimate([]api.Message{history, task}) + 10
	_, err := s.Run(t.Context(), RunOptions{
		Model: "test", SkillName: "release-notes", Options: map[string]any{"num_ctx": window},
		Messages: []api.Message{history}, NewMessages: []api.Message{task},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(client.requests) != 2 {
		t.Fatalf("expected preflight compaction and one request, got %d", len(client.requests))
	}
	msgs := client.requests[1].Messages
	if len(msgs) != 5 || msgs[2].Content != task.Content || len(msgs[3].ToolCalls) != 1 || msgs[3].ToolCalls[0].ID != msgs[4].ToolCallID {
		t.Fatalf("missing request or skill exchange: %#v", msgs)
	}
}
