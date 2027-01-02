package agent

import (
	"context"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func contents(messages []api.Message) string {
	var out []string
	for _, msg := range messages {
		out = append(out, msg.Role+":"+msg.Content)
	}
	return strings.Join(out, "|")
}

func TestInterject(t *testing.T) {
	reply := func(text string) []api.ChatResponse {
		return []api.ChatResponse{{Message: api.Message{Role: "assistant", Content: text}, Done: true}}
	}
	call := []api.ChatResponse{{Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
		ID: "a", Function: api.ToolCallFunction{Name: "static"},
	}}}, Done: true}}

	t.Run("between rounds", func(t *testing.T) {
		client := &fakeClient{responses: [][]api.ChatResponse{call, reply("done")}}
		tools := &Registry{}
		tools.Register(staticTool{})
		sent := []api.Message{{Role: "user", Content: "and this"}}
		var before string
		s := &Session{Client: client, Tools: tools, Interject: func(messages []api.Message) []api.Message {
			out := sent
			if len(out) > 0 {
				before = contents(messages)
			}
			sent = nil
			return out
		}}
		result, err := s.Run(context.Background(), RunOptions{Model: "m", NewMessages: []api.Message{{Role: "user", Content: "do it"}}})
		if err != nil {
			t.Fatal(err)
		}
		if len(client.requests) != 2 {
			t.Fatalf("requests = %d, want 2", len(client.requests))
		}
		if !strings.HasPrefix(before, "user:do it|assistant:|tool:") {
			t.Errorf("the conversation before the message = %q", before)
		}
		if got := contents(result.Messages); !strings.HasSuffix(got, "|user:and this|assistant:done") {
			t.Errorf("messages = %q", got)
		}
	})

	t.Run("after the answer", func(t *testing.T) {
		client := &fakeClient{responses: [][]api.ChatResponse{reply("one"), reply("two")}}
		sent := []api.Message{{Role: "user", Content: "next"}}
		s := &Session{Client: client, Interject: func([]api.Message) []api.Message {
			out := sent
			sent = nil
			return out
		}}
		result, err := s.Run(context.Background(), RunOptions{Model: "m", NewMessages: []api.Message{{Role: "user", Content: "first"}}})
		if err != nil {
			t.Fatal(err)
		}
		if got, want := contents(result.Messages), "user:first|assistant:one|user:next|assistant:two"; got != want {
			t.Errorf("messages = %q, want %q", got, want)
		}
	})
}

func TestTaskContent(t *testing.T) {
	got := taskContent([]api.Message{{Role: "user", Content: "a"}, {Role: "assistant", Content: "b"}, {Role: "user", Content: "c"}})
	if got != "a\n\nc" {
		t.Errorf("task = %q", got)
	}
}

func TestInterjectContextRecovery(t *testing.T) {
	overflow := scriptedStep{err: api.StatusError{StatusCode: 400, ErrorMessage: "input too long for context window"}}
	answer := scriptedStep{responses: []api.ChatResponse{{
		Done: true, Message: api.Message{Role: "assistant", Content: strings.Repeat("answer ", 100)},
	}}}
	call := scriptedStep{responses: []api.ChatResponse{{
		Done: true, Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID: "a", Function: api.ToolCallFunction{Name: "echo_tool"},
		}}},
	}}}
	followUp := []api.Message{{Role: "user", Content: "second question"}}
	for _, tt := range []struct {
		name         string
		step         scriptedStep
		added        []api.Message
		recoverAgain bool
	}{
		{"after the answer", answer, followUp, true},
		{"between tool rounds", call, followUp, false},
		{"no new messages", call, nil, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			// Each recovery needs one summary and one fresh model request.
			client := &scriptedClient{steps: []scriptedStep{overflow, okStep, tt.step, overflow, okStep, okStep}}
			tools := &Registry{}
			tools.Register(staticTool{})
			pending := tt.added
			s := Session{
				Client: client, Tools: tools,
				Compactor: &SimpleCompactor{Client: client, Options: CompactionOptions{ContextWindowTokens: 8192}},
				Interject: func([]api.Message) []api.Message {
					out := pending
					pending = nil
					return out
				},
			}
			result, err := s.Run(t.Context(), RunOptions{
				Model:       "writer",
				Messages:    []api.Message{{Role: "user", Content: strings.Repeat("earlier ", 100)}, {Role: "assistant", Content: "ok"}},
				NewMessages: []api.Message{{Role: "user", Content: "first question"}},
			})
			if !tt.recoverAgain {
				if err != overflow.err || len(client.requests) != 4 {
					t.Fatalf("same turn retried: requests=%d err=%v", len(client.requests), err)
				}
				return
			}
			if err != nil || len(client.requests) != 6 {
				t.Fatalf("second turn did not recover: requests=%d err=%v", len(client.requests), err)
			}
			if got := contents(result.Messages); !strings.HasSuffix(got, "|user:second question|assistant:ok") {
				t.Errorf("second question missing after recovery: %s", got)
			}
		})
	}
}
