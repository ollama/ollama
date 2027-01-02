package agent

import (
	"context"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestDefaultReviewerUsesActiveAllocation(t *testing.T) {
	now := time.Now()
	info := &api.ShowResponse{ModelInfo: map[string]any{"general.parameter_count": 32e9}}
	active := api.ProcessModelResponse{Name: "writer:latest", ContextLength: 131072, ExpiresAt: now.Add(time.Hour)}
	short, expired := active, active
	short.ContextLength--
	expired.ExpiresAt = now.Add(-time.Second)
	for _, test := range []struct {
		name    string
		runners []api.ProcessModelResponse
		want    string
	}{
		{"writer", nil, ""},
		{"writer", []api.ProcessModelResponse{short}, ""},
		{"writer", []api.ProcessModelResponse{expired}, ""},
		{"writer", []api.ProcessModelResponse{active, short}, ""},
		{"writer:q4", []api.ProcessModelResponse{active}, ""},
		{"writer", []api.ProcessModelResponse{active}, "writer"},
		{"writer:local", []api.ProcessModelResponse{active}, "writer"},
		{"writer:cloud", []api.ProcessModelResponse{active}, "deepseek-v4.1-flash:cloud"},
	} {
		got := DefaultReviewer(test.name, false, Allocation(test.name, test.runners, now), info)
		if got != test.want {
			t.Errorf("reviewer for %s with %v = %q, want %q", test.name, test.runners, got, test.want)
		}
	}
	if got := DefaultReviewer("remote", true, 262144, nil); got != DefaultCloudReviewer {
		t.Errorf("remote reviewer = %s", got)
	}
}

func TestDefaultReviewerRequiresParameterCount(t *testing.T) {
	const name = "writer:32b"
	info := &api.ShowResponse{Details: api.ModelDetails{ParameterSize: "32B"}}
	for _, tc := range []struct {
		count any
		want  string
	}{
		{nil, ""},
		{"32B", ""},
		{float64(LocalReviewerMinParameters - 1), ""},
		{float64(LocalReviewerMinParameters), name},
	} {
		info.ModelInfo = map[string]any{"general.parameter_count": tc.count}
		if got := DefaultReviewer(name, false, LocalReviewerMinContext, info); got != tc.want {
			t.Errorf("parameter count %v: reviewer = %q, want %q", tc.count, got, tc.want)
		}
	}
}

func TestReviewUnsupportedToolsRequiresCompleteJSON(t *testing.T) {
	for text, requests := range map[string]int{
		`{"outcome":"allow"}`: 3,
		`{"outcome":"allow","risk_level":"low","user_authorization":"high","rationale":"test run"}`: 2,
	} {
		client := &scriptedClient{steps: []scriptedStep{
			{err: api.StatusError{StatusCode: 400, ErrorMessage: "tools are not supported"}},
			{responses: []api.ChatResponse{{Done: true, Message: api.Message{Content: text}}}},
			{responses: []api.ChatResponse{{Done: true, Message: api.Message{Content: text}}}},
		}}
		req := ApprovalRequest{Task: "test"}
		req.AddToolCall("1", "bash", "", map[string]any{"command": strings.Repeat("a", 8000) + " end"})
		reviewer := AutoReviewer{Client: client, Model: "reviewer:local"}
		approval, err := reviewer.Review(context.Background(), req)
		if len(client.requests) != requests {
			t.Fatalf("requests %d, want %d, error %v", len(client.requests), requests, err)
		}
		next := client.requests[1]
		if len(next.Tools) > 0 || !strings.Contains(next.Messages[1].Content, " end") || next.Truncate == nil || *next.Truncate || next.Shift == nil || *next.Shift {
			t.Fatal("review dropped action details or allowed truncation")
		}
		if strings.Contains(text, "risk_level") != (err == nil && approval.Allowed()) {
			t.Errorf("decision %s yielded %+v, %v", text, approval, err)
		}
	}
}

func TestSmallContextPreservesCurrentRequest(t *testing.T) {
	for _, failure := range []string{"preflight", "overflow", "length"} {
		t.Run(failure, func(t *testing.T) {
			client := &scriptedClient{}
			history := strings.Repeat("old question ", 80)
			switch failure {
			case "preflight":
				history = strings.Repeat("old ", 12500)
			case "overflow":
				client.steps = append(client.steps, scriptedStep{err: api.StatusError{StatusCode: 400, ErrorMessage: "input too long for context window"}})
			case "length":
				client.steps = append(client.steps, scriptedStep{responses: []api.ChatResponse{{Message: api.Message{Content: "first half"}, Done: true, DoneReason: "length"}}})
			}
			for _, text := range []string{"short summary", "completed"} {
				client.steps = append(client.steps, scriptedStep{responses: []api.ChatResponse{{Done: true, Message: api.Message{Role: "assistant", Content: text}}}})
			}
			reg := &Registry{}
			reg.Register(staticTool{})
			events := &recordingEventSink{}
			s := Session{Client: client, Tools: reg, EventSinks: []EventSink{events}, Compactor: &SimpleCompactor{Client: client, Options: CompactionOptions{ContextWindowTokens: 8192}}}
			opts := RunOptions{Model: "writer", Messages: []api.Message{{Role: "user", Content: history}, {Role: "assistant", Content: "ok"}}, NewMessages: []api.Message{{Role: "user", Content: "keep this request"}}}
			result, err := s.Run(context.Background(), opts)
			if err != nil {
				t.Fatal(err)
			}
			if result.Latest.Message.Content != "completed" || len(client.requests) != len(client.steps) {
				t.Fatalf("last response %q after %d requests", result.Latest.Message.Content, len(client.requests))
			}
			last := client.requests[len(client.requests)-1]
			compacted := singleCompaction(t, events.events)
			budget := s.PromptBudget(opts)
			if compacted.AfterTokens != budget.Estimate(last.Messages) || compacted.KeptTurns != 0 {
				t.Fatalf("estimate omitted the active request: %+v", compacted.CompactionStats)
			}
			if failure != "length" && compacted.BeforeTokens != budget.Estimate(append(opts.Messages, opts.NewMessages...)) {
				t.Fatalf("estimate omitted the original request: %+v", compacted.CompactionStats)
			}
			if !strings.Contains(last.Messages[len(last.Messages)-1].Content, "keep this request") {
				t.Fatal("current task lost")
			}
			if n, ok := last.Options["num_predict"].(int); !ok || n <= 0 || n >= 8192 {
				t.Errorf("num_predict = %v", last.Options)
			}
		})
	}
}

func TestRecoveryKeepsCurrentAttachments(t *testing.T) {
	for _, failure := range []string{"length", "overflow after tool", "interjected during tool"} {
		t.Run(failure, func(t *testing.T) {
			client := &scriptedClient{}
			if failure == "length" {
				client.steps = []scriptedStep{{responses: []api.ChatResponse{{
					Message: api.Message{Content: "partial answer"}, Done: true, DoneReason: "length",
				}}}}
			} else {
				call := api.ToolCall{ID: "a", Function: api.ToolCallFunction{Name: "echo_tool"}}
				client.steps = []scriptedStep{
					{responses: []api.ChatResponse{{Message: api.Message{ToolCalls: []api.ToolCall{call}}, Done: true}}},
					{err: api.StatusError{StatusCode: 400, ErrorMessage: "input too long for context window"}},
				}
			}
			client.steps = append(client.steps, okStep, okStep) // Summary, then continuation.
			tools := &Registry{}
			tools.Register(staticTool{})
			s := Session{Client: client, Tools: tools, SupportsImages: true, Compactor: &SimpleCompactor{Client: client, Options: CompactionOptions{ContextWindowTokens: 8192}}}
			current := []api.Message{
				{Role: "user", Content: "before", Images: []api.ImageData{[]byte("A")}},
				{Role: "user", Content: "compare with"},
				{Role: "user", Content: "after", Images: []api.ImageData{[]byte("B")}},
			}
			initial := current
			if failure == "interjected during tool" {
				initial = current[:1]
				added := current[1:]
				s.Interject = func([]api.Message) []api.Message {
					out := added
					added = nil
					return out
				}
			}
			_, err := s.Run(t.Context(), RunOptions{
				Model: "vision", NewMessages: initial,
				Messages: []api.Message{{Role: "user", Content: strings.Repeat("old question ", 80), Images: []api.ImageData{[]byte("old")}}},
			})
			if err != nil || len(client.requests) != len(client.steps) {
				t.Fatalf("recovery: requests=%d err=%v", len(client.requests), err)
			}
			var got []api.Message
			for _, msg := range client.requests[len(client.requests)-1].Messages {
				if msg.Role == "user" || len(msg.Images) > 0 {
					got = append(got, msg)
				}
			}
			if len(got) != len(current) {
				t.Fatalf("continuation user messages and attachments = %+v", got)
			}
			last := &got[len(got)-1]
			if !strings.Contains(last.Content, "Continue the current task") {
				t.Fatal("missing continuation instruction")
			}
			last.Content, _, _ = strings.Cut(last.Content, "\n")
			if !reflect.DeepEqual(got, current) {
				t.Fatalf("current messages changed: got %+v, want %+v", got, current)
			}
			if current[2].Content != "after" {
				t.Fatal("continuation instruction changed the caller's message")
			}
		})
	}
}
