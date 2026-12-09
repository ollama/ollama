package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestDefaultReviewerUsesActiveAllocation(t *testing.T) {
	now := time.Now()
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
		{"writer:local", []api.ProcessModelResponse{active}, "writer:local"},
		{"writer:cloud", []api.ProcessModelResponse{active}, "deepseek-v4.1-flash:cloud"},
	} {
		got := DefaultReviewer(test.name, false, Allocation(test.name, test.runners, now))
		if got != test.want {
			t.Errorf("reviewer for %s with %v = %q, want %q", test.name, test.runners, got, test.want)
		}
	}
	if got := DefaultReviewer("remote", true, 262144); got != DefaultCloudReviewer {
		t.Errorf("remote reviewer = %s", got)
	}
}

func TestReviewUnsupportedToolsRequiresCompleteJSON(t *testing.T) {
	for _, text := range []string{`{"outcome":"allow"}`, `{"outcome":"allow","risk_level":"low","user_authorization":"high","rationale":"test run"}`} {
		client := &scriptedClient{steps: []scriptedStep{
			{err: api.StatusError{StatusCode: 400, ErrorMessage: "tools are not supported"}},
			{responses: []api.ChatResponse{{Done: true, Message: api.Message{Content: text}}}},
		}}
		req := ApprovalRequest{Task: "test"}
		req.AddToolCall("1", "bash", "", map[string]any{"command": strings.Repeat("a", 8000) + " end"})
		reviewer := AutoReviewer{Client: client, Model: "reviewer:local"}
		approval, err := reviewer.Review(context.Background(), req)
		if len(client.requests) != 2 {
			t.Fatalf("requests %d, error %v", len(client.requests), err)
		}
		next := client.requests[1]
		if len(next.Tools) > 0 || !strings.Contains(next.Messages[1].Content, " end") || next.Truncate == nil || *next.Truncate || next.Shift == nil || *next.Shift || !next.IgnoreModelMessages {
			t.Fatal("review dropped action details or allowed truncation")
		}
		if strings.Contains(text, "risk_level") != (err == nil && approval.Allow) {
			t.Errorf("decision %s yielded %+v, %v", text, approval, err)
		}
	}
}

func TestApprovalTrustsOrdinaryProjectFilesOnly(t *testing.T) {
	dir := t.TempDir()
	s := Session{ApprovalState: &ApprovalState{}}
	for _, name := range []string{"README.md", ".ENV.local", "private.pem"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("text"), 0600); err != nil {
			t.Fatal(err)
		}
		ask := s.needsApproval(namedApprovalTestTool{name: "read"}, "read", map[string]any{"path": name}, dir)
		if ask != (name != "README.md") {
			t.Errorf("%q prompted = %t", name, ask)
		}
	}
}

func TestSmallContextPreservesCurrentRequest(t *testing.T) {
	for _, failure := range []string{"preflight", "overflow", "length"} {
		t.Run(failure, func(t *testing.T) {
			client := &scriptedClient{}
			history := "old question"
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
			s := Session{Client: client, Tools: reg, Compactor: &SimpleCompactor{Client: client, Options: CompactionOptions{ContextWindowTokens: 8192}}}
			result, err := s.Run(context.Background(), RunOptions{Model: "writer", Messages: []api.Message{{Role: "user", Content: history}, {Role: "assistant", Content: "ok"}}, NewMessages: []api.Message{{Role: "user", Content: "keep this request"}}})
			if err != nil {
				t.Fatal(err)
			}
			if result.Latest.Message.Content != "completed" || len(client.requests) != len(client.steps) {
				t.Fatalf("last response %q after %d requests", result.Latest.Message.Content, len(client.requests))
			}
			last := client.requests[len(client.requests)-1]
			if !strings.Contains(last.Messages[len(last.Messages)-1].Content, "keep this request") {
				t.Fatal("current task lost")
			}
			if n, ok := last.Options["num_predict"].(int); !ok || n <= 0 || n >= 8192 {
				t.Errorf("num_predict = %v", last.Options)
			}
		})
	}
}
