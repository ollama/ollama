package cmd

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/types/model"
)

type taskApprovalPrompt struct {
	requests []agent.ApprovalRequest
	decision agent.ApprovalDecision
}

func (p *taskApprovalPrompt) PromptApproval(_ context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	p.requests = append(p.requests, req)
	return agent.Approval{Decision: p.decision}, nil
}

func TestHomeConfirmationRejectsToolGrant(t *testing.T) {
	s := taskSession{
		info:        &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}},
		dir:         t.TempDir(),
		homePending: true,
	}
	human := taskApprovalPrompt{decision: agent.ApproveScopes{"read one file"}}
	_, err := s.run(t.Context(), chatui.Input{Text: "check the project"}, nil, &human, "")
	if err == nil || err.Error() != "home folder access declined" || !s.homePending || len(human.requests) != 1 {
		t.Fatalf("home pending = %v, prompts = %d, error = %v", s.homePending, len(human.requests), err)
	}
}

func TestTaskAutoApprovalFallback(t *testing.T) {
	const threshold = 128 * 1024
	for _, tc := range []struct {
		name        string
		allocation  int
		interactive bool
		reason      string
	}{
		{"small allocation asks", threshold - 1, true, ""},
		{"small allocation denies headless", threshold - 1, false, "No eligible reviewer"},
		{"review failure asks", threshold, true, "unavailable"},
		{"review failure denies headless", threshold, false, "unavailable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/ps":
					json.NewEncoder(w).Encode(api.ProcessResponse{Models: []api.ProcessModelResponse{{Name: "writer:latest", ContextLength: tc.allocation}}})
				case "/api/chat":
					if tc.allocation < threshold {
						t.Error("sent a review to an ineligible model")
					}
					http.Error(w, "reviewer unavailable", http.StatusServiceUnavailable)
				default:
					t.Errorf("unexpected request to %s", r.URL.Path)
					http.NotFound(w, r)
				}
			}))
			defer server.Close()
			base, _ := url.Parse(server.URL)
			s := taskSession{client: api.NewClient(base, server.Client()), opts: runOptions{Model: "writer"}, allocated: threshold}
			s.setMode("auto")
			p := taskApproval{session: &s}
			human := taskApprovalPrompt{decision: agent.ApproveOnce}
			if tc.interactive {
				p.next = &human
			}
			req := agent.ApprovalRequest{Task: "test"}
			req.AddToolCall("1", "bash", "", map[string]any{"command": "go test"})
			got, err := p.PromptApproval(t.Context(), req)
			if err != nil || got.Allowed() != tc.interactive || got.Decision == agent.DenyAndContinue {
				t.Fatalf("approval = %+v, error = %v", got, err)
			}
			if !tc.interactive {
				if !strings.Contains(got.Reason, tc.reason) {
					t.Fatalf("denial reason = %q", got.Reason)
				}
				return
			}
			if len(human.requests) != 1 || human.requests[0].Calls[0].ToolCallID != "1" {
				t.Fatalf("human received %+v", human.requests)
			}
			review := human.requests[0].DeniedReview
			if tc.reason == "" && review != nil || tc.reason != "" && (review == nil || !strings.Contains(review.Rationale, tc.reason)) {
				t.Fatalf("review passed to human = %+v", review)
			}
		})
	}
}
