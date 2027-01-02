package cmd

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	chatui "github.com/ollama/ollama/cmd/tui/chat"
	"github.com/ollama/ollama/types/model"
)

type taskApprovalPrompt struct {
	requests []agent.ApprovalRequest
	decision agent.ApprovalDecision

	trust        bool
	trustPrompts int
}

func (p *taskApprovalPrompt) TrustFolder(context.Context, string) (bool, error) {
	p.trustPrompts++
	return p.trust, nil
}

func (p *taskApprovalPrompt) PromptApproval(_ context.Context, req agent.ApprovalRequest) (agent.Approval, error) {
	p.requests = append(p.requests, req)
	return agent.Approval{Decision: p.decision}, nil
}

type taskToolBatch []api.ToolCall

func (calls taskToolBatch) Chat(_ context.Context, req *api.ChatRequest, send api.ChatResponseFunc) error {
	reply := api.Message{Role: "assistant"}
	if req.Messages[len(req.Messages)-1].Role == "tool" {
		reply.Content = "done"
	} else {
		reply.ToolCalls = calls
	}
	return send(api.ChatResponse{Message: reply, Done: true})
}

func TestTaskFilesOutsideWorkingDir(t *testing.T) {
	downloads := t.TempDir()
	path := filepath.Join(downloads, "handoff.md")
	other := filepath.Join(downloads, "other.md")
	for _, file := range []string{path, other} {
		if err := os.WriteFile(file, []byte("private notes"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(api.ChatResponse{Done: true, Message: api.Message{
			Content: `{"risk_level":"low","user_authorization":"high","outcome":"allow","rationale":"requested file"}`,
		}})
	}))
	defer server.Close()
	base, _ := url.Parse(server.URL)
	s := taskSession{
		client: api.NewClient(base, server.Client()), dir: t.TempDir(), override: "reviewer",
		opts: runOptions{Model: "writer"}, info: &api.ShowResponse{
			Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools},
		},
	}
	human := &taskApprovalPrompt{decision: agent.ApproveOnce}
	run := func(name, path string, next agent.ApprovalPrompter) string {
		t.Helper()
		core, opts := s.core()
		opts.NewMessages = []api.Message{{Role: "user", Content: name + " " + path}}
		call := api.ToolCall{ID: name, Function: api.ToolCallFunction{Name: name}}
		call.Function.Arguments.Set("path", path)
		switch name {
		case "edit":
			call.Function.Arguments.Set("old_text", "private")
			call.Function.Arguments.Set("new_text", "edited")
		case "write":
			call.Function.Arguments.Set("content", "new notes")
		}
		core.Client, core.ApprovalPrompter = taskToolBatch{call}, taskApproval{session: &s, next: next}
		result, err := core.Run(t.Context(), opts)
		if err != nil {
			t.Fatal(err)
		}
		for _, msg := range result.Messages {
			if msg.Role == "tool" {
				return msg.Content
			}
		}
		t.Fatalf("missing %s result", name)
		return ""
	}

	s.setMode("ask")
	if got := run("read", path, human); got != "private notes" || len(human.requests) != 1 {
		t.Fatalf("approved read = %q, prompts = %d", got, len(human.requests))
	}
	call := human.requests[0].Calls[0]
	if call.Args["path"] != path || call.ApprovalScope == "" {
		t.Fatalf("expected a prompt for the requested file, got %+v", call)
	}
	rel, err := filepath.Rel(s.dir, path)
	if err != nil {
		t.Fatal(err)
	}
	s.setMode("auto")
	human.decision = agent.ApproveScopes{call.ApprovalScope}
	if got := run("read", rel, human); got != "private notes" || len(human.requests) != 2 {
		t.Fatalf("Auto read after one-time approval = %q, prompts = %d", got, len(human.requests))
	}
	human.decision = agent.DenyAndContinue
	if got := run("read", path, human); got != "private notes" || len(human.requests) != 2 {
		t.Fatalf("remembered read = %q, prompts = %d", got, len(human.requests))
	}
	if got := run("read", other, human); !strings.Contains(got, "denied") || len(human.requests) != 3 {
		t.Fatalf("declined neighbor = %q, prompts = %d", got, len(human.requests))
	}
	for _, name := range []string{"read", "edit", "write"} {
		if got := run(name, other, skipApproval{}); !strings.Contains(got, "cannot approve") {
			t.Fatalf("unattended %s = %q", name, got)
		}
	}
	check := func(path, want string) {
		t.Helper()
		if data, err := os.ReadFile(path); err != nil || string(data) != want {
			t.Fatalf("%s = %q, %v, want %q", path, data, err, want)
		}
	}
	check(other, "private notes")
	for _, step := range []struct{ name, before, after string }{
		{"edit", "private notes", "edited notes"},
		{"write", "edited notes", "new notes"},
	} {
		human.decision = agent.DenyAndContinue
		if got := run(step.name, path, human); !strings.Contains(got, "denied") {
			t.Fatalf("declined %s = %q", step.name, got)
		}
		check(path, step.before)
		last := human.requests[len(human.requests)-1].Calls[0]
		if !last.RequireUser || last.ToolName != step.name || last.Args["path"] != path {
			t.Fatalf("unexpected approval request: %+v", last)
		}
		human.decision = agent.ApproveScopes{last.ApprovalScope}
		run(step.name, path, human)
		check(path, step.after)
	}
	s.setMode("ask")
	nested := filepath.Join(downloads, "new", "notes.md")
	human.decision = agent.DenyAndContinue
	run("write", nested, human)
	if _, err := os.Stat(filepath.Dir(nested)); !os.IsNotExist(err) {
		t.Fatalf("declined write created a directory: %v", err)
	}
	human.decision = agent.ApproveOnce
	run("write", nested, human)
	check(nested, "new notes")
	s.setMode("full")
	prompts := len(human.requests)
	if got := run("read", other, human); got != "private notes" || len(human.requests) != prompts {
		t.Fatalf("full read = %q, prompts = %d", got, len(human.requests))
	}
}

func TestTaskAskProjectFiles(t *testing.T) {
	s := taskSession{dir: t.TempDir(), opts: runOptions{Model: "writer"}, info: &api.ShowResponse{
		Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools},
	}}
	core, opts := s.core()
	opts.NewMessages = []api.Message{{Role: "user", Content: "update note"}}
	call := func(name, key, value string) api.ToolCall {
		c := api.ToolCall{ID: name + " " + value, Function: api.ToolCallFunction{Name: name}}
		c.Function.Arguments.Set(key, value)
		return c
	}
	write := call("write", "path", "docs/note.txt")
	write.Function.Arguments.Set("content", "original")
	edit := call("edit", "path", "docs/note.txt")
	edit.Function.Arguments.Set("edits", []any{map[string]any{"old_text": "original", "new_text": "edited"}})

	s.setMode("ask")
	core.Client, core.ApprovalPrompter = taskToolBatch{write, edit}, taskApproval{session: &s}
	if _, err := core.Run(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(filepath.Join(s.dir, "docs/note.txt")); err != nil || string(got) != "edited" {
		t.Fatalf("project edit = %q, %v", got, err)
	}

	shell := (&tools.Bash{}).Name()
	secret := call("write", "path", ".env")
	search := call(shell, "command", "git grep edited")
	core.Client = taskToolBatch{write, edit, secret, search}
	for _, tc := range []struct {
		mode string
		want []string
	}{
		{"auto", []string{write.ID, edit.ID, secret.ID, search.ID}},
		{"ask", []string{secret.ID, search.ID}},
	} {
		s.setMode(tc.mode)
		human := &taskApprovalPrompt{decision: agent.Deny}
		core.ApprovalPrompter = human
		if result, err := core.Run(t.Context(), opts); err != nil || result.Status != agent.RunStatusDenied {
			t.Fatalf("%s: expected denied batch, got %v, %v", tc.mode, result, err)
		}
		var got []string
		for _, req := range human.requests {
			for _, c := range req.Calls {
				got = append(got, c.ToolCallID)
			}
		}
		if !slices.Equal(got, tc.want) {
			t.Errorf("%s prompted for %v, want %v", tc.mode, got, tc.want)
		}
	}

	if err := os.Remove(filepath.Join(s.dir, "docs/note.txt")); err != nil {
		t.Fatal(err)
	}
	core.ApprovalPrompter = taskApproval{session: &s, next: skipApproval{}}
	if result, err := core.Run(t.Context(), opts); err != nil || result.Status != agent.RunStatusDone {
		t.Fatalf("one-shot run stopped on a refusal: %+v, %v", result, err)
	}
	if got, err := os.ReadFile(filepath.Join(s.dir, "docs/note.txt")); err != nil || string(got) != "edited" {
		t.Fatalf("a refusal skipped the project edit: %q, %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(s.dir, ".env")); !os.IsNotExist(err) {
		t.Fatalf("one-shot run wrote .env: %v", err)
	}
}

func TestTaskAutoProjectEdits(t *testing.T) {
	const threshold = 128 * 1024
	for _, tc := range []struct{ allocation, prompts int }{{threshold - 1, 0}, {threshold, 1}} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/api/ps" {
				http.Error(w, "reviewer unavailable", http.StatusServiceUnavailable)
				return
			}
			json.NewEncoder(w).Encode(api.ProcessResponse{Models: []api.ProcessModelResponse{{Name: "writer:latest", ContextLength: tc.allocation}}})
		}))
		base, _ := url.Parse(server.URL)
		s := taskSession{client: api.NewClient(base, server.Client()), dir: t.TempDir(), opts: runOptions{Model: "writer"}, info: &api.ShowResponse{
			Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools},
			ModelInfo:    map[string]any{"general.parameter_count": 32e9},
		}}
		s.setMode("auto")
		core, opts := s.core()
		opts.NewMessages = []api.Message{{Role: "user", Content: "write a note"}}
		write := api.ToolCall{ID: "write", Function: api.ToolCallFunction{Name: "write"}}
		write.Function.Arguments.Set("path", "note.txt")
		write.Function.Arguments.Set("content", "text")
		human := &taskApprovalPrompt{decision: agent.ApproveOnce}
		core.Client, core.ApprovalPrompter = taskToolBatch{write}, taskApproval{session: &s, next: human}
		_, err := core.Run(t.Context(), opts)
		server.Close()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(filepath.Join(s.dir, "note.txt")); err != nil || len(human.requests) != tc.prompts {
			t.Errorf("allocation %d: %d prompts, want %d, %v", tc.allocation, len(human.requests), tc.prompts, err)
		}
	}
}

func TestProjectSkillTrust(t *testing.T) {
	home, project := t.TempDir(), t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("OLLAMA_SKILLS", filepath.Join(home, ".ollama", "skills"))
	skill := func(dir, root, description string) {
		t.Helper()
		path := filepath.Join(dir, root, "skills", "review")
		if err := os.MkdirAll(path, 0o700); err != nil {
			t.Fatal(err)
		}
		content := "---\nname: review\ndescription: " + description + "\n---\nReview changes."
		if err := os.WriteFile(filepath.Join(path, "SKILL.md"), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	mode := "ask"
	check := func(dir string, human chatui.TrustPrompter, want string) {
		t.Helper()
		s := taskSession{dir: dir, info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
		s.setMode(mode)
		for range 2 {
			s.skills = nil
			if err := s.loadSkills(t.Context(), human); err != nil {
				t.Fatal(err)
			}
		}
		_, opts := s.core()
		if got, err := s.skills.Load("review"); err != nil || got.Description != want || !strings.Contains(opts.SystemPrompt, want) {
			t.Fatalf("%s: got %q, %v, want %q in catalog and prompt", dir, got.Description, err, want)
		}
	}

	human := &taskApprovalPrompt{trust: true}
	skill(home, ".ollama", "Personal review")
	check(home, human, "Personal review")
	check(project, human, "Personal review")
	skill(project, ".agents", "Project review")
	check(project, human, "Project review")
	check(project, nil, "Personal review")
	check(project, skipApproval{}, "Project review")
	mode = "full"
	check(project, human, "Project review")
	check(project, nil, "Project review")

	human.trust = false
	s := taskSession{dir: project, info: &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}}}
	s.setMode("ask")
	reply, err := s.execute(t.Context(), chatui.Input{Text: "hello"}, nil, human)
	if _, exits := reply.Action.(chatui.Exit); err != nil || !exits || s.skills != nil {
		t.Fatalf("untrusted folder: action %T, skills %v, %v", reply.Action, s.skills, err)
	}
	if human.trustPrompts != 2 || len(human.requests) != 0 {
		t.Fatalf("skill prompts = %d, want 2; approvals = %+v", human.trustPrompts, human.requests)
	}
}

func TestHomeTrust(t *testing.T) {
	session := func() *taskSession {
		return &taskSession{
			info:        &api.ShowResponse{Capabilities: []model.Capability{model.CapabilityCompletion, model.CapabilityTools}},
			dir:         t.TempDir(),
			homePending: true,
		}
	}
	s, human := session(), &taskApprovalPrompt{}
	reply, err := s.execute(t.Context(), chatui.Input{Text: "check the project"}, nil, human)
	if _, exits := reply.Action.(chatui.Exit); err != nil || !exits || !s.homePending || human.trustPrompts != 1 {
		t.Fatalf("declined: action %T, home pending %v, prompts %d, %v", reply.Action, s.homePending, human.trustPrompts, err)
	}
	if err := session().loadSkills(t.Context(), nil); err == nil {
		t.Fatal("used tools at home with nobody to ask")
	}
	human.trust = true
	s = session()
	for range 2 {
		s.skills = nil
		if err := s.loadSkills(t.Context(), human); err != nil || s.homePending {
			t.Fatalf("trusted: home pending %v, %v", s.homePending, err)
		}
	}
	if human.trustPrompts != 2 {
		t.Fatalf("trust prompts = %d, want 2", human.trustPrompts)
	}
}

func TestTaskAutoApprovalFallback(t *testing.T) {
	const threshold = 128 * 1024
	for _, tc := range []struct {
		name        string
		allocation  int
		parameters  float64
		interactive bool
		reason      string
	}{
		{"small allocation asks", threshold - 1, 32e9, true, ""},
		{"small allocation skips one-shot", threshold - 1, 32e9, false, "cannot approve"},
		{"small model asks", threshold, 5.2e9, true, ""},
		{"small model skips one-shot", threshold, 5.2e9, false, "cannot approve"},
		{"review failure asks", threshold, 32e9, true, "unavailable"},
		{"review failure skips one-shot", threshold, 32e9, false, "unavailable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/ps":
					json.NewEncoder(w).Encode(api.ProcessResponse{Models: []api.ProcessModelResponse{{Name: "writer:latest", ContextLength: tc.allocation}}})
				case "/api/chat":
					if tc.allocation < threshold || tc.parameters < agent.LocalReviewerMinParameters {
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
			s := taskSession{
				client:    api.NewClient(base, server.Client()),
				opts:      runOptions{Model: "writer"},
				allocated: threshold,
				info:      &api.ShowResponse{ModelInfo: map[string]any{"general.parameter_count": tc.parameters}},
			}
			s.setMode("auto")
			p := taskApproval{session: &s, next: skipApproval{}}
			human := taskApprovalPrompt{decision: agent.ApproveOnce}
			if tc.interactive {
				p.next = &human
			}
			req := agent.ApprovalRequest{Task: "test"}
			req.AddToolCall("1", "bash", "", map[string]any{"command": "go test"})
			got, err := p.PromptApproval(t.Context(), req)
			if err != nil || got.Allowed() != tc.interactive || (got.Decision == agent.DenyCalls) == tc.interactive {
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
