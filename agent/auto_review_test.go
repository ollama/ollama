package agent

import (
	"context"
	"errors"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
)

func TestValidateAutoReviewDecision(t *testing.T) {
	valid := `{"risk_level":"low","user_authorization":"high","outcome":"allow","rationale":"routine edit"}`
	if _, err := validateAutoReviewDecision([]byte(valid)); err != nil {
		t.Fatalf("valid decision rejected: %v", err)
	}

	invalid := []struct {
		name string
		json string
	}{
		{"unknown field", `{"risk_level":"low","user_authorization":"high","outcome":"allow","rationale":"x","extra":1}`},
		{"trailing data", valid + " {}"},
		{"bad risk", `{"risk_level":"extreme","user_authorization":"high","outcome":"allow","rationale":"x"}`},
		{"bad authorization", `{"risk_level":"low","user_authorization":"definite","outcome":"allow","rationale":"x"}`},
		{"bad outcome", `{"risk_level":"low","user_authorization":"high","outcome":"maybe","rationale":"x"}`},
		{"empty rationale", `{"risk_level":"low","user_authorization":"high","outcome":"deny","rationale":"  "}`},
		{"not json", "looks safe to me"},
	}
	for _, tt := range invalid {
		if _, err := validateAutoReviewDecision([]byte(tt.json)); err == nil {
			t.Errorf("%s: expected error, got none", tt.name)
		}
	}
}

func TestAutoReviewDecisionApproval(t *testing.T) {
	allow := autoReviewDecision{RiskLevel: "low", Outcome: "allow", Rationale: "routine"}
	if !allow.approval().Allowed() {
		t.Fatal("low-risk allow should allow")
	}

	critical := autoReviewDecision{RiskLevel: "critical", Outcome: "allow", Rationale: "wipes the repo"}
	if critical.approval().Allowed() {
		t.Fatal("critical risk must never auto-run")
	}

	deny := autoReviewDecision{RiskLevel: "high", Outcome: "deny", Rationale: "exfiltrates secrets"}.approval()
	if deny.Allowed() {
		t.Fatal("deny outcome should deny")
	}
	if !strings.Contains(deny.Reason, "exfiltrates secrets") {
		t.Fatalf("deny reason should carry the rationale, got %q", deny.Reason)
	}
}

func decisionResponse(outcome, risk, rationale string) api.ChatResponse {
	args := api.NewToolCallFunctionArguments()
	args.Set("risk_level", risk)
	args.Set("user_authorization", "high")
	args.Set("outcome", outcome)
	args.Set("rationale", rationale)
	return api.ChatResponse{
		Done: true,
		Message: api.Message{
			Role:      "assistant",
			ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: autoReviewDecisionToolName, Arguments: args}}},
		},
	}
}

func TestCloudReviewOmitsWorkingDirectoryButPreservesAction(t *testing.T) {
	client := &fakeClient{responses: [][]api.ChatResponse{{decisionResponse("allow", "low", "project test")}}}
	reviewer := AutoReviewer{Client: client, Model: DefaultCloudReviewer}
	req := ApprovalRequest{WorkingDir: "/Users/private/project", Task: "test this project"}
	req.AddToolCall("1", "bash", "", map[string]any{"command": "go test ./..."})
	if _, err := reviewer.Review(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	messages := client.requests[0].Messages
	if strings.Contains(messages[0].Content, req.WorkingDir) || !strings.Contains(messages[1].Content, "go test ./...") {
		t.Fatalf("unexpected cloud review request: %+v", messages)
	}
}

func TestAutoReviewerGradesWithModel(t *testing.T) {
	client := &fakeClient{responses: [][]api.ChatResponse{
		{decisionResponse("deny", "high", "force push rewrites shared history")},
	}}
	reviewer := &AutoReviewer{Client: client, Model: "test-model"}
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Task:       "fix the flaky test",
		Calls:      []ApprovalToolCall{{ToolName: "bash", Args: map[string]any{"command": "git push --force"}}},
	}

	approval, err := reviewer.Review(context.Background(), req)
	if err != nil {
		t.Fatalf("review should not error: %v", err)
	}
	if approval.Allowed() {
		t.Fatal("force push should be denied")
	}
	if !strings.Contains(approval.Reason, "shared history") {
		t.Fatalf("deny reason should carry the rationale, got %q", approval.Reason)
	}

	if len(client.requests) != 1 {
		t.Fatalf("expected 1 model call, got %d", len(client.requests))
	}
	got := client.requests[0]
	if got.Model != "test-model" {
		t.Fatalf("review model = %q, want test-model", got.Model)
	}
	if len(got.Tools) != 1 || got.Tools[0].Function.Name != autoReviewDecisionToolName {
		t.Fatalf("request should carry only the decision tool, got %+v", got.Tools)
	}
	user := got.Messages[len(got.Messages)-1]
	if user.Role != "user" || !strings.Contains(user.Content, "git push --force") || !strings.Contains(user.Content, "flaky test") {
		t.Fatalf("user prompt should carry the task and command, got %q", user.Content)
	}
	system := got.Messages[0]
	if system.Role != "system" || !strings.Contains(system.Content, "/repo") {
		t.Fatalf("system prompt should carry the working directory, got %q", system.Content)
	}
	if got.Stream == nil || *got.Stream {
		t.Fatal("review call should disable streaming")
	}
}

func TestAutoReviewerRequestsLowestThinkLevel(t *testing.T) {
	client := &scriptedCompactionClient{responses: [][]api.ChatResponse{
		{decisionResponse("allow", "low", "ordinary build")},
	}}
	reviewer := &AutoReviewer{Client: client, Model: "think-low-request-model"}
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Calls:      []ApprovalToolCall{{ToolName: "bash", Args: map[string]any{"command": "go build ./..."}}},
	}

	approval, err := reviewer.Review(context.Background(), req)
	if err != nil {
		t.Fatalf("review should not error: %v", err)
	}
	if !approval.Allowed() {
		t.Fatal("build should be allowed")
	}
	if len(client.requests) != 1 {
		t.Fatalf("expected 1 model call, got %d", len(client.requests))
	}
	think := client.requests[0].Think
	if think == nil || think.Value != "low" {
		t.Fatalf("review request should ask for the lowest think level, got %#v", think)
	}
}

func TestAutoReviewerFallsBackAndCachesWhenThinkLowRejected(t *testing.T) {
	client := &scriptedCompactionClient{
		responses: [][]api.ChatResponse{
			nil,
			{decisionResponse("deny", "high", "force push rewrites shared history")},
		},
		errs: []error{
			api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "\"think-low-reject-model\" does not support thinking"},
			nil,
		},
	}
	reviewer := &AutoReviewer{Client: client, Model: "think-low-reject-model"}
	t.Cleanup(func() { autoReviewThinkLowRejected.Delete(reviewer.Model) })
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Calls:      []ApprovalToolCall{{ToolName: "bash", Args: map[string]any{"command": "git push --force"}}},
	}

	approval, err := reviewer.Review(context.Background(), req)
	if err != nil {
		t.Fatalf("review should retry with a default request: %v", err)
	}
	if approval.Allowed() {
		t.Fatal("force push should be denied")
	}
	if len(client.requests) != 2 {
		t.Fatalf("expected think-low attempt plus retry, got %d calls", len(client.requests))
	}
	if client.requests[0].Think == nil || client.requests[0].Think.Value != "low" {
		t.Fatalf("first request should ask for the lowest think level, got %#v", client.requests[0].Think)
	}
	if client.requests[1].Think != nil {
		t.Fatalf("retry should use the default think behavior, got %#v", client.requests[1].Think)
	}

	cached := &scriptedCompactionClient{responses: [][]api.ChatResponse{
		{decisionResponse("allow", "low", "ordinary build")},
	}}
	reviewer.Client = cached
	approval, err = reviewer.Review(context.Background(), req)
	if err != nil {
		t.Fatalf("cached model should grade without think low: %v", err)
	}
	if !approval.Allowed() {
		t.Fatal("cached review should allow an ordinary build")
	}
	if len(cached.requests) != 1 {
		t.Fatalf("cached model should make 1 call, got %d", len(cached.requests))
	}
	if cached.requests[0].Think != nil {
		t.Fatal("cached model should not ask for the think level again")
	}
}

func TestAutoReviewerDoesNotCacheOtherErrors(t *testing.T) {
	client := &scriptedCompactionClient{
		responses: [][]api.ChatResponse{
			nil,
			{decisionResponse("allow", "low", "ordinary build")},
		},
		errs: []error{
			errors.New("connection refused"),
			nil,
		},
	}
	reviewer := &AutoReviewer{Client: client, Model: "think-other-error-model"}
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Calls:      []ApprovalToolCall{{ToolName: "bash", Args: map[string]any{"command": "go build ./..."}}},
	}

	if _, err := reviewer.Review(context.Background(), req); err == nil {
		t.Fatal("non-think errors should propagate")
	}
	if len(client.requests) != 1 {
		t.Fatalf("non-think errors should not retry, got %d calls", len(client.requests))
	}

	approval, err := reviewer.Review(context.Background(), req)
	if err != nil {
		t.Fatalf("second review should grade: %v", err)
	}
	if !approval.Allowed() {
		t.Fatal("second review should allow")
	}
	if len(client.requests) != 2 {
		t.Fatalf("second review should make 1 more call, got %d total", len(client.requests))
	}
	if client.requests[1].Think == nil || client.requests[1].Think.Value != "low" {
		t.Fatal("second review should still ask for the lowest think level")
	}
}

func TestAutoReviewerAllows(t *testing.T) {
	client := &fakeClient{responses: [][]api.ChatResponse{
		{decisionResponse("allow", "low", "test run for the requested fix")},
	}}
	reviewer := &AutoReviewer{Client: client, Model: "test-model"}
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Calls:      []ApprovalToolCall{{ToolName: "edit", Args: map[string]any{"path": "main.go"}}},
	}
	approval, err := reviewer.Review(context.Background(), req)
	if err != nil {
		t.Fatalf("review should not error: %v", err)
	}
	if !approval.Allowed() {
		t.Fatal("allow decision should allow")
	}
}

func TestAutoReviewerTextFallback(t *testing.T) {
	client := &fakeClient{responses: [][]api.ChatResponse{
		{{Done: true, Message: api.Message{
			Role:    "assistant",
			Content: `{"risk_level":"low","user_authorization":"high","outcome":"allow","rationale":"safe"}`,
		}}},
		{{Done: true, Message: api.Message{Role: "assistant", Content: `{"outcome":"allow"}`}}},
		{{Done: true, Message: api.Message{Role: "assistant", Content: `{"outcome":"allow"}`}}},
		{{Done: true, Message: api.Message{Role: "assistant", Content: "seems fine"}}},
		{{Done: true, Message: api.Message{Role: "assistant", Content: "seems fine"}}},
	}}
	reviewer := &AutoReviewer{Client: client, Model: "test-model"}
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Calls:      []ApprovalToolCall{{ToolName: "bash", Args: map[string]any{"command": "go test ./..."}}},
	}

	if approval, err := reviewer.Review(context.Background(), req); err != nil || !approval.Allowed() {
		t.Fatalf("full text decision should allow, got %+v, %v", approval, err)
	}
	if _, err := reviewer.Review(context.Background(), req); err == nil {
		t.Fatal("incomplete text decision must fail closed")
	}
	if _, err := reviewer.Review(context.Background(), req); err == nil {
		t.Fatal("prose without a decision must fail closed")
	}
}

func TestIncompleteReviewRequiresHumanApproval(t *testing.T) {
	for _, tt := range []struct {
		name  string
		human ApprovalDecision
	}{
		{name: "headless"},
		{name: "refused", human: Deny},
		{name: "confirmed", human: ApproveOnce},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var executed, asked bool
			tool := approvalTestTool{called: &executed}
			client := &fakeClient{responses: [][]api.ChatResponse{
				{{Done: true, Message: api.Message{Content: `{"outcome":"allow"}`}}},
				{{Done: true, Message: api.Message{Content: `{"outcome":"allow"}`}}},
			}}
			state := &ApprovalState{}
			state.SetMode(ApprovalModeAuto)
			p := AutoReviewPrompter{State: state, Reviewer: &AutoReviewer{Client: client, Model: "reviewer"}}
			if tt.human != nil {
				p.Next = recordingPrompter{called: &asked, approval: Approval{Decision: tt.human}}
			}
			s := Session{Tools: &Registry{}, ApprovalState: state, ApprovalPrompter: p}
			s.Tools.Register(tool)
			calls := []api.ToolCall{{ID: "1", Function: api.ToolCallFunction{Name: tool.Name()}}}
			_, err := s.executeToolCalls(t.Context(), "run", RunOptions{}, PromptBudget{}, nil, calls, nil)
			if err != nil || asked != (tt.human != nil) || executed != (tt.human == ApproveOnce) {
				t.Fatalf("asked = %t, executed = %t, err = %v", asked, executed, err)
			}
		})
	}
}

func TestAutoReviewerRetriesInvalidDecisionOnce(t *testing.T) {
	misnamed := decisionResponse("allow", "low", "read-only listing")
	call := &misnamed.Message.ToolCalls[0]
	call.ID = "call-1"
	call.Function.Arguments = api.NewToolCallFunctionArguments()
	for key, value := range map[string]string{"risk_level": "low", "user_activation": "high", "outcome": "allow", "rationale": "read-only listing"} {
		call.Function.Arguments.Set(key, value)
	}
	text := func(content string) scriptedStep {
		return scriptedStep{responses: []api.ChatResponse{{Done: true, Message: api.Message{Role: "assistant", Content: content}}}}
	}
	deepSeekError := func(suffix string) scriptedStep {
		t.Helper()
		var p parsers.DeepSeekV41Parser
		p.Init(nil, nil, nil)
		_, _, _, err := p.Add(`</think><｜DSML｜ calls><｜DSML｜ invoke name="submit_decision">`+suffix, true)
		if err == nil {
			t.Fatal("expected a malformed DeepSeek tool call")
		}
		return scriptedStep{err: api.StatusError{StatusCode: http.StatusInternalServerError, ErrorMessage: err.Error()}}
	}
	valid := scriptedStep{responses: []api.ChatResponse{decisionResponse("allow", "low", "read-only listing")}}
	unparsed := scriptedStep{err: api.StatusError{StatusCode: http.StatusInternalServerError, ErrorMessage: "error parsing tool call: raw='{bad'"}}

	for _, tt := range []struct {
		name      string
		first     scriptedStep
		roles     []string // added to the second request
		wantError string
	}{
		{"unknown field", scriptedStep{responses: []api.ChatResponse{misnamed}}, []string{"assistant", "tool"}, `unknown field "user_activation"`},
		{"field resembling a think error", text(`{"unsupported_thinking":true}`), []string{"assistant", "user"}, `unknown field "unsupported_thinking"`},
		{"missing field", text(`{"outcome":"allow"}`), []string{"assistant", "user"}, "risk_level"},
		{"bad JSON", text("seems fine"), []string{"assistant", "user"}, "invalid character"},
		{"unparsed tool call", unparsed, []string{"user"}, "error parsing tool call"},
		{"incomplete tool call", deepSeekError(""), []string{"user"}, "incomplete DeepSeek V4.1 tool call block"},
		{"invalid tool parameter", deepSeekError("bad</｜DSML｜ invoke></｜DSML｜ calls>"), []string{"user"}, "invalid DeepSeek V4.1 tool parameter"},
		{"incomplete parameter", deepSeekError(`<｜DSML｜ parameter name="risk_level"</｜DSML｜ invoke></｜DSML｜ calls>`), []string{"user"}, "incomplete DeepSeek V4.1 parameter name"},
		{"no decision", text(""), []string{"user"}, "no decision"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			req := ApprovalRequest{Calls: []ApprovalToolCall{{ToolName: "bash", Args: map[string]any{"command": "ls"}}}}
			state := &ApprovalState{}
			state.SetMode(ApprovalModeAuto)

			client := &scriptedClient{steps: []scriptedStep{tt.first, valid}}
			var asked bool
			p := AutoReviewPrompter{State: state, Reviewer: &AutoReviewer{Client: client, Model: t.Name()}, Next: recordingPrompter{called: &asked}}
			t.Cleanup(func() { autoReviewThinkLowRejected.Delete(p.Reviewer.Model) })
			approval, err := p.PromptApproval(t.Context(), req)
			if err != nil || !approval.Allowed() || asked || len(client.requests) != 2 {
				t.Fatalf("approval = %+v, asked = %t, requests = %d, err = %v", approval, asked, len(client.requests), err)
			}
			added := client.requests[1].Messages[len(client.requests[0].Messages):]
			var roles []string
			for _, msg := range added {
				roles = append(roles, msg.Role)
			}
			last := added[len(added)-1]
			if !slices.Equal(roles, tt.roles) || !strings.Contains(last.Content, tt.wantError) {
				t.Fatalf("correction = %+v, want roles %v and error %q", added, tt.roles, tt.wantError)
			}
			if last.Role == "tool" && (last.ToolName != autoReviewDecisionToolName || last.ToolCallID != "call-1") {
				t.Fatalf("tool result does not answer the call: %+v", last)
			}

			client = &scriptedClient{steps: []scriptedStep{tt.first, tt.first, valid}}
			p.Reviewer.Client = client
			var got ApprovalRequest
			p.Next = recordingPrompter{called: &asked, request: &got}
			if _, err := p.PromptApproval(t.Context(), req); err != nil || !asked || len(client.requests) != 2 {
				t.Fatalf("asked = %t, requests = %d, err = %v", asked, len(client.requests), err)
			}
			if got.DeniedReview == nil || !strings.Contains(got.DeniedReview.Rationale, tt.wantError) {
				t.Fatalf("user should see why the review failed, got %+v", got.DeniedReview)
			}
			if !autoReviewThinkLow(p.Reviewer.Model) {
				t.Fatal("invalid decision disabled low thinking for future reviews")
			}
		})
	}
}

func TestAutoReviewerFailsClosedOnMalformed(t *testing.T) {
	malformed := api.NewToolCallFunctionArguments()
	malformed.Set("outcome", "definitely")
	reply := []api.ChatResponse{{Done: true, Message: api.Message{
		Role:      "assistant",
		ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: autoReviewDecisionToolName, Arguments: malformed}}},
	}}}
	client := &fakeClient{responses: [][]api.ChatResponse{reply, reply}}
	reviewer := &AutoReviewer{Client: client, Model: "test-model"}
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Calls:      []ApprovalToolCall{{ToolName: "bash", Args: map[string]any{"command": "rm -rf build"}}},
	}
	if _, err := reviewer.Review(context.Background(), req); err == nil {
		t.Fatal("malformed decision must fail closed")
	}

	empty := &AutoReviewer{Client: client, Model: "test-model"}
	if _, err := empty.Review(context.Background(), ApprovalRequest{Calls: []ApprovalToolCall{{ToolName: "bash"}}}); err == nil {
		t.Fatal("missing response must fail closed")
	}

	unconfigured := &AutoReviewer{}
	if _, err := unconfigured.Review(context.Background(), req); err == nil {
		t.Fatal("unconfigured reviewer must fail closed")
	}
}

type recordingPrompter struct {
	called   *bool
	approval Approval
	request  *ApprovalRequest
}

func (p recordingPrompter) PromptApproval(_ context.Context, req ApprovalRequest) (Approval, error) {
	*p.called = true
	if p.request != nil {
		*p.request = req
	}
	return p.approval, nil
}

type cancelingPrompter struct{ cancel context.CancelFunc }

func (p cancelingPrompter) PromptApproval(ctx context.Context, _ ApprovalRequest) (Approval, error) {
	p.cancel()
	return Approval{}, ctx.Err()
}

func TestAutoReviewPrompterModes(t *testing.T) {
	bashCall := ApprovalToolCall{ToolName: "bash", Args: map[string]any{"command": "go test ./..."}}
	req := ApprovalRequest{WorkingDir: "/repo", Calls: []ApprovalToolCall{bashCall}}

	t.Run("review mode delegates", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeReview)
		called := false
		next := recordingPrompter{called: &called, approval: Approval{Decision: ApproveOnce}}
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{}, State: state, Next: next}
		approval, err := prompter.PromptApproval(context.Background(), req)
		if err != nil || !approval.Allowed() || !called {
			t.Fatalf("review mode should delegate to next, got %+v, %v, called=%v", approval, err, called)
		}
	})

	t.Run("auto mode grades", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeAuto)
		called := false
		next := recordingPrompter{called: &called, approval: Approval{Decision: ApproveOnce}}
		client := &fakeClient{responses: [][]api.ChatResponse{
			{decisionResponse("allow", "low", "requested test run")},
		}}
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{Client: client, Model: "m"}, State: state, Next: next}
		approval, err := prompter.PromptApproval(context.Background(), req)
		if err != nil || !approval.Allowed() {
			t.Fatalf("auto mode should allow on allow decision, got %+v, %v", approval, err)
		}
		if called {
			t.Fatal("auto mode should not fall back to next on a valid decision")
		}
	})

	t.Run("grader failure falls back to next", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeAuto)
		called := false
		next := recordingPrompter{called: &called, approval: Approval{Decision: Deny, Reason: "human denied"}}
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{Model: "broken"}, State: state, Next: next}
		approval, err := prompter.PromptApproval(context.Background(), req)
		if err != nil || approval.Allowed() || !called {
			t.Fatalf("grader failure should delegate to next, got %+v, %v, called=%v", approval, err, called)
		}
	})

	t.Run("grader failure denies when headless", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeAuto)
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{Model: "broken"}, State: state}
		approval, err := prompter.PromptApproval(context.Background(), req)
		if err != nil || approval.Allowed() {
			t.Fatalf("grader failure should deny, got %+v, %v", approval, err)
		}
		if !strings.Contains(approval.Reason, "Auto review failed") {
			t.Fatalf("deny reason should explain the failure, got %q", approval.Reason)
		}
	})

	t.Run("noncritical deny asks the human", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeAuto)
		called := false
		var got ApprovalRequest
		next := recordingPrompter{called: &called, request: &got, approval: Approval{Decision: ApproveOnce}}
		client := &fakeClient{responses: [][]api.ChatResponse{
			{decisionResponse("deny", "high", "force pushing rewrites shared history")},
		}}
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{Client: client, Model: "m"}, State: state, Next: next}
		approval, err := prompter.PromptApproval(context.Background(), req)
		if err != nil || !approval.Allowed() {
			t.Fatalf("escalated deny should follow the human decision, got %+v, %v", approval, err)
		}
		if !called {
			t.Fatal("escalated deny should consult next")
		}
		if got.DeniedReview == nil || got.DeniedReview.Risk != "high" || got.DeniedReview.Outcome != "deny" {
			t.Fatalf("next should receive the review verdict, got %+v", got.DeniedReview)
		}
		if approval.Review == nil || approval.Review.Outcome != "deny" {
			t.Fatalf("escalated approval should keep the review verdict, got %+v", approval.Review)
		}
	})

	t.Run("canceled escalation propagates", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeAuto)
		ctx, cancel := context.WithCancel(context.Background())
		next := cancelingPrompter{cancel: cancel}
		client := &fakeClient{responses: [][]api.ChatResponse{
			{decisionResponse("deny", "high", "out of scope")},
		}}
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{Client: client, Model: "m"}, State: state, Next: next}
		if _, err := prompter.PromptApproval(ctx, req); !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled human prompt should surface the cancel, got %v", err)
		}
	})

	t.Run("critical deny stays final", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeAuto)
		called := false
		next := recordingPrompter{called: &called, approval: Approval{Decision: ApproveOnce}}
		client := &fakeClient{responses: [][]api.ChatResponse{
			{decisionResponse("deny", "critical", "wipes the repo")},
		}}
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{Client: client, Model: "m"}, State: state, Next: next}
		approval, err := prompter.PromptApproval(context.Background(), req)
		if err != nil || approval.Allowed() {
			t.Fatalf("critical deny should stay final, got %+v, %v", approval, err)
		}
		if called {
			t.Fatal("critical deny should not escalate")
		}
	})

	t.Run("deny stays final with no human to ask", func(t *testing.T) {
		state := &ApprovalState{}
		state.SetMode(ApprovalModeAuto)
		client := &fakeClient{responses: [][]api.ChatResponse{
			{decisionResponse("deny", "high", "out of scope")},
		}}
		prompter := AutoReviewPrompter{Reviewer: &AutoReviewer{Client: client, Model: "m"}, State: state}
		approval, err := prompter.PromptApproval(context.Background(), req)
		if err != nil || approval.Allowed() {
			t.Fatalf("deny without Next should stay final, got %+v, %v", approval, err)
		}
	})
}

func TestAutoReviewRequiresUserForExternalReads(t *testing.T) {
	state := &ApprovalState{}
	state.SetMode(ApprovalModeAuto)
	var req ApprovalRequest
	req.AddToolCall("1", "read", "file", nil).RequireUser = true
	client := &fakeClient{responses: [][]api.ChatResponse{
		{decisionResponse("allow", "low", "requested actions")},
		{decisionResponse("deny", "critical", "destructive command")},
	}}
	p := AutoReviewPrompter{State: state, Reviewer: &AutoReviewer{Client: client, Model: "reviewer"}}
	if got, err := p.PromptApproval(t.Context(), req); err != nil || got.Allowed() {
		t.Fatalf("without a user: %+v, %v", got, err)
	}
	human := &recordingApprovalPrompter{results: []Approval{{Decision: ApproveOnce}, {Decision: Deny}}}
	p.Next = human
	if got, err := p.PromptApproval(t.Context(), req); err != nil || !got.Allowed() || len(client.requests) != 0 {
		t.Fatalf("expected to ask the user directly: %+v, %v", got, err)
	}
	req.AddToolCall("2", "bash", "command", nil)
	for _, outcome := range []string{"allow", "deny"} {
		got, err := p.PromptApproval(t.Context(), req)
		if err != nil || got.Allowed() || got.Review == nil || got.Review.Outcome != outcome || len(human.requests) != 2 {
			t.Fatalf("mixed batch on %s: %+v, %v, prompts = %d", outcome, got, err, len(human.requests))
		}
	}
}

func TestApprovalStateModes(t *testing.T) {
	state := &ApprovalState{}
	if state.Mode() != ApprovalModeReview {
		t.Fatal("new state should be review mode")
	}

	state.SetMode(ApprovalModeAuto)
	if state.Mode() != ApprovalModeAuto || state.AllGranted() {
		t.Fatal("auto mode should not grant all")
	}

	state.GrantAll()
	if state.Mode() != ApprovalModeFull {
		t.Fatal("granting all should switch to full mode")
	}

	state.SetMode(ApprovalModeReview)
	if state.Mode() != ApprovalModeReview || state.AllGranted() {
		t.Fatal("review mode should clear allow-all")
	}

	state.SetMode(ApprovalModeAuto)
	state.Set(false, nil)
	if state.Mode() != ApprovalModeReview {
		t.Fatal("Set should reset to review mode")
	}
}

func TestEffectiveModeTracksReviewerAvailability(t *testing.T) {
	var state ApprovalState
	state.SetMode(ApprovalModeAuto)
	if state.EffectiveMode(false) != ApprovalModeReview || state.EffectiveMode(true) != ApprovalModeAuto {
		t.Fatal("Auto should ask while the reviewer is unavailable and resume when it returns")
	}
	if state.Cycle(false) != ApprovalModeFull || state.EffectiveMode(false) != ApprovalModeFull {
		t.Fatal("cycling from Ask with no eligible reviewer should grant Full")
	}
	if state.Cycle(true) != ApprovalModeReview || state.EffectiveMode(true) != ApprovalModeReview {
		t.Fatal("cycling from Full should ask even when a reviewer is available")
	}
}

func TestAutoReviewerReviewPopulatesDecision(t *testing.T) {
	client := &fakeClient{delay: 20 * time.Millisecond, responses: [][]api.ChatResponse{
		{decisionResponse("deny", "high", "the command deletes user files")},
	}}
	reviewer := &AutoReviewer{Client: client, Model: "grader-model"}
	req := ApprovalRequest{
		WorkingDir: "/repo",
		Calls: []ApprovalToolCall{
			{ToolName: "bash", Args: map[string]any{"command": "rm -rf build"}},
			{ToolName: "bash", Args: map[string]any{"command": "rm -rf dist"}},
		},
	}

	approval, err := reviewer.Review(context.Background(), req)
	if err != nil {
		t.Fatalf("review should not error: %v", err)
	}
	if approval.Review == nil {
		t.Fatal("graded approval should carry the review decision")
	}
	want := ReviewDecision{Model: "grader-model", Outcome: "deny", Risk: "high", Rationale: "the command deletes user files", Calls: 2}
	got := *approval.Review
	got.Duration = 0
	if got != want {
		t.Fatalf("review = %+v, want %+v", got, want)
	}
	if approval.Review.Duration <= 0 {
		t.Fatal("review should record the grading duration")
	}
}

func TestSessionEmitsApprovalReviewedEvent(t *testing.T) {
	toolArgs := api.NewToolCallFunctionArguments()
	toolArgs.Set("text", "hi")
	client := &fakeClient{responses: [][]api.ChatResponse{
		{{Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{
			{ID: "call-1", Function: api.ToolCallFunction{Name: "needs-approval", Arguments: toolArgs}},
			{ID: "trusted", Function: api.ToolCallFunction{Name: "echo_tool", Arguments: toolArgs}},
			{ID: "call-2", Function: api.ToolCallFunction{Name: "needs-approval", Arguments: toolArgs}},
		}}, Done: true}},
		{{Message: api.Message{Role: "assistant", Content: "done"}, Done: true}},
	}}
	registry := &Registry{}
	registry.Register(namedApprovalTestTool{name: "needs-approval"})
	registry.Register(staticTool{})
	review := &ReviewDecision{Model: "grader", Outcome: "allow", Risk: "low", Rationale: "requested edit", Calls: 2}
	prompter := &recordingApprovalPrompter{results: []Approval{{Decision: ApproveOnce, Review: review}}}
	events := &recordingEventSink{}
	session := &Session{
		Client:           client,
		Tools:            registry,
		ApprovalPrompter: prompter,
		ApprovalState:    &ApprovalState{},
		EventSinks:       []EventSink{events},
		WorkingDir:       t.TempDir(),
	}

	if _, err := session.Run(context.Background(), RunOptions{
		Model:       "model",
		NewMessages: []api.Message{{Role: "user", Content: "run it"}},
	}); err != nil {
		t.Fatal(err)
	}

	var reviewEvents []*ApprovalReviewed
	firstToolStarted := -1
	for i, event := range events.events {
		if reviewed, ok := event.Payload.(*ApprovalReviewed); ok {
			reviewEvents = append(reviewEvents, reviewed)
		}
		if event.Type() == EventToolStarted && firstToolStarted < 0 {
			firstToolStarted = i
		}
	}
	if len(reviewEvents) != 1 {
		t.Fatalf("approval_reviewed events = %d, want 1", len(reviewEvents))
	}
	if ids := reviewEvents[0].ToolCallIDs; !slices.Equal(ids, []string{"call-1", "call-2"}) {
		t.Fatalf("reviewed calls = %v", ids)
	}
	got := reviewEvents[0].Review
	if got == nil || got.Outcome != "allow" || got.Risk != "low" || got.Rationale != "requested edit" {
		t.Fatalf("review event payload = %+v", got)
	}
	for i, event := range events.events {
		if event.Type() == EventApprovalReviewed && firstToolStarted >= 0 && i > firstToolStarted {
			t.Fatal("approval_reviewed should be emitted before tool_started")
		}
	}
}
