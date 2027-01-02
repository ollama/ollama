package agent

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func verifyToolCalls(name string, n int) api.ChatResponse {
	var calls []api.ToolCall
	for i := range n {
		calls = append(calls, api.ToolCall{ID: fmt.Sprintf("%s-%d", name, i), Function: api.ToolCallFunction{Name: name}})
	}
	return api.ChatResponse{Done: true, DoneReason: "stop", Message: api.Message{Role: "assistant", ToolCalls: calls}}
}

func verifyAnswer(text string) api.ChatResponse {
	return api.ChatResponse{Done: true, DoneReason: "stop", Message: api.Message{Role: "assistant", Content: text}}
}

func TestAutoVerifyThreshold(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
		calls   int
		done    bool
		reason  string
		want    bool
	}{
		{"disabled", false, 6, true, "stop", false},
		{"below", true, 4, true, "stop", false},
		{"five in one round", true, 5, true, "stop", true},
		{"legacy stop", true, 6, true, "", true},
		{"incomplete", true, 5, false, "", false},
		{"length", true, 5, true, "length", false},
		{"other stop", true, 5, true, "load", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			end := verifyAnswer("answer")
			end.Done, end.DoneReason = tc.done, tc.reason
			calls := verifyToolCalls("echo_tool", tc.calls)
			calls.Message.ToolCalls = append(calls.Message.ToolCalls, verifyToolCalls("unknown", 1).Message.ToolCalls...)
			client := &fakeClient{responses: [][]api.ChatResponse{
				{calls},
				{end},
				{{Message: api.Message{Content: "Verifica"}}, verifyAnswer("tion complete.")},
			}}
			sink := &recordingEventSink{}
			s := Session{Client: client, Tools: &Registry{}, EventSinks: []EventSink{sink}}
			s.Tools.Register(staticTool{})
			result, err := s.Run(t.Context(), RunOptions{Model: "writer", AutoVerify: tc.enabled, NewMessages: []api.Message{{Role: "user", Content: "check"}}})
			if err != nil || result.Status != RunStatusDone {
				t.Fatalf("result %v, err %v", result, err)
			}
			n := 0
			if tc.want {
				n = 1
			}
			if len(client.requests) != 2+n || countEvents(sink.events, EventVerificationStarted) != n || countEvents(sink.events, EventVerificationComplete) != n {
				t.Fatalf("unexpected verification: %d requests, events %+v", len(client.requests), sink.events)
			}
			if countEvents(sink.events, EventMessageDelta) != 1 || result.Messages[len(result.Messages)-1].Content != "answer" {
				t.Fatal("acknowledgement replaced or repeated the answer")
			}
		})
	}
}

func TestAutoVerifyContinuation(t *testing.T) {
	client := &fakeClient{responses: [][]api.ChatResponse{
		{verifyToolCalls("echo_tool", 2)},
		{verifyToolCalls("echo_tool", 3)},
		{verifyAnswer("First answer.")},
		{verifyToolCalls("approval_tool", 1)},
		{{Message: api.Message{Content: "Verifi"}}, verifyAnswer("ed a missing case and corrected it.")},
		{verifyAnswer("Next answer.")},
	}}
	var previews []api.ChatRequest
	sink := &recordingEventSink{}
	p := &recordingApprovalPrompter{}
	s := Session{
		Client: client, Tools: &Registry{}, ApprovalPrompter: p, EventSinks: []EventSink{sink},
		ReportRequest: func(_ context.Context, req api.ChatRequest) error { previews = append(previews, req); return nil },
	}
	called := false
	s.Tools.Register(staticTool{})
	s.Tools.Register(approvalTestTool{called: &called})
	opts := RunOptions{
		Model: "writer", AutoVerify: true, SystemPrompt: "original system", Think: &api.ThinkValue{Value: "high"},
		NewMessages: []api.Message{{Role: "user", Content: "Original task"}},
	}
	result, err := s.Run(t.Context(), opts)
	if err != nil || !called || result.Status != RunStatusDone || len(client.requests) != 5 || len(previews) != 5 {
		t.Fatalf("called=%v requests=%d previews=%d err=%v", called, len(client.requests), len(previews), err)
	}
	if len(p.requests) != 1 || p.requests[0].Task != "Original task" {
		t.Fatalf("reviewer received %+v", p.requests)
	}
	check := *client.requests[3]
	last := check.Messages[len(check.Messages)-1]
	if last.Role != "user" || last.Content != verificationReminder || check.Messages[len(check.Messages)-2].Content != "First answer." {
		t.Fatalf("wrong reminder placement: %+v", check.Messages)
	}
	check.Messages = check.Messages[:len(check.Messages)-1]
	if !reflect.DeepEqual(check, previews[3]) || check.Model != "writer" || check.Think.String() != "high" || check.Messages[0].Content != "original system" {
		t.Fatalf("model, settings or preview changed: %+v", check)
	}
	var answer strings.Builder
	for _, e := range sink.events {
		if delta, ok := e.Payload.(*MessageDelta); ok {
			answer.WriteString(delta.Content)
		}
	}
	if answer.String() != "First answer.Verified a missing case and corrected it." || countEvents(sink.events, EventVerificationStarted) != 1 || countEvents(sink.events, EventVerificationComplete) != 0 {
		t.Fatalf("lost correction or repeated verification: %q", answer.String())
	}
	opts.Messages = result.Messages
	opts.NewMessages = []api.Message{{Role: "user", Content: "Next"}}
	if _, err := s.Run(t.Context(), opts); err != nil || len(client.requests) != 6 {
		t.Fatalf("next turn: %v", err)
	}
	for i, req := range client.requests {
		reminders := 0
		for _, msg := range req.Messages {
			if msg.Content == verificationReminder {
				reminders++
			}
		}
		want := 0
		if i == 3 || i == 4 {
			want = 1
		}
		if reminders != want {
			t.Fatalf("request %d has %d reminders, want %d", i, reminders, want)
		}
		for _, msg := range previews[i].Messages {
			if msg.Content == verificationReminder {
				t.Fatalf("preview %d contains a reminder", i)
			}
		}
	}
}

func TestAutoVerifyRespectsLimits(t *testing.T) {
	for _, denied := range []bool{false, true} {
		client := &fakeClient{responses: [][]api.ChatResponse{{verifyToolCalls("echo_tool", 5)}}}
		opts := RunOptions{Model: "writer", AutoVerify: true, MaxToolRounds: 1, NewMessages: []api.Message{{Role: "user", Content: "check"}}}
		s := Session{Client: client, Tools: &Registry{}}
		s.Tools.Register(staticTool{})
		if denied {
			opts.MaxToolRounds = 0
			s.Tools.Register(approvalTestTool{})
			s.ApprovalPrompter = &recordingApprovalPrompter{results: []Approval{{Decision: DenyAndContinue}}}
			client.responses = append(client.responses, []api.ChatResponse{verifyToolCalls("approval_tool", 1)})
		}
		client.responses = append(client.responses, []api.ChatResponse{verifyAnswer("answer")})
		result, err := s.Run(t.Context(), opts)
		if err != nil || result.Status != RunStatusDone || len(client.requests) != len(client.responses) {
			t.Fatalf("denied=%t, requests=%d, result=%v, error %v", denied, len(client.requests), result, err)
		}
	}
}

func TestAutoVerifyAcrossCompaction(t *testing.T) {
	client := &fakeClient{responses: [][]api.ChatResponse{
		{verifyToolCalls("echo_tool", 5)},
		{verifyAnswer("First answer.")},
		{verifyToolCalls("echo_tool", 1)},
		{verifyAnswer(verificationAck)},
	}}
	compactor := &recordingCompactor{}
	s := Session{Client: client, Tools: &Registry{}, Compactor: compactor}
	s.Tools.Register(staticTool{})
	result, err := s.Run(t.Context(), RunOptions{Model: "writer", AutoVerify: true, NewMessages: []api.Message{{Role: "user", Content: "check"}}})
	if err != nil || result.Status != RunStatusDone || len(client.requests) != 4 {
		t.Fatalf("result %v, requests %d, error %v", result, len(client.requests), err)
	}
	messages := client.requests[3].Messages
	if messages[len(messages)-1].Content != verificationReminder {
		t.Fatalf("lost verification after compaction: %+v", messages)
	}
	for _, req := range compactor.requests {
		for _, msg := range req.Messages {
			if msg.Content == verificationReminder {
				t.Fatal("reminder leaked into compaction")
			}
		}
	}
}

func TestAutoVerifyNeedsContext(t *testing.T) {
	r := run{
		opts: RunOptions{AutoVerify: true}, executedTools: 5, latest: verifyAnswer("done"),
		assistant:     api.Message{Role: "assistant", Content: "done"},
		messages:      []api.Message{{Role: "user", Content: "task"}, {Role: "assistant", Content: "done"}},
		maxToolRounds: -1,
	}
	needed := r.budget.Estimate(append(slices.Clip(r.messages), api.Message{Role: "user", Content: verificationReminder})) + promptReserveTokens
	r.budget = NewPromptBudget(needed, 0.9, "", nil, "")
	if r.shouldVerify() {
		t.Fatal("started verification without space for output")
	}
	r.budget = NewPromptBudget(needed+1, 0.9, "", nil, "")
	if !r.shouldVerify() {
		t.Fatal("skipped verification with space for output")
	}
}

func TestAutoVerifyInterrupted(t *testing.T) {
	client := &scriptedClient{steps: []scriptedStep{
		{responses: []api.ChatResponse{verifyToolCalls("echo_tool", 5)}},
		{responses: []api.ChatResponse{verifyAnswer("answer")}},
		{responses: []api.ChatResponse{{Message: api.Message{Content: "Verification "}}}, err: context.Canceled},
	}}
	sink := &recordingEventSink{}
	s := Session{Client: client, Tools: &Registry{}, EventSinks: []EventSink{sink}}
	s.Tools.Register(staticTool{})
	result, err := s.Run(t.Context(), RunOptions{Model: "writer", AutoVerify: true, NewMessages: []api.Message{{Role: "user", Content: "check"}}})
	if err != nil || result.Status != RunStatusCanceled || result.Messages[len(result.Messages)-1].Content != "answer" {
		t.Fatalf("lost initial answer after cancellation: %+v, %v", result, err)
	}
	if countEvents(sink.events, EventMessageDelta) != 1 || countEvents(sink.events, EventVerificationComplete) != 0 {
		t.Fatal("interrupted verification emitted an acknowledgement")
	}
}

func TestAutoVerifyStops(t *testing.T) {
	for _, tc := range []struct {
		name string
		stop scriptedStep
		want RunStatus
	}{
		{"cancel", scriptedStep{err: context.Canceled}, RunStatusCanceled},
		{"error", scriptedStep{err: errors.New("bad request")}, ""},
		{"denial", scriptedStep{responses: []api.ChatResponse{verifyToolCalls("approval_tool", 1)}}, RunStatusDenied},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := &scriptedClient{steps: []scriptedStep{{responses: []api.ChatResponse{verifyToolCalls("echo_tool", 5)}}, tc.stop}}
			s := Session{Client: client, Tools: &Registry{}}
			s.Tools.Register(staticTool{})
			s.Tools.Register(approvalTestTool{})
			result, err := s.Run(t.Context(), RunOptions{Model: "writer", AutoVerify: true, NewMessages: []api.Message{{Role: "user", Content: "check"}}})
			if result.Status != tc.want || len(client.requests) != 2 || (err != nil) != (tc.want == "") {
				t.Fatalf("status=%s requests=%d err=%v", result.Status, len(client.requests), err)
			}
		})
	}
}

func TestAutoVerifyOverflowAfterInterjectAndCompaction(t *testing.T) {
	// 1. Model executes 5 tools (qualifies for AutoVerify).
	// 2. Mid-run interjection sets turnStart past the history and resets toolRounds=0.
	// 3. Model answers with high prompt token count, triggering compaction that shrinks r.messages below turnStart.
	// 4. Verification request hits context overflow and invokes recoverContext.
	// 5. Recovery compacts the history and verification completes cleanly.
	answer := verifyAnswer("All done.")
	answer.Metrics.PromptEvalCount = 12000
	client := &scriptedClient{steps: []scriptedStep{
		{responses: []api.ChatResponse{verifyToolCalls("echo_tool", 5)}},
		{responses: []api.ChatResponse{answer}},
		{responses: []api.ChatResponse{verifyAnswer("compacted history")}},
		{err: api.StatusError{StatusCode: 400, ErrorMessage: "context length exceeded"}},
		{responses: []api.ChatResponse{verifyAnswer("recovered summary")}},
		{responses: []api.ChatResponse{verifyAnswer(verificationAck)}},
	}}

	interjected := false
	s := Session{
		Client: client,
		Tools:  &Registry{},
		Compactor: &SimpleCompactor{
			Client: client,
			Options: CompactionOptions{
				ContextWindowTokens: 16000,
				KeepUserTurns:       1,
				Threshold:           0.5,
			},
		},
		Interject: func([]api.Message) []api.Message {
			if interjected {
				return nil
			}
			interjected = true
			return []api.Message{{Role: "user", Content: "also double check"}}
		},
	}
	s.Tools.Register(staticTool{})

	prior := make([]api.Message, 0, 6)
	for i := range 3 {
		prior = append(prior,
			api.Message{Role: "user", Content: fmt.Sprintf("earlier question %d %s", i, strings.Repeat("x", 150))},
			api.Message{Role: "assistant", Content: fmt.Sprintf("earlier answer %d %s", i, strings.Repeat("y", 150))},
		)
	}

	result, err := s.Run(t.Context(), RunOptions{
		Model:       "writer",
		AutoVerify:  true,
		Messages:    prior,
		NewMessages: []api.Message{{Role: "user", Content: "do work"}},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result.Status != RunStatusDone {
		t.Fatalf("status = %s, want %s", result.Status, RunStatusDone)
	}
	if len(client.requests) != len(client.steps) {
		t.Fatalf("requests = %d, want %d", len(client.requests), len(client.steps))
	}
	lastMessages := client.requests[len(client.requests)-1].Messages
	if lastMessages[len(lastMessages)-1].Content != verificationReminder {
		t.Fatalf("verification reminder missing after recovery: %+v", lastMessages)
	}
}

func TestRecoverContextAfterCompactionWithZeroTurnStart(t *testing.T) {
	// When runCompactionStep compacts with verifyAt == 0, r.turnStart is reset to 0.
	// A subsequent overflow recovery with !partial && toolRounds == 0 && verifyAt == 0
	// must fall back to compacting r.messages instead of slicing an empty history [:0].
	client := &scriptedClient{steps: []scriptedStep{
		{responses: []api.ChatResponse{verifyAnswer("compacted summary")}},
		{responses: []api.ChatResponse{verifyAnswer("recovered summary")}},
	}}
	s := &Session{
		Client: client,
		Compactor: &SimpleCompactor{
			Client: client,
			Options: CompactionOptions{
				ContextWindowTokens: 16000,
				KeepUserTurns:       1,
				Threshold:           0.5,
			},
		},
	}

	opts := RunOptions{
		Model:       "writer",
		AutoVerify:  false,
		NewMessages: []api.Message{{Role: "user", Content: "finish the task"}},
	}
	r := &run{
		session: s,
		runID:   "run-zero-turn-start",
		opts:    opts,
		budget:  s.PromptBudget(opts),
		messages: []api.Message{
			{Role: "user", Content: "earlier question " + strings.Repeat("x", 150)},
			{Role: "assistant", Content: "earlier answer " + strings.Repeat("y", 150)},
			{Role: "user", Content: "finish the task"},
			{Role: "assistant", Content: "working on it"},
		},
		turnStart: 2,
		latest: api.ChatResponse{
			Done:    true,
			Metrics: api.Metrics{PromptEvalCount: 12000},
		},
	}

	if err := r.runCompactionStep(t.Context()); err != nil {
		t.Fatalf("runCompactionStep error: %v", err)
	}
	if r.turnStart != 0 || r.verifyAt != 0 {
		t.Fatalf("after compaction: turnStart=%d verifyAt=%d, want 0 and 0", r.turnStart, r.verifyAt)
	}

	if !r.recoverContext(t.Context(), false) {
		t.Fatal("recoverContext failed when turnStart == 0 after compaction")
	}
	if len(client.requests) != 2 {
		t.Fatalf("requests = %d, want 2 (initial compaction + recovery compaction)", len(client.requests))
	}
	last := r.messages[len(r.messages)-1]
	if last.Role != "user" || !strings.Contains(last.Content, "finish the task") || !strings.Contains(last.Content, "Continue the current task from the summary.") {
		t.Fatalf("unexpected recovery turn message: %+v", last)
	}
}
