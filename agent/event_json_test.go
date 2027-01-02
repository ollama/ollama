package agent

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestEventWireFormat(t *testing.T) {
	// Fixtures use the flat protocol consumed by existing event listeners.
	for _, tc := range []struct {
		name   string
		fields string
		want   EventPayload
	}{
		{"message_delta", `"content":"hello"`, &MessageDelta{Content: "hello"}},
		{"thinking_delta", `"thinking":"thinking"`, &ThinkingDelta{Thinking: "thinking"}},
		{"tool_call_detected", "", &ToolCallDetected{}},
		{"tool_output", `"toolCallId":"a","toolName":"bash","content":"one"`, &ToolOutput{ToolCallID: "a", ToolName: "bash", Content: "one"}},
		{"tool_started", `"toolCallId":"a","workingDir":"/work","toolStatus":"running"`, &ToolStarted{ToolCallID: "a", WorkingDir: "/work", ToolStatus: ToolStatusRunning}},
		{"tool_finished", `"toolCallId":"a","toolStatus":"denied","error":"declined","args":{"path":"file"}`, &ToolFinished{ToolCallID: "a", ToolStatus: ToolStatusDenied, Error: "declined", Args: map[string]any{"path": "file"}}},
		{"compaction_started", `"compactionTrigger":"force"`, &CompactionStarted{CompactionTrigger: CompactionTriggerForce}},
		{"compaction_progress", `"tokens":8`, &CompactionProgress{Tokens: 8}},
		{"compacted", `"content":"summary"`, &Compacted{Content: "summary"}},
		{"compacted", `"content":"summary","beforeTokens":5000,"afterTokens":800,"keptTurns":2`, &Compacted{Content: "summary", CompactionStats: CompactionStats{BeforeTokens: 5000, AfterTokens: 800, KeptTurns: 2}}},
		{"compaction_skipped", `"content":"short chat"`, &CompactionSkipped{Content: "short chat"}},
		{"verification_started", "", &VerificationStarted{}},
		{"verification_complete", "", &VerificationComplete{}},
		{"run_finished", `"status":"canceled"`, &RunFinished{Status: RunStatusCanceled}},
		{"error", `"error":"disconnected"`, &RunError{Error: "disconnected"}},
		{"metrics", "", &MetricsEvent{}},
		{"approval_reviewed", `"review":{"outcome":"deny","risk":"critical"}`, &ApprovalReviewed{Review: &ReviewDecision{Outcome: "deny", Risk: "critical"}}},
		{"approval_reviewed", `"review":{"outcome":"allow","risk":"low","rationale":"requested"},"toolCallIds":["a","c"]`, &ApprovalReviewed{Review: &ReviewDecision{Outcome: "allow", Risk: "low", Rationale: "requested"}, ToolCallIDs: []string{"a", "c"}}},
		{"model_retry", `"attempt":1,"retryDelayMs":50,"error":"busy"`, &ModelRetry{Attempt: 1, RetryDelayMs: 50, Error: "busy"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wire := `{"type":"` + tc.name + `","runId":"run","chatId":"chat","model":"writer"`
			if tc.fields != "" {
				wire += "," + tc.fields
			}
			wire += "}"
			want := Event{EventMetadata: EventMetadata{RunID: "run", ChatID: "chat", Model: "writer"}, Payload: tc.want}
			var decoded Event
			if err := json.Unmarshal([]byte(wire), &decoded); err != nil || !reflect.DeepEqual(decoded, want) {
				t.Fatalf("decoded %+v, want %+v, error %v", decoded, want, err)
			}
			encoded, err := json.Marshal(want)
			if err != nil {
				t.Fatal(err)
			}
			var actual, expected map[string]any
			if err := json.Unmarshal(encoded, &actual); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal([]byte(wire), &expected); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(actual, expected) {
				t.Fatalf("wire = %s, want %s", encoded, wire)
			}
		})
	}
}

func TestToolEventNumbers(t *testing.T) {
	for _, kind := range []EventType{EventToolStarted, EventToolFinished} {
		wire := `{"type":"` + string(kind) + `","args":{"id":9007199254740993,"values":[1.99999999999999999,1e-400,1e400]}}`
		var event Event
		if err := json.Unmarshal([]byte(wire), &event); err != nil {
			t.Fatal(err)
		}
		got, err := json.Marshal(event)
		if err != nil || string(got) != wire {
			t.Errorf("round trip got %s, %v, want %s", got, err, wire)
		}
	}
}

func TestInvalidEventDoesNotReplaceDecodedValue(t *testing.T) {
	prior := Event{Payload: &MessageDelta{Content: "previous"}}
	for _, input := range []string{`{}`, `{"type":"unknown"}`, `{"type":"compaction_progress","tokens":"invalid"}`} {
		got := prior
		if err := json.Unmarshal([]byte(input), &got); err == nil || got.Payload != prior.Payload {
			t.Fatalf("unmarshal %s = %+v, error %v", input, got, err)
		}
	}
	for _, payload := range []EventPayload{nil, (*MessageDelta)(nil)} {
		if _, err := json.Marshal(Event{Payload: payload}); err == nil {
			t.Fatal("missing event payload serialized successfully")
		}
	}
}
