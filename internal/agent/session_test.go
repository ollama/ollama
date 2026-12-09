package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"testing"
)

func TestReviewerOverride(t *testing.T) {
	for _, tc := range []struct{ input, want string }{
		{"", ""},
		{"deepseek-v4.1-flash:cloud", "deepseek-v4.1-flash"},
		{"glm-5.3", "glm-5.3"},
	} {
		if got, err := reviewerOverride(tc.input); got != tc.want || err != nil {
			t.Errorf("reviewerOverride(%q) = %q, %v, want %q", tc.input, got, err, tc.want)
		}
	}
}

func TestInteractiveModelID(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		remote     bool
	}{
		{"inkling-2-mini:latest", "inkling-2-mini:local", false},
		{"org/gemma:31b", "org/gemma:31b:local", false},
		{"gemma:31b:local", "gemma:31b:local", false},
		{"cloud/org/gemma:31b", "org/gemma:31b:cloud", false},
		{"alias:latest", "alias:cloud", true},
	} {
		if got := interactiveModelID(tc.name, tc.remote); got != tc.want {
			t.Errorf("interactiveModelID(%q, %t) = %q, want %q", tc.name, tc.remote, got, tc.want)
		}
	}
}

func TestCloudModelID(t *testing.T) {
	for input, want := range map[string]string{
		"cloud/kimi-k3.1-pro":      "kimi-k3.1-pro:cloud",
		"kimi-k3.1-pro:cloud":      "kimi-k3.1-pro:cloud",
		"cloud/org/model:120b":     "org/model:120b:cloud",
		"org/model:120b-cloud":     "org/model:120b:cloud",
		"org/model:latest:cloud":   "org/model:cloud",
		"localhost:5000/org/model": "localhost:5000/org/model",
		"inkling-2-mini:latest":    "inkling-2-mini:latest",
	} {
		if got := ModelID(input); got != want {
			t.Errorf("ModelID(%q) = %q, want %q", input, got, want)
		}
	}
}

func TestPromptCompletion(t *testing.T) {
	for _, tt := range []struct {
		name    string
		events  []Event
		wantErr string
	}{
		{"settled first", []Event{
			{Type: "message_update"}, {Type: "agent_settled"},
			{Type: "response", ID: "active", Success: true, Data: json.RawMessage(`{"disposition":"started"}`)},
		}, ""},
		{"failed after acceptance", []Event{
			{Type: "response", ID: "active", Success: true},
			{Type: "message_end", Message: json.RawMessage(`{"role":"assistant","stopReason":"error","errorMessage":"limit reached"}`)},
			{Type: "agent_settled"},
		}, "limit reached"},
		{"handled slash command", []Event{
			{Type: "response", ID: "active", Success: true, Data: json.RawMessage(`{"disposition":"handled"}`)},
		}, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			events := make(chan Event, len(tt.events))
			for _, ev := range tt.events {
				events <- ev
			}
			close(events)
			var sent bytes.Buffer
			s := Session{stdin: writeCloser{&sent}, events: events}
			_, err := s.Request(context.Background(), map[string]any{"type": "prompt", "message": "hello"}, func(Event) error { return nil })
			if err != nil && err.Error() != tt.wantErr || err == nil && tt.wantErr != "" {
				t.Fatalf("got %v, want %q", err, tt.wantErr)
			}
			if len(events) != 0 {
				t.Fatal("returned before the prompt finished")
			}
		})
	}
}

type writeCloser struct{ io.Writer }

func (writeCloser) Close() error { return nil }
