package anthropic

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"

	"github.com/ollama/ollama/logutil"
)

type traceArg struct{ marshals int }

func (a *traceArg) MarshalJSON() ([]byte, error) {
	a.marshals++
	return []byte(`"example"`), nil
}

func TestFromMessagesRequestTrace(t *testing.T) {
	defer slog.SetDefault(slog.Default())
	var logs bytes.Buffer
	var level slog.LevelVar
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, &slog.HandlerOptions{Level: &level})))

	arg := &traceArg{}
	req := MessagesRequest{Messages: []MessageParam{{Role: "assistant", Content: []ContentBlock{{
		Type: "tool_use", ID: "call", Name: "search", Input: makeArgs("query", arg),
	}}}}}
	if _, err := FromMessagesRequest(req); err != nil {
		t.Fatal(err)
	}
	if arg.marshals != 0 {
		t.Errorf("marshaled tool argument %d times with trace disabled", arg.marshals)
	}

	level.Set(logutil.LevelTrace)
	if _, err := FromMessagesRequest(req); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"converting request", "converted block message", "converted request", "example"} {
		if !strings.Contains(logs.String(), want) {
			t.Errorf("missing %q in trace: %s", want, logs.String())
		}
	}
}

func BenchmarkFromMessagesRequestHistory(b *testing.B) {
	text := strings.Repeat("context ", 512)
	req := MessagesRequest{Model: "test", MaxTokens: 1024, Stream: true}
	for range 32 {
		req.Messages = append(req.Messages,
			MessageParam{Role: "user", Content: textContent(text)},
			MessageParam{Role: "assistant", Content: textContent(text)},
		)
	}
	b.ReportAllocs()
	b.SetBytes(int64(len(text) * len(req.Messages)))
	for b.Loop() {
		out, err := FromMessagesRequest(req)
		if err != nil {
			b.Fatal(err)
		}
		if len(out.Messages) != len(req.Messages) {
			b.Fatalf("got %d messages, want %d", len(out.Messages), len(req.Messages))
		}
		for i, msg := range out.Messages {
			if msg.Role != req.Messages[i].Role || msg.Content != text {
				b.Fatalf("message %d changed", i)
			}
		}
	}
}
