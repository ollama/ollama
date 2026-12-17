//go:build harmonyos && harmony_ark

package llm

import (
	"bufio"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestX90NativePromptLength(t *testing.T) {
	request, err := os.CreateTemp(t.TempDir(), "count")
	if err != nil {
		t.Fatal(err)
	}
	defer request.Close()
	s := &x90Server{
		in: request, lines: bufio.NewScanner(strings.NewReader("{\"type\":\"text\",\"prompt_tokens\":262144}\n")),
		slot: make(chan struct{}, 1), done: make(chan struct{}),
	}
	s.ready.Store(true)
	req := ChatRequest{Messages: []api.Message{{Role: "user", Content: "<|im_end|>"}}}
	count, err := NativeChatTokenCount(t.Context(), s, req)
	if err != nil || count != 262144 {
		t.Fatalf("count %d, error %v", count, err)
	}
	record, err := os.ReadFile(request.Name())
	if err != nil {
		t.Fatal(err)
	}
	var msg struct {
		Type      string
		CountOnly bool `json:"count_only"`
		Messages  []x90Message
	}
	if err := json.Unmarshal(record, &msg); err != nil || msg.Type != "template" || !msg.CountOnly ||
		len(msg.Messages) != 1 || msg.Messages[0].Content != "<|im_end|>" {
		t.Fatalf("expected one count request with the unmodified message, error %v", err)
	}
}

func TestX90NativePromptLengthLegacy(t *testing.T) {
	s := x90Loaded(t)
	req := ChatRequest{Messages: []api.Message{{Role: "system", Content: "answer"}, {Role: "user", Content: "你好\n世界"}}}
	count, err := NativeChatTokenCount(t.Context(), s, req)
	if err != nil || count != 2 {
		t.Fatalf("legacy template re-tokenization returned %d, error %v", count, err)
	}
}

func TestX90ThinkingStreamAndEffort(t *testing.T) {
	for _, tc := range []struct {
		in   any
		want string
	}{
		{nil, "off"},
		{false, "off"},
		{"off", "off"},
		{true, "high"},
		{"low", "low"},
		{"medium", "high"},
		{"high", "high"},
		{"xhigh", "xhigh"},
		{"max", "xhigh"},
		{"minimal", "low"},
		{"other", "off"},
	} {
		var tv *api.ThinkValue
		if tc.in != nil {
			tv = &api.ThinkValue{Value: tc.in}
		}
		if got := x90Effort(tv); got != tc.want {
			t.Fatalf("x90Effort(%v) = %q, want %q", tc.in, got, tc.want)
		}
	}

	// Verify streaming split across "</think>" and leading whitespace stripping.
	p := newX90ThinkStream()
	var gotThink, gotContent strings.Builder
	chunks := []string{"\n", "先算", " 17+25", "</th", "ink>", "\n\n", "4", "2"}
	for i, c := range chunks {
		th, co := p.add(c, i == len(chunks)-1)
		gotThink.WriteString(th)
		gotContent.WriteString(co)
	}
	if gotThink.String() != "先算 17+25" || gotContent.String() != "42" {
		t.Fatalf("split stream got thinking=%q content=%q", gotThink.String(), gotContent.String())
	}

	// Verify partial "<" at max_tokens cutoff is flushed instead of dropped.
	cutoff := newX90ThinkStream()
	th1, co1 := cutoff.add("\n检查 a <", false)
	th2, co2 := cutoff.add("", true)
	if th1+th2 != "检查 a <" || co1+co2 != "" {
		t.Fatalf("cutoff stream dropped trailing '<': thinking=%q content=%q", th1+th2, co1+co2)
	}

	// Verify NativeChatTokenCount forwards think effort and assistant thinking history.
	request, err := os.CreateTemp(t.TempDir(), "count-cot")
	if err != nil {
		t.Fatal(err)
	}
	defer request.Close()
	s := &x90Server{
		in: request, lines: bufio.NewScanner(strings.NewReader("{\"type\":\"text\",\"prompt_tokens\":88}\n")),
		slot: make(chan struct{}, 1), done: make(chan struct{}),
	}
	s.ready.Store(true)
	req := ChatRequest{
		Think: &api.ThinkValue{Value: "xhigh"},
		Messages: []api.Message{
			{Role: "user", Content: "q1"},
			{Role: "assistant", Thinking: "step1", Content: "a1"},
			{Role: "user", Content: "q2"},
		},
	}
	count, err := NativeChatTokenCount(t.Context(), s, req)
	if err != nil || count != 88 {
		t.Fatalf("count %d, err %v", count, err)
	}
	record, err := os.ReadFile(request.Name())
	if err != nil {
		t.Fatal(err)
	}
	var msg struct {
		Type      string       `json:"type"`
		Think     string       `json:"think"`
		CountOnly bool         `json:"count_only"`
		Messages  []x90Message `json:"messages"`
	}
	if err := json.Unmarshal(record, &msg); err != nil || msg.Think != "xhigh" || !msg.CountOnly ||
		len(msg.Messages) != 3 || msg.Messages[1].Thinking != "step1" || msg.Messages[0].Thinking != "" {
		t.Fatalf("unexpected count payload: %s (%v)", string(record), err)
	}

	// Verify prepared_id avoids re-serializing large message arrays on immediate Chat().
	request2, err := os.CreateTemp(t.TempDir(), "count-prep")
	if err != nil {
		t.Fatal(err)
	}
	defer request2.Close()
	s2 := &x90Server{
		in: request2,
		lines: bufio.NewScanner(strings.NewReader(
			"{\"type\":\"text\",\"prompt_tokens\":262144,\"prepared_id\":42}\n" +
				"{\"type\":\"token\",\"id\":19,\"hex\":\"7468696e6b3c2f7468696e6b3e0a0a34\"}\n" +
				"{\"type\":\"done\",\"reason\":\"stop\",\"prompt_tokens\":262144,\"completion_tokens\":1,\"prompt_ns\":1000,\"decode_ns\":500}\n",
		)),
		slot: make(chan struct{}, 1), done: make(chan struct{}),
	}
	s2.ready.Store(true)
	cnt2, err := NativeChatTokenCount(t.Context(), s2, req)
	if err != nil || cnt2 != 262144 {
		t.Fatalf("prepared count=%d err=%v", cnt2, err)
	}
	var gotThink2, gotAns string
	if err := s2.Chat(t.Context(), req, func(r ChatResponse) {
		gotThink2 += r.Message.Thinking
		gotAns += r.Message.Content
	}); err != nil || gotThink2 != "think" || gotAns != "4" {
		t.Fatalf("prepared Chat think=%q got=%q err=%v", gotThink2, gotAns, err)
	}
	linesWritten, err := os.ReadFile(request2.Name())
	if err != nil {
		t.Fatal(err)
	}
	parts := strings.Split(strings.TrimSpace(string(linesWritten)), "\n")
	if len(parts) != 2 {
		t.Fatalf("expected 2 requests written, got %d: %s", len(parts), string(linesWritten))
	}
	var chatPayload map[string]any
	if err := json.Unmarshal([]byte(parts[1]), &chatPayload); err != nil {
		t.Fatal(err)
	}
	if chatPayload["prepared_id"] != float64(42) || chatPayload["messages"] != nil || chatPayload["think"] != "xhigh" {
		t.Fatalf("expected compact prepared_id chat payload without messages, got: %s", parts[1])
	}
}
