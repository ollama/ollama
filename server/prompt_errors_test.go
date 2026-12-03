package server

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
)

// errAgenticHistory is a big first paste, a short follow-up question, then a
// chain of tool calls. The only user messages are at indexes 0 and 2, so
// suffixes starting at 3 or later have no user message.
func errAgenticHistory() []api.Message {
	call := func(id string) []api.ToolCall {
		args := api.NewToolCallFunctionArguments()
		args.Set("q", id)
		return []api.ToolCall{{ID: id, Function: api.ToolCallFunction{Name: "search", Arguments: args}}}
	}
	return []api.Message{
		{Role: "user", Content: "DOC:" + strings.Repeat("x", 8000)},
		{Role: "assistant", Content: "ok"},
		{Role: "user", Content: "QUESTION: what does it say?"},
		{Role: "assistant", ToolCalls: call("c1")},
		{Role: "tool", Content: "r1", ToolName: "search"},
		{Role: "assistant", ToolCalls: call("c2")},
		{Role: "tool", Content: "r2", ToolName: "search"},
		{Role: "assistant", ToolCalls: call("c3")},
		{Role: "tool", Content: "r3", ToolName: "search"},
	}
}

// errNativeRunner renders messages as text and fails whenever failOn reports
// an error for the rendered message list.
type errNativeRunner struct {
	llm.LlamaServer
	failOn func([]api.Message) error
}

func (r *errNativeRunner) ApplyChatTemplate(_ context.Context, req llm.ChatRequest) (string, error) {
	if r.failOn != nil {
		if err := r.failOn(req.Messages); err != nil {
			return "", err
		}
	}
	var sb strings.Builder
	for _, m := range req.Messages {
		fmt.Fprintf(&sb, "<%s>%s", m.Role, m.Content)
	}
	return sb.String(), nil
}

func (r *errNativeRunner) Tokenize(_ context.Context, s string) ([]int, error) {
	return make([]int, len(s)/4), nil
}

// Mirrors the Qwen3.x jinja template: raise_exception('No user query found in messages.')
func errNoUserQuery(msgs []api.Message) error {
	for _, m := range msgs {
		if m.Role == "user" {
			return nil
		}
	}
	return errors.New("llama-server template error: No user query found in messages.")
}

// The qwen3.8 renderer rejects message lists with no user query. A linear scan
// stops at index 1 and never renders a suffix without a user message; a plain
// binary search would probe one and fail.
func TestChatPromptTruncationSkipsRejectedSuffixQwen38(t *testing.T) {
	m := &Model{Config: model.ConfigV2{Renderer: "qwen3.8"}}
	p, _, err := chatPrompt(t.Context(), m, equivTokenize(nil), &api.Options{Runner: api.Runner{NumCtx: 1000}}, errAgenticHistory(), nil, nil, true)
	if err != nil {
		t.Fatalf("chatPrompt error: %v", err)
	}
	if !strings.Contains(p, "QUESTION") || strings.Contains(p, "DOC:") {
		t.Fatalf("unexpected prompt truncation: %q", p)
	}
}

func TestTruncateNativeSkipsRejectedSuffixNoUserQuery(t *testing.T) {
	r := &errNativeRunner{failOn: errNoUserQuery}
	got, err := truncateNativeChatMessages(t.Context(), nil, r, &api.Options{Runner: api.Runner{NumCtx: 1000}}, llm.ChatRequest{Messages: errAgenticHistory()}, true)
	if err != nil {
		t.Fatalf("truncateNativeChatMessages error: %v", err)
	}
	if len(got) != 8 || !strings.HasPrefix(got[1].Content, "QUESTION") {
		t.Fatalf("unexpected result len=%d first=%q", len(got), got[0].Content)
	}
}

// With a single message main still tokenizes it and surfaces the error.
func TestChatPromptSingleMessageTokenizeError(t *testing.T) {
	tokenize := func(_ context.Context, s string) ([]int, error) { return nil, errors.New("runner gone") }
	tmpl, err := template.Parse("{{ .Prompt }}")
	if err != nil {
		t.Fatal(err)
	}
	_, _, err = chatPrompt(t.Context(), &Model{Template: tmpl}, tokenize, &api.Options{Runner: api.Runner{NumCtx: 100}}, []api.Message{{Role: "user", Content: "hi"}}, nil, nil, true)
	if err == nil {
		t.Fatal("expected the tokenize error, got nil")
	}
}

// molmo3 rejects non-alternating roles. Truncation renders msgs[1:] (assistant
// first) and errors on main; the search must report the same error.
func TestChatPromptTruncationMolmo3AlternationParity(t *testing.T) {
	m := &Model{Config: model.ConfigV2{Renderer: "molmo3"}}
	var msgs []api.Message
	for i := range 9 {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		pad := 40
		if i == 0 {
			pad = 4000
		}
		msgs = append(msgs, api.Message{Role: role, Content: fmt.Sprintf("m%d:%s", i, strings.Repeat("x", pad))})
	}
	_, _, err := chatPrompt(t.Context(), m, equivTokenize(nil), &api.Options{Runner: api.Runner{NumCtx: 200}}, msgs, nil, nil, true)
	if err == nil {
		t.Fatal("expected the molmo3 alternation error, got nil")
	}
}

// When nothing fits, the last index is the answer. A linear scan renders it
// and reports its error, so the search must too even though it never probes it.
func TestTruncateNativeReportsErrorAtLastIndex(t *testing.T) {
	r := &errNativeRunner{failOn: func(msgs []api.Message) error {
		if len(msgs) == 1 {
			return errors.New("template rejected single message")
		}
		return nil
	}}
	_, err := truncateNativeChatMessages(t.Context(), nil, r, &api.Options{Runner: api.Runner{NumCtx: 10}}, llm.ChatRequest{Messages: equivHistory(5, 400, nil)}, true)
	if err == nil {
		t.Fatal("expected the error from rendering the last message alone, got nil")
	}
}

// A probe error at an index above the answer must not fail the request, and
// an error at the answer or below it must still be returned as on main.
func TestTruncateNativeProbeErrorFallsBackToLinearScan(t *testing.T) {
	msgs := equivHistory(9, 40, nil)
	msgs[0].Content += strings.Repeat("x", 4000)
	opts := &api.Options{Runner: api.Runner{NumCtx: 100}}

	// the first probe (index 4) fails; the linear scan from index 1 settles on 2
	r := &errNativeRunner{failOn: func(m []api.Message) error {
		if strings.HasPrefix(m[0].Content, "m4:") {
			return errors.New("probe rejected")
		}
		return nil
	}}
	got, err := truncateNativeChatMessages(t.Context(), nil, r, opts, llm.ChatRequest{Messages: msgs}, true)
	if err != nil {
		t.Fatalf("probe error leaked: %v", err)
	}
	if len(got) != 7 || got[0].Content[:3] != "m2:" {
		t.Fatalf("got len=%d first=%q, want 7 messages starting at m2", len(got), got[0].Content)
	}

	// an error at the answer index itself is still returned
	r = &errNativeRunner{failOn: func(m []api.Message) error {
		if strings.HasPrefix(m[0].Content, "m4:") || strings.HasPrefix(m[0].Content, "m2:") {
			return errors.New("rejected")
		}
		return nil
	}}
	if _, err := truncateNativeChatMessages(t.Context(), nil, r, opts, llm.ChatRequest{Messages: msgs}, true); err == nil {
		t.Fatal("expected the error at the answer index, got nil")
	}
}

// Intended leniency: the search does not render indexes below the answer that
// it skips, so a request where main would error on an intermediate suffix can
// now succeed. Here main fails at index 1 (suffix starts with m1) while the
// search probes 0, 4, 2, 3 and settles on 3.
func TestTruncateNativeSkippedIntermediateSuffixErrorIsNotReported(t *testing.T) {
	msgs := equivHistory(9, 4, nil)
	msgs[0].Content += strings.Repeat("x", 4000)
	msgs[1].Content += strings.Repeat("x", 4000)
	msgs[2].Content += strings.Repeat("x", 800)
	r := &errNativeRunner{failOn: func(m []api.Message) error {
		if strings.HasPrefix(m[0].Content, "m1:") {
			return errors.New("rejected suffix starting at m1")
		}
		return nil
	}}
	got, err := truncateNativeChatMessages(t.Context(), nil, r, &api.Options{Runner: api.Runner{NumCtx: 100}}, llm.ChatRequest{Messages: msgs}, true)
	if err != nil {
		t.Fatalf("skipped index error was reported: %v", err)
	}
	if len(got) != 6 || !strings.HasPrefix(got[0].Content, "m3:") {
		t.Fatalf("got len=%d first=%q, want 6 messages starting at m3", len(got), got[0].Content)
	}
}
