package agent

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

type scriptedCompactionClient struct {
	responses [][]api.ChatResponse
	errs      []error
	requests  []*api.ChatRequest
}

func (c *scriptedCompactionClient) Chat(_ context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	c.requests = append(c.requests, req)
	i := len(c.requests) - 1
	if i < len(c.responses) {
		for _, response := range c.responses[i] {
			if err := fn(response); err != nil {
				return err
			}
		}
	}
	if i < len(c.errs) {
		return c.errs[i]
	}
	return nil
}

func assertCompactionSummaryPair(t *testing.T, messages []api.Message) {
	t.Helper()
	if len(messages) != 2 {
		t.Fatalf("compaction summary pair len = %d, want 2: %#v", len(messages), messages)
	}
	if messages[0].Role != "assistant" || len(messages[0].ToolCalls) != 1 || messages[0].ToolCalls[0].Function.Name != CompactionToolName {
		t.Fatalf("compaction assistant message = %#v", messages[0])
	}
	if messages[0].ToolCalls[0].Function.Arguments.Len() != 0 {
		t.Fatalf("compaction summary tool call should not have arguments: %#v", messages[0].ToolCalls[0].Function.Arguments.ToMap())
	}
	if messages[1].Role != "tool" || messages[1].ToolName != CompactionToolName || messages[1].ToolCallID != messages[0].ToolCalls[0].ID {
		t.Fatalf("compaction tool result = %#v", messages[1])
	}
	if !strings.HasPrefix(messages[1].Content, CompactionSummaryMessagePrefix) {
		t.Fatalf("compaction tool result missing summary prefix: %#v", messages[1])
	}
}

func TestSimpleCompactorSummarizesOldMessages(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 16000,
		KeepUserTurns:       2,
		Threshold:           0.5,
	}}

	messages := []api.Message{
		{Role: "system", Content: "stay pinned"},
		{Role: "user", Content: "old request"},
		{Role: "assistant", Content: strings.Repeat("old answer ", 50), Thinking: "hidden"},
		{Role: "user", Content: "recent one"},
		{Role: "assistant", Content: "recent answer"},
		{Role: "user", Content: "recent two"},
	}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID:   "chat-1",
		Model:    "model",
		Messages: messages,
		Latest:   api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 12000}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	compacted := result.Messages
	if len(compacted) != 6 {
		t.Fatalf("compacted messages = %d, want 6", len(compacted))
	}
	if compacted[0].Content != "stay pinned" {
		t.Fatalf("first message = %#v", compacted[0])
	}
	if result.Summary != "summary" {
		t.Fatalf("result summary = %q", result.Summary)
	}
	assertCompactionSummaryPair(t, compacted[1:3])
	if compacted[3].Content != "recent one" || compacted[5].Content != "recent two" {
		t.Fatalf("recent turns were not kept: %#v", compacted)
	}
	if len(client.requests) != 1 {
		t.Fatalf("summary requests = %d, want 1", len(client.requests))
	}
	if strings.Contains(client.requests[0].Messages[1].Content, "hidden") {
		t.Fatal("compaction prompt should omit thinking")
	}
}

func TestSimpleCompactorKeepsActiveRequestForSmallContext(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "small context summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: compactOnlySummaryContextTokens - 1,
		KeepUserTurns:       3,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID:       "chat-1",
		Model:        "model",
		ContinueTask: true,
		Messages: []api.Message{
			{Role: "system", Content: "pinned"},
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "latest request"},
		},
		Latest: api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 12000}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	if len(result.Messages) != 4 || result.Messages[1].Content != "latest request" {
		t.Fatalf("messages = %#v, want system, active request and summary", result.Messages)
	}
	if result.Messages[0].Content != "pinned" {
		t.Fatalf("leading system message not kept: %#v", result.Messages)
	}
	assertCompactionSummaryPair(t, result.Messages[2:])
	if !strings.Contains(result.Messages[3].Content, CompactionContinueInstruction) {
		t.Fatalf("tool result missing continue instruction: %q", result.Messages[3].Content)
	}
}

func TestSimpleCompactorAddsContinueTaskInstructionOnlyToToolResult(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 512,
		KeepUserTurns:       1,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID:       "chat-1",
		Model:        "model",
		ContinueTask: true,
		Messages: []api.Message{
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "recent request"},
		},
		Latest: api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 300}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Summary != "summary" {
		t.Fatalf("result summary = %q", result.Summary)
	}
	content := result.Messages[len(result.Messages)-1].Content
	if !strings.Contains(content, CompactionContinueInstruction) {
		t.Fatalf("tool result missing continue instruction: %q", content)
	}
	if got := CompactionSummaryText(content); got != "summary" {
		t.Fatalf("visible summary text = %q", got)
	}
}

func TestCompactionRequiresCompleteSmallerSummary(t *testing.T) {
	for _, tt := range []struct {
		name, summary, reason string
		done                  bool
	}{
		{"token limit", "partial", "length", true},
		{"early EOF", "partial", "", false},
		{"empty", "", "stop", true},
		{"larger than original", strings.Repeat("x", 1200), "stop", true},
		{"oversized", strings.Repeat("x", maxCompactionSummaryRunes+1), "stop", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			response := api.ChatResponse{Done: tt.done, DoneReason: tt.reason, Message: api.Message{Content: tt.summary}}
			client := &fakeClient{responses: [][]api.ChatResponse{{response}, {response}}}
			c := SimpleCompactor{Client: client}
			old := strings.Repeat("x", 1000)
			if tt.name == "oversized" {
				old = strings.Repeat("x", maxCompactionSummaryRunes*2)
			}
			result, err := c.MaybeCompact(t.Context(), CompactionRequest{
				Messages: []api.Message{{Role: "user", Content: old}}, Force: true,
			})
			if result.Compacted || result.Reason == "" || len(result.Messages) != 1 || result.Messages[0].Content != old {
				t.Fatalf("bad summary replaced the original or lacked a reason: compacted=%t reason=%q err=%v", result.Compacted, result.Reason, err)
			}
		})
	}
}

func TestCompactionUsesIndependentOutputBudget(t *testing.T) {
	client := &fakeClient{responses: [][]api.ChatResponse{{
		{Message: api.Message{Content: "complete"}},
		{Done: true, DoneReason: "stop"},
	}}}
	c := SimpleCompactor{Client: client}
	options := map[string]any{"num_ctx": 8192, "num_predict": 1, "stop": []string{"complete"}}
	result, err := c.MaybeCompact(t.Context(), CompactionRequest{
		Messages: []api.Message{{Role: "user", Content: strings.Repeat("earlier work ", 200)}}, Force: true, Options: options,
	})
	if err != nil || !result.Compacted || result.Summary != "complete" {
		t.Fatalf("summary = %q, reason = %q, err = %v", result.Summary, result.Reason, err)
	}
	got := client.requests[0].Options
	if n, ok := got["num_predict"].(int); !ok || n <= 1 || n >= 8192 || got["stop"] != nil || got["num_ctx"] != 8192 {
		t.Errorf("summary options = %v", got)
	}
	if options["num_predict"] != 1 || options["stop"] == nil {
		t.Errorf("modified chat options: %v", options)
	}
}

func TestSimpleCompactorRetriesEmptySummaryWithThinkFalse(t *testing.T) {
	client := &scriptedCompactionClient{
		responses: [][]api.ChatResponse{
			{{Done: true, Message: api.Message{Role: "assistant", Thinking: "internal summary plan"}}},
			{{Done: true, Message: api.Message{Role: "assistant", Content: "fallback summary"}}},
		},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 512,
		KeepUserTurns:       1,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model: "model",
		Messages: []api.Message{
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "recent request"},
		},
		Force: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted || result.Summary != "fallback summary" {
		t.Fatalf("compaction result = %#v", result)
	}
	if len(client.requests) != 2 {
		t.Fatalf("summary requests = %d, want 2", len(client.requests))
	}
	if client.requests[0].Think != nil {
		t.Fatalf("first summary request think = %#v, want nil", client.requests[0].Think)
	}
	if client.requests[1].Think == nil || client.requests[1].Think.Value != false {
		t.Fatalf("fallback summary request think = %#v, want false", client.requests[1].Think)
	}
}

func TestSimpleCompactorIgnoresUnsupportedThinkFalseFallback(t *testing.T) {
	client := &scriptedCompactionClient{
		responses: [][]api.ChatResponse{
			{{Done: true, Message: api.Message{Role: "assistant", Thinking: "internal summary plan"}}},
			nil,
		},
		errs: []error{
			nil,
			api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "model does not support thinking"},
		},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 512,
		KeepUserTurns:       1,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model: "model",
		Messages: []api.Message{
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "recent request"},
		},
		Force: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Compacted || result.Reason != "summary was empty" {
		t.Fatalf("compaction result = %#v", result)
	}
	if len(client.requests) != 2 {
		t.Fatalf("summary requests = %d, want 2", len(client.requests))
	}
	if client.requests[1].Think == nil || client.requests[1].Think.Value != false {
		t.Fatalf("fallback summary request think = %#v, want false", client.requests[1].Think)
	}
}

func TestSimpleCompactorFallsBackToUnsetThinkWhenThinkFalseUnsupported(t *testing.T) {
	client := &scriptedCompactionClient{
		responses: [][]api.ChatResponse{
			{{Done: true, Message: api.Message{Role: "assistant", Thinking: "internal summary plan"}}},
			nil,
			{{Done: true, Message: api.Message{Role: "assistant", Content: "unset think summary"}}},
		},
		errs: []error{
			nil,
			api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "think level is not supported"},
			nil,
		},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 512,
		KeepUserTurns:       1,
		Threshold:           0.5,
	}}
	thinkHigh := &api.ThinkValue{Value: "high"}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model: "model",
		Messages: []api.Message{
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "recent request"},
		},
		Think: thinkHigh,
		Force: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted || result.Summary != "unset think summary" {
		t.Fatalf("compaction result = %#v", result)
	}
	if len(client.requests) != 3 {
		t.Fatalf("summary requests = %d, want 3", len(client.requests))
	}
	if client.requests[0].Think != thinkHigh {
		t.Fatalf("first summary request think = %#v, want original", client.requests[0].Think)
	}
	if client.requests[1].Think == nil || client.requests[1].Think.Value != false {
		t.Fatalf("fallback summary request think = %#v, want false", client.requests[1].Think)
	}
	if client.requests[2].Think != nil {
		t.Fatalf("unsupported fallback retry think = %#v, want nil", client.requests[2].Think)
	}
}

func TestSimpleCompactorKeepsFewerTurnsForShortChats(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "short summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 16000,
		KeepUserTurns:       3,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID: "chat-1",
		Model:  "model",
		Messages: []api.Message{
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "latest request"},
		},
		Latest: api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 12000}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	if len(result.Messages) != 3 {
		t.Fatalf("messages = %#v, want compaction tool pair plus latest request", result.Messages)
	}
	assertCompactionSummaryPair(t, result.Messages[:2])
	if result.Messages[2].Content != "latest request" {
		t.Fatalf("latest turn was not kept: %#v", result.Messages)
	}
}

func TestSimpleCompactorCanArchiveWholeShortChat(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "whole summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 512,
		KeepUserTurns:       3,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID: "chat-1",
		Model:  "model",
		Messages: []api.Message{
			{Role: "user", Content: "only request"},
			{Role: "assistant", Content: strings.Repeat("only answer ", 40)},
		},
		Latest: api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 300}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	if len(result.Messages) != 2 {
		t.Fatalf("messages = %#v, want only compaction tool pair", result.Messages)
	}
	assertCompactionSummaryPair(t, result.Messages)
}

func TestSimpleCompactorSkipsBelowThreshold(t *testing.T) {
	client := &fakeClient{}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 100,
		Threshold:           0.8,
	}}

	messages := []api.Message{
		{Role: "user", Content: "one"},
		{Role: "user", Content: "two"},
		{Role: "user", Content: "three"},
		{Role: "user", Content: "four"},
		{Role: "user", Content: "five"},
	}
	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model:    "model",
		Messages: messages,
		Latest:   api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 50}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Compacted {
		t.Fatal("did not expect compaction")
	}
	if result.Due {
		t.Fatal("below-threshold compaction should not be due")
	}
	if len(result.Messages) != len(messages) {
		t.Fatalf("messages changed below threshold: %#v", result.Messages)
	}
	if len(client.requests) != 0 {
		t.Fatalf("summary requests = %d, want 0", len(client.requests))
	}
}

func TestSimpleCompactorUsesEstimatedMessagesWhenPromptEvalMissing(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "estimated summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 512,
		KeepUserTurns:       1,
		Threshold:           0.8,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model: "model",
		Messages: []api.Message{
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "read large output"},
			{Role: "assistant", ToolCalls: []api.ToolCall{{
				ID: "call-1",
				Function: api.ToolCallFunction{
					Name: "read",
				},
			}}},
			{Role: "tool", ToolName: "read", ToolCallID: "call-1", Content: strings.Repeat("x", 1600)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Due || !result.Compacted {
		t.Fatalf("expected estimate-driven compaction, got %#v", result)
	}
	if result.Summary != "estimated summary" {
		t.Fatalf("summary = %q", result.Summary)
	}
}

func TestSimpleCompactorEstimateIncludesRequestPreamble(t *testing.T) {
	compactor := &SimpleCompactor{Client: nil, Options: CompactionOptions{
		ContextWindowTokens: 100,
		Threshold:           0.8,
	}}

	if _, due := compactor.ShouldCompact(CompactionRequest{
		Messages: []api.Message{{Role: "user", Content: "tiny"}},
		Budget:   NewPromptBudget(100, 0.8, strings.Repeat("system ", 360), nil, ""),
	}); !due {
		t.Fatal("system prompt should count toward compaction estimate")
	}

	if _, due := compactor.ShouldCompact(CompactionRequest{
		Messages: []api.Message{{Role: "user", Content: "tiny"}},
		Budget: NewPromptBudget(100, 0.8, "", api.Tools{{
			Type: "function",
			Function: api.ToolFunction{
				Name:        "verbose_tool",
				Description: strings.Repeat("description ", 360),
			},
		}}, ""),
	}); !due {
		t.Fatal("tool definitions should count toward compaction estimate")
	}
}

func TestCompactionPromptFitsBudgetByTruncatingLargeToolOutput(t *testing.T) {
	largeToolOutput := strings.Repeat("x", 10_000)
	body, err := compactionPrompt("", []api.Message{
		{Role: "user", Content: "what changed?"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID: "call-1",
			Function: api.ToolCallFunction{
				Name: "bash",
			},
		}}},
		{Role: "tool", ToolName: "bash", ToolCallID: "call-1", Content: largeToolOutput},
	}, 300)
	if err != nil {
		t.Fatal(err)
	}
	if estimateCompactionTokens(body) > 300 {
		t.Fatalf("compaction prompt tokens = %d, want <= 300", estimateCompactionTokens(body))
	}
	if strings.Count(body, "x") >= len(largeToolOutput) {
		t.Fatal("large tool output was not truncated")
	}
	if !strings.Contains(body, "[tool output truncated: showing first ~") {
		t.Fatalf("truncation marker missing from compaction prompt: %q", body)
	}
}

func TestCompactionPromptRetruncatesAlreadyTruncatedToolOutput(t *testing.T) {
	alreadyTruncated := strings.Repeat("x", 7000) + "\n\n[tool output truncated: showing first ~100 tokens and last ~100 tokens; omitted ~99999 tokens. Use a narrower command, line range, or search query if more detail is needed.]\n\n" + strings.Repeat("y", 7000)
	body, err := compactionPrompt("", []api.Message{
		{Role: "user", Content: "what changed?"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID: "call-1",
			Function: api.ToolCallFunction{
				Name: "bash",
			},
		}}},
		{Role: "tool", ToolName: "bash", ToolCallID: "call-1", Content: alreadyTruncated},
	}, 300)
	if err != nil {
		t.Fatal(err)
	}
	if estimateCompactionTokens(body) > 300 {
		t.Fatalf("compaction prompt tokens = %d, want <= 300", estimateCompactionTokens(body))
	}
	if strings.Count(body, "x")+strings.Count(body, "y") >= 14_000 {
		t.Fatal("already-truncated tool output was not truncated again")
	}
	if !strings.Contains(body, "[tool output truncated: showing first ~") {
		t.Fatalf("truncation marker missing from compaction prompt: %q", body)
	}
}

func TestCompactionSummaryTextStripsPrefix(t *testing.T) {
	content := compactionSummaryMessageForTask("worked on branch changes", false)
	if got := CompactionSummaryText(content); got != "worked on branch changes" {
		t.Fatalf("summary text = %q", got)
	}
}

func TestCompactionSummaryCanTellModelToContinueTask(t *testing.T) {
	content := compactionSummaryMessageForTask("worked on branch changes", true)
	if !strings.Contains(content, CompactionContinueInstruction) {
		t.Fatalf("summary message missing continue instruction: %q", content)
	}
	if got := CompactionSummaryText(content); got != "worked on branch changes" {
		t.Fatalf("summary text = %q", got)
	}
}

func TestResolveContextWindowTokensPrefersExplicitNumCtx(t *testing.T) {
	tests := []struct {
		name       string
		options    map[string]any
		configured int
		want       int
	}{
		{
			name:       "explicit smaller num ctx",
			options:    map[string]any{"num_ctx": 4096},
			configured: 8192,
			want:       4096,
		},
		{
			name:       "explicit num ctx can exceed configured metadata",
			options:    map[string]any{"num_ctx": 131072},
			configured: 8192,
			want:       131072,
		},
		{
			name:       "metadata without explicit num ctx",
			configured: 32768,
			want:       32768,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := ResolveContextWindowTokens(tt.options, tt.configured); got != tt.want {
				t.Fatalf("ResolveContextWindowTokens() = %d, want %d", got, tt.want)
			}
		})
	}
}

func TestSimpleCompactorForceCompactsWithoutPromptEvalCount(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "forced summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 512,
		KeepUserTurns:       1,
		Threshold:           0.8,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model: "model",
		Messages: []api.Message{
			{Role: "user", Content: "old"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "recent"},
		},
		Force: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Due || !result.Compacted {
		t.Fatalf("forced compaction result = %#v", result)
	}
	if result.Summary != "forced summary" {
		t.Fatalf("summary = %q", result.Summary)
	}
}

func TestSimpleCompactorDefaultsToKeepingThreeUserTurns(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 16000,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID: "chat-1",
		Model:  "model",
		Messages: []api.Message{
			{Role: "user", Content: "old"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "one"},
			{Role: "assistant", Content: "one answer"},
			{Role: "user", Content: "two"},
			{Role: "assistant", Content: "two answer"},
			{Role: "user", Content: "three"},
		},
		Latest: api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 12000}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	assertCompactionSummaryPair(t, result.Messages[:2])
	if got := result.Messages[2].Content; got != "one" {
		t.Fatalf("first kept turn = %q, want one", got)
	}
	if result.KeptTurns != 3 || result.BeforeTokens <= result.AfterTokens || result.AfterTokens <= 0 {
		t.Fatalf("stats = %+v", result.CompactionStats)
	}
}

func TestSimpleCompactorCarriesPreviousSummary(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "new summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 16000,
		KeepUserTurns:       1,
		Threshold:           0.5,
	}}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model: "model",
		Messages: []api.Message{
			{Role: "system", Content: CompactionSummaryMessagePrefix + "old summary"},
			{Role: "user", Content: "old"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 50)},
			{Role: "user", Content: "recent"},
		},
		Latest: api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 12000}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	if !strings.Contains(client.requests[0].Messages[1].Content, "Previous summary:\nold summary") {
		t.Fatalf("previous summary missing from request: %q", client.requests[0].Messages[1].Content)
	}
}

func TestSimpleCompactorCarriesPreviousToolSummaryAndPlacesNewSummaryBeforeKeptSuffix(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "new summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ContextWindowTokens: 16000,
		KeepUserTurns:       1,
		Threshold:           0.5,
	}}

	messages := []api.Message{
		{Role: "user", Content: "kept before old summary"},
		CompactionSummaryMessages("old summary", false)[0],
		CompactionSummaryMessages("old summary", false)[1],
		{Role: "user", Content: "latest request"},
	}
	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		Model:    "model",
		Messages: messages,
		Latest:   api.ChatResponse{Metrics: api.Metrics{PromptEvalCount: 12000}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	if !strings.Contains(client.requests[0].Messages[1].Content, "Previous summary:\nold summary") {
		t.Fatalf("previous summary missing from request: %q", client.requests[0].Messages[1].Content)
	}
	if len(result.Messages) != 3 {
		t.Fatalf("messages = %#v, want compaction pair plus latest request", result.Messages)
	}
	assertCompactionSummaryPair(t, result.Messages[:2])
	if result.Messages[2].Content != "latest request" {
		t.Fatalf("kept suffix = %#v", result.Messages)
	}
}

func TestSimpleCompactorChopsToolExchangesForHugeHistory(t *testing.T) {
	bigToolOutput := strings.Repeat("t", 40000)
	bigArg := strings.Repeat("a", 40000)
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client, Options: CompactionOptions{
		ChopToolExchangeHistoryTokens: 1,
	}}

	oldArgs := api.NewToolCallFunctionArguments()
	oldArgs.Set("path", "/tmp/big.txt")
	oldArgs.Set("content", bigArg)
	recentArgs := api.NewToolCallFunctionArguments()
	recentArgs.Set("path", "/tmp/recent.txt")
	recentArgs.Set("content", "recent file body")

	messages := []api.Message{
		{Role: "system", Content: "stay pinned"},
		{Role: "user", Content: "old request"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "call-1", Function: api.ToolCallFunction{Name: "write", Arguments: oldArgs}}}},
		{Role: "tool", ToolName: "write", ToolCallID: "call-1", Content: bigToolOutput},
		{Role: "user", Content: "keep one"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "call-2", Function: api.ToolCallFunction{Name: "write", Arguments: recentArgs}}}},
		{Role: "tool", ToolName: "write", ToolCallID: "call-2", Content: "recent tool output"},
		{Role: "user", Content: "keep two"},
		{Role: "assistant", Content: "recent answer two"},
		{Role: "user", Content: "keep three"},
		{Role: "assistant", Content: "recent answer three"},
	}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID:   "chat-1",
		Model:    "model",
		Messages: messages,
		Force:    true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	if !result.Chopped {
		t.Fatal("expected archive to be chopped")
	}
	if len(client.requests) != 1 {
		t.Fatalf("summary requests = %d, want 1", len(client.requests))
	}
	body := client.requests[0].Messages[1].Content
	if !strings.HasPrefix(body, compactionChopNotice) {
		t.Fatalf("chopped prompt should start with the chop notice: %.120q", body)
	}
	if !strings.Contains(body, "[tool output truncated: output omitted") {
		t.Fatal("chopped prompt should contain the tool output omission marker")
	}
	if !strings.Contains(body, "[tool argument truncated:") {
		t.Fatal("chopped prompt should contain the tool argument truncation marker")
	}
	if strings.Contains(body, bigToolOutput) || strings.Contains(body, bigArg) {
		t.Fatal("chopped prompt should not contain archived tool exchanges in full")
	}
	if !strings.Contains(body, "write") {
		t.Fatal("chopped prompt should still identify tools by name")
	}
	if !strings.Contains(body, "/tmp/big.txt") {
		t.Fatal("chopped prompt should keep short tool arguments like paths")
	}

	foundRecentToolOutput := false
	for _, msg := range result.Messages {
		if msg.Content == "recent tool output" {
			foundRecentToolOutput = true
		}
	}
	if !foundRecentToolOutput {
		t.Fatalf("kept suffix should retain the recent tool output verbatim: %#v", result.Messages)
	}
	if messages[3].Content != bigToolOutput {
		t.Fatal("chopping must not mutate the request messages")
	}
	arg, _ := messages[2].ToolCalls[0].Function.Arguments.Get("content")
	if arg != bigArg {
		t.Fatal("chopping must not mutate the request tool call arguments")
	}
}

func TestSimpleCompactorKeepsToolExchangesBelowChopThreshold(t *testing.T) {
	client := &fakeClient{
		responses: [][]api.ChatResponse{{
			{Done: true, Message: api.Message{Role: "assistant", Content: "summary"}},
		}},
	}
	compactor := &SimpleCompactor{Client: client}

	readArgs := api.NewToolCallFunctionArguments()
	readArgs.Set("path", "/tmp/small.txt")

	messages := []api.Message{
		{Role: "system", Content: "stay pinned"},
		{Role: "user", Content: "old request"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "call-1", Function: api.ToolCallFunction{Name: "read", Arguments: readArgs}}}},
		{Role: "tool", ToolName: "read", ToolCallID: "call-1", Content: "small tool output"},
		{Role: "user", Content: "keep one"},
		{Role: "assistant", Content: "recent answer one"},
		{Role: "user", Content: "keep two"},
		{Role: "assistant", Content: "recent answer two"},
		{Role: "user", Content: "keep three"},
		{Role: "assistant", Content: "recent answer three"},
	}

	result, err := compactor.MaybeCompact(context.Background(), CompactionRequest{
		ChatID:   "chat-1",
		Model:    "model",
		Messages: messages,
		Force:    true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Compacted {
		t.Fatal("expected compaction")
	}
	if result.Chopped {
		t.Fatal("small history should not be chopped")
	}
	body := client.requests[0].Messages[1].Content
	if strings.HasPrefix(body, compactionChopNotice) {
		t.Fatal("chop notice should be absent below the threshold")
	}
	if !strings.Contains(body, "small tool output") {
		t.Fatal("prompt should contain the archived tool output verbatim")
	}
}

func TestChopArchiveToolExchanges(t *testing.T) {
	bigOutput := strings.Repeat("x", 10000)
	bigArg := strings.Repeat("b", 10000)
	writeArgs := api.NewToolCallFunctionArguments()
	writeArgs.Set("path", "/tmp/file.txt")
	writeArgs.Set("content", bigArg)

	summaryPair := CompactionSummaryMessages("earlier summary", false)
	archive := append(append([]api.Message(nil), summaryPair...),
		api.Message{Role: "assistant", Content: "prose", ToolCalls: []api.ToolCall{{ID: "call-1", Function: api.ToolCallFunction{Name: "write", Arguments: writeArgs}}}},
		api.Message{Role: "tool", ToolName: "write", ToolCallID: "call-1", Content: bigOutput},
		api.Message{Role: "user", Content: "plain user text"},
	)

	chopped, didChop := chopArchiveToolExchanges(archive)
	if !didChop {
		t.Fatal("expected chopping")
	}
	if chopped[0].ToolCalls[0].Function.Name != CompactionToolName {
		t.Fatalf("summary pair assistant message changed: %#v", chopped[0])
	}
	if chopped[1].Content != summaryPair[1].Content {
		t.Fatalf("summary pair tool result changed: %#v", chopped[1])
	}
	if !strings.HasPrefix(chopped[3].Content, toolOutputFullOmissionPrefix) {
		t.Fatalf("chopped tool result = %.80q", chopped[3].Content)
	}
	if chopped[3].ToolName != "write" || chopped[3].ToolCallID != "call-1" {
		t.Fatalf("chopped tool result lost identity: %#v", chopped[3])
	}
	arg, _ := chopped[2].ToolCalls[0].Function.Arguments.Get("content")
	choppedArg, ok := arg.(string)
	if !ok || !strings.Contains(choppedArg, "[tool argument truncated:") || len(choppedArg) >= len(bigArg) {
		t.Fatalf("chopped argument = %.80q", arg)
	}
	path, _ := chopped[2].ToolCalls[0].Function.Arguments.Get("path")
	if path != "/tmp/file.txt" {
		t.Fatalf("short argument changed: %#v", path)
	}
	if chopped[2].Content != "prose" || chopped[4].Content != "plain user text" {
		t.Fatal("prose should survive chopping")
	}
	if archive[3].Content != bigOutput {
		t.Fatal("input archive was mutated")
	}
	orig, _ := archive[2].ToolCalls[0].Function.Arguments.Get("content")
	if orig != bigArg {
		t.Fatal("input tool call arguments were mutated")
	}

	plain := []api.Message{{Role: "user", Content: "hello"}}
	if _, didChop := chopArchiveToolExchanges(plain); didChop {
		t.Fatal("archive without tool exchanges should not report chopping")
	}
}

func TestChopHistoryTokensResolver(t *testing.T) {
	c := &SimpleCompactor{}
	if got := c.chopHistoryTokens(); got != defaultCompactionChopHistoryTokens {
		t.Fatalf("default chop history tokens = %d, want %d", got, defaultCompactionChopHistoryTokens)
	}
	c.Options.ChopToolExchangeHistoryTokens = 42
	if got := c.chopHistoryTokens(); got != 42 {
		t.Fatalf("configured chop history tokens = %d, want 42", got)
	}
	c.Options.ChopToolExchangeHistoryTokens = -1
	if got := c.chopHistoryTokens(); got != -1 {
		t.Fatalf("disabled chop history tokens = %d, want -1", got)
	}
}

func TestCompactionBudgetsToolArgumentsAndPriorSummary(t *testing.T) {
	large := strings.Repeat("line\n", 4000)
	for _, tc := range []struct {
		name, key string
		value     any
	}{
		{"write", "content", large},
		{"edit", "edits", []any{map[string]any{"new_text": large}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := &fakeClient{responses: [][]api.ChatResponse{{{Done: true, Message: api.Message{Content: "short summary"}}}}}
			c := SimpleCompactor{Client: client, Options: CompactionOptions{ContextWindowTokens: 4096}}
			args := api.NewToolCallFunctionArguments()
			args.Set("path", "example.txt")
			args.Set(tc.key, tc.value)
			original := args.String()
			msgs := append(CompactionSummaryMessages(strings.Repeat("older ", 3000), false),
				api.Message{Role: "user", Content: "update example.txt"},
				api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "call", Function: api.ToolCallFunction{Name: tc.name, Arguments: args}}}},
				api.Message{Role: "tool", ToolName: tc.name, ToolCallID: "call", Content: "ok"})
			res, err := c.MaybeCompact(t.Context(), CompactionRequest{Messages: msgs, Force: true})
			if err != nil || !res.Compacted || len(client.requests) != 1 {
				t.Fatalf("compacted %t, err %v", res.Compacted, err)
			}
			req := client.requests[0]
			body := req.Messages[1].Content
			if n := estimateCompactionTokens(body); n > c.compactionPromptBodyBudgetTokens(nil) || req.Options["num_predict"].(int) <= 1 {
				t.Fatalf("body %d tokens, options %v", n, req.Options)
			}
			for _, want := range []string{"Previous summary:", "example.txt", "tool argument truncated", "update example.txt"} {
				if !strings.Contains(body, want) {
					t.Errorf("missing %q", want)
				}
			}
			if msgs[3].ToolCalls[0].Function.Arguments.String() != original {
				t.Fatal("mutated original tool arguments")
			}
		})
	}
}

func TestCompactionStopsBeforeSendingOversizedPrompt(t *testing.T) {
	client := &fakeClient{}
	c := SimpleCompactor{Client: client, Options: CompactionOptions{ContextWindowTokens: 100}}
	msgs := []api.Message{{Role: "user", Content: strings.Repeat("keep me", 100)}}
	res, err := c.MaybeCompact(t.Context(), CompactionRequest{Messages: msgs, Force: true})
	if err == nil || len(client.requests) != 0 || res.Compacted || len(res.Messages) != 1 || res.Messages[0].Content != msgs[0].Content {
		t.Fatalf("result %+v, requests %d, err %v", res, len(client.requests), err)
	}
}

func TestCompactionPreservesNonCompactionSummaryToolCalls(t *testing.T) {
	t.Run("retained suffix keeps assistant call and avoids orphaned tool results", func(t *testing.T) {
		client := &fakeClient{responses: [][]api.ChatResponse{
			{{Done: true, Message: api.Message{Role: "assistant", Content: "earlier work"}}},
		}}
		c := SimpleCompactor{
			Client: client,
			Options: CompactionOptions{
				ContextWindowTokens: 16000,
				KeepUserTurns:       1,
			},
		}
		assistantTurn := api.Message{
			Role: "assistant",
			ToolCalls: []api.ToolCall{
				{ID: "call-1", Function: api.ToolCallFunction{Name: "bash"}},
				{ID: "call-2", Function: api.ToolCallFunction{Name: CompactionToolName}},
			},
		}
		msgs := []api.Message{
			{Role: "user", Content: "old request"},
			{Role: "assistant", Content: strings.Repeat("old answer ", 40)},
			{Role: "user", Content: "recent request"},
			assistantTurn,
			{Role: "tool", ToolName: "bash", ToolCallID: "call-1", Content: "ok"},
			{Role: "tool", ToolName: CompactionToolName, ToolCallID: "call-2", Content: "Error: unknown tool: summary"},
			{Role: "assistant", Content: "done"},
		}

		res, err := c.MaybeCompact(t.Context(), CompactionRequest{Messages: msgs, Force: true})
		if err != nil || !res.Compacted {
			t.Fatalf("compacted=%t, err=%v", res.Compacted, err)
		}
		assertCompactionSummaryPair(t, res.Messages[:2])
		suffix := res.Messages[2:]
		if len(suffix) != 5 {
			t.Fatalf("suffix len = %d, want 5: %#v", len(suffix), suffix)
		}
		if suffix[1].Role != "assistant" || len(suffix[1].ToolCalls) != 2 || suffix[1].ToolCalls[0].ID != "call-1" || suffix[1].ToolCalls[1].ID != "call-2" {
			t.Fatalf("assistant tool-call message was dropped or altered: %#v", suffix)
		}
	})

	t.Run("text-only conversion leaves non-compaction summary tool calls intact", func(t *testing.T) {
		msgs := []api.Message{
			{Role: "user", Content: "recent request"},
			{
				Role: "assistant",
				ToolCalls: []api.ToolCall{
					{ID: "call-1", Function: api.ToolCallFunction{Name: CompactionToolName}},
					{ID: "call-2", Function: api.ToolCallFunction{Name: "bash"}},
				},
			},
			{Role: "tool", ToolName: CompactionToolName, ToolCallID: "call-1", Content: CompactionSummaryMessagePrefix + "not synthetic"},
			{Role: "tool", ToolName: "bash", ToolCallID: "call-2", Content: "ok"},
		}
		if IsCompactionToolCall(msgs[1]) {
			t.Fatalf("non-compaction assistant call misidentified as compaction call: %#v", msgs[1])
		}
		if IsCompactionToolResult(msgs[2]) || IsCompactionSummary(msgs[2]) {
			t.Fatalf("non-compaction tool result misidentified as compaction summary: %#v", msgs[2])
		}
		s := Session{DisableTools: true}
		req := s.ChatRequest(RunOptions{Model: "text"}, msgs)
		if len(req.Messages) != len(msgs) {
			t.Fatalf("ChatRequest rewrote non-compaction summary messages: got %d, want %d (%#v)", len(req.Messages), len(msgs), req.Messages)
		}
		if req.Messages[1].Role != "assistant" || req.Messages[2].Role != "tool" {
			t.Fatalf("unexpected message roles after ChatRequest: %#v", req.Messages)
		}
	})
}
