package server

import (
	"context"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/template"
)

const chatMLTemplate = `{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
`

func truncationHistory(n int) []api.Message {
	msgs := make([]api.Message, n)
	for i := range msgs {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		msgs[i] = api.Message{Role: role, Content: fmt.Sprintf("message%d", i)}
	}
	return msgs
}

func TestChatPromptTruncation(t *testing.T) {
	m := &Model{Config: testConfigWithRenderer("qwen3.5")}
	calls := 0
	tokenize := func(_ context.Context, prompt string, _ []llm.PromptSegment) ([]int, error) {
		calls++
		// One token per completed message.
		return make([]int, strings.Count(prompt, "<|im_end|>")), nil
	}
	opts := api.DefaultOptions()
	history := truncationHistory(129)
	for _, system := range [][]api.Message{nil, {{Role: "system", Content: "instructions"}}} {
		msgs := slices.Concat(system, history)
		// Exercise every possible cut, including a final user message
		// that cannot fit alongside the system message.
		for limit := 1; limit <= len(msgs)+1; limit++ {
			opts.NumCtx = limit
			calls = 0
			got, _, _, err := chatPrompt(t.Context(), m, tokenize, &opts, msgs, nil, nil, true)
			if err != nil {
				t.Fatal(err)
			}
			keep := min(len(history), max(1, limit-len(system)))
			want, err := renderPrompt(m, slices.Concat(system, history[len(history)-keep:]), nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Fatalf("limit %d (-want +got):\n%s", limit, diff)
			}
			maxCalls := 3 // Full prompt, exact estimate, and its neighbor.
			if limit >= len(msgs) {
				maxCalls = 1
			} else if limit == len(msgs)-1 {
				maxCalls = 2
			}
			if calls > maxCalls {
				t.Fatalf("limit %d took %d calls, want at most %d", limit, calls, maxCalls)
			}
		}
	}
}

func TestTruncateNativeChatMessagesWithoutTemplateMetadata(t *testing.T) {
	// A runner can add a conditional header. The first fit is at cut 3,
	// even though cut 8 is too long.
	req := llm.ChatRequest{Messages: truncationHistory(11)}
	checks := 0
	r := &mockRunner{TemplateFn: func(_ context.Context, candidate llm.ChatRequest) (string, error) {
		n := len(candidate.Messages)
		if want := len(req.Messages) - checks; n != want {
			t.Fatalf("checked %d messages, want %d", n, want)
		}
		checks++
		if candidate.Messages[0].Role == "user" {
			n += 12
		}
		return strings.Repeat("word ", n), nil
	}}
	opts := api.DefaultOptions()
	for _, tc := range []struct{ limit, cut int }{
		{23, 0}, // The full prompt fits exactly.
		{8, 3},  // The first fit precedes a shorter history that is too long.
		{1, 10}, // Keep the final user message even if it cannot fit.
	} {
		checks = 0
		opts.NumCtx = tc.limit
		got, err := truncateNativeChatMessages(t.Context(), &Model{}, r, &opts, req, true)
		if err != nil {
			t.Fatal(err)
		}
		if diff := cmp.Diff(req.Messages[tc.cut:], got); diff != "" {
			t.Fatalf("limit %d (-want +got):\n%s", tc.limit, diff)
		}
		if checks != tc.cut+1 {
			t.Fatalf("limit %d took %d checks, want %d", tc.limit, checks, tc.cut+1)
		}
	}
}

func TestChatPromptOrderedScan(t *testing.T) {
	m := &Model{Config: testConfigWithRenderer("qwen3.5")}
	opts := api.DefaultOptions()
	opts.NumCtx = 1
	for _, tc := range []struct {
		name    string
		tools   api.Tools
		index   int
		message api.Message
	}{
		{name: "tools", tools: api.Tools{{Type: "function"}}},
		{name: "images", index: 8, message: api.Message{Role: "user", Images: []api.ImageData{{1}}}},
		{name: "reasoning", index: 7, message: api.Message{Role: "assistant", Thinking: "thinking"}},
		{name: "interleaved system", index: 8, message: api.Message{Role: "system", Content: "later system"}},
		{name: "tool response", index: 10, message: api.Message{Role: "user", Content: "<tool_response>ok</tool_response>"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			msgs := truncationHistory(11)
			if tc.message.Role != "" {
				msgs[tc.index] = tc.message
			}
			calls := 0
			tokenize := func(_ context.Context, _ string, _ []llm.PromptSegment) ([]int, error) {
				calls++
				return []int{1, 2}, nil // No candidate fits.
			}
			if _, _, _, err := chatPrompt(t.Context(), m, tokenize, &opts, msgs, tc.tools, nil, true); err != nil {
				t.Fatal(err)
			}
			if calls != len(msgs) {
				t.Fatalf("checked %d cuts, want %d", calls, len(msgs))
			}
		})
	}
}

func TestTruncateNativeChatMessagesKeepsSystemImages(t *testing.T) {
	m := &Model{ProjectorPaths: []string{"vision"}}
	r := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		return strings.Repeat("word ", len(req.Messages)), nil
	}}
	msgs := []api.Message{
		{Role: "system", Content: "first"},
		{Role: "user", Content: "old"},
		{Role: "system", Content: "second", Images: []api.ImageData{{1}}},
		{Role: "assistant", Content: "old answer"},
		{Role: "user", Content: "latest"},
	}
	opts := api.DefaultOptions()
	opts.NumCtx = 768 + 3
	got, err := truncateNativeChatMessages(t.Context(), m, r, &opts, llm.ChatRequest{Messages: msgs}, true)
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff([]api.Message{msgs[0], msgs[2], msgs[4]}, got); diff != "" {
		t.Fatalf("system messages and final turn (-want +got):\n%s", diff)
	}
}

func TestChatPromptConditionalHeader(t *testing.T) {
	tmpl, err := template.Parse(`{{if eq (index .Messages 0).Role "user"}}` + strings.Repeat("header ", 12) + `{{end}}{{range .Messages}}{{.Content}} {{end}}`)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Template: tmpl}
	msgs := truncationHistory(11)
	opts := api.DefaultOptions()
	opts.NumCtx = 8
	got, _, _, err := chatPrompt(t.Context(), m, promptTokenizer(&mockRunner{}), &opts, msgs, nil, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	want, err := renderPrompt(m, msgs[3:], nil, nil)
	if err != nil || got != want {
		t.Fatalf("got %q, want %q (error %v)", got, want, err)
	}
}

func TestChatPromptRetainsMeasuredSuffix(t *testing.T) {
	tmpl, err := template.Parse(chatMLTemplate)
	if err != nil {
		t.Fatal(err)
	}
	opts := api.DefaultOptions()
	system := []api.Message{{Role: "system", Content: "instructions"}}
	msgs := truncationHistory(33)
	// Skew the estimate in both directions as the cut moves past this turn.
	msgs[12].Content = strings.Repeat("long answer ", 100)
	calls := 0
	tokenize := func(_ context.Context, p string, _ []llm.PromptSegment) ([]int, error) {
		calls++
		return make([]int, len(p)), nil
	}
	for _, m := range []*Model{{Config: testConfigWithRenderer("qwen3.5")}, {Template: tmpl}} {
		for _, n := range []int{1, 3, len(msgs)} {
			for i := range n {
				want, err := renderPrompt(m, slices.Concat(system, msgs[i:n]), nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				opts.NumCtx = len(want)
				if i == n-1 {
					opts.NumCtx = 1 // Even the shortest prompt is too large.
				}
				calls = 0
				got, _, _, err := chatPrompt(t.Context(), m, tokenize, &opts, slices.Concat(system, msgs[:n]), nil, nil, true)
				if err != nil || got != want || calls > 8 {
					t.Fatalf("length %d, cut %d, calls %d, err %v: got %q, want %q", n, i, calls, err, got, want)
				}
			}
		}
	}
}

func BenchmarkChatPromptTruncation(b *testing.B) {
	// TestMain enables debug output for every truncated prompt.
	logger := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(logger) })

	m := &Model{Config: testConfigWithRenderer("qwen3.5")}
	msgs := truncationHistory(129)
	tokenize := promptTokenizer(&mockRunner{})
	opts := api.DefaultOptions()
	for _, limit := range []int{4096, 64} {
		b.Run(fmt.Sprintf("ctx%d", limit), func(b *testing.B) {
			opts.NumCtx = limit
			checks := 0
			countingTokenize := func(ctx context.Context, prompt string, segments []llm.PromptSegment) ([]int, error) {
				checks++
				return tokenize(ctx, prompt, segments)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, _, _, err := chatPrompt(b.Context(), m, countingTokenize, &opts, msgs, nil, nil, true); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(checks)/float64(b.N), "checks/op")
		})
	}
}
