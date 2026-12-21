package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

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

func TestChatHistoryCuts(t *testing.T) {
	sys := api.Message{Role: "system", Content: "rule", Images: []api.ImageData{{2}}}
	dev := api.Message{Role: "developer", Content: "more rules"}
	user := api.Message{Role: "user", Content: "question", Images: []api.ImageData{{3}}}
	answer := api.Message{Role: "assistant", Content: "answer"}
	call := api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}}
	result1 := api.Message{Role: "tool", ToolCallID: "a", Content: "one"}
	result2 := api.Message{Role: "tool", ToolCallID: "b", Content: "two"}
	current := api.Message{Role: "user", Content: "current"}
	for _, tc := range []struct {
		name       string
		msgs, want []api.Message
	}{
		{"remove completed tools", []api.Message{sys, user, call, result2, result1, answer, current}, []api.Message{sys, current}},
		{"keep active tools", []api.Message{sys, user, answer, current, call, result1, result2}, []api.Message{sys, current, call, result1, result2}},
		{"keep prefill", []api.Message{sys, user, answer, current, answer}, []api.Message{sys, current, answer}},
		{"interleaved instructions", []api.Message{sys, user, dev, answer, current}, []api.Message{sys, dev, current}},
		{"interleaved system", []api.Message{sys, user, sys, answer, dev, current}, []api.Message{sys, sys, dev, current}},
		{"multiple user parts", []api.Message{user, answer, current, user}, []api.Message{current, user}},
		{"orphan tool", []api.Message{user, answer, current, result1}, nil},
		{"parallel legacy tools", []api.Message{user, call, {Role: "tool"}, {Role: "tool"}, answer, current}, []api.Message{current}},
		{"no output yet", []api.Message{sys, user, current}, nil},
		{"unresolved tools", []api.Message{sys, user, call, result2, current, result1}, nil},
		{"last user only", []api.Message{sys, current}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []api.Message
			if cuts := chatHistoryCuts(tc.msgs); len(cuts) > 0 {
				got = chatMessagesFrom(tc.msgs, cuts[0])
			}
			if !cmp.Equal(got, tc.want, argsComparer) {
				t.Fatalf("cut returned %+v", got)
			}
		})
	}
}

func TestChatRetryGuards(t *testing.T) {
	msgs := truncationHistory(3)
	overflow := &llm.ContextOverflowError{PromptTokens: 4096, ContextLength: 2048}
	other := api.StatusError{StatusCode: 400, ErrorMessage: "request (4096 tokens) exceeds the available context size (2048 tokens), try increasing it"}
	for _, tc := range []struct {
		name                        string
		truncate, started, canceled bool
		failure, want               error
		calls                       int
	}{
		{"default", true, false, false, overflow, nil, 2},
		{"disabled", false, false, false, overflow, overflow, 1},
		{"partial output", true, true, false, overflow, overflow, 1},
		{"canceled", true, false, true, overflow, context.Canceled, 1},
		{"other 400", true, false, false, other, other, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			calls := 0
			err := chatWithTruncation(ctx, msgs, tc.truncate, nil, func(m []api.Message, send func(string)) error {
				calls++
				if calls > 1 {
					if !cmp.Equal(m, msgs[2:]) {
						t.Fatal(m)
					}
					return nil
				}
				if tc.started {
					send("partial")
				}
				if tc.canceled {
					cancel()
				}
				return tc.failure
			}, func(string) {})
			if !errors.Is(err, tc.want) || calls != tc.calls {
				t.Fatalf("calls %d err %v", calls, err)
			}
		})
	}
}

// Compare every token boundary with an ordered scan. Some exchanges cost
// much more than the average, and the pinned prefix can dominate the input.
func TestChatTruncation(t *testing.T) {
	for _, skew := range []bool{false, true} {
		msgs := append([]api.Message{{Role: "system", Content: "rules"}}, truncationHistory(129)...)
		if skew {
			msgs[0].Content = strings.Repeat("rule ", 200)
			msgs[17].Content = strings.Repeat("large ", 350)
			msgs[94].Content = strings.Repeat("answer ", 83)
		}
		size := func(candidate []api.Message) int {
			n := 0
			for _, msg := range candidate {
				n += len(strings.Fields(msg.Content))
			}
			return n
		}
		for limit := 1; limit <= size(msgs)+1; limit++ {
			want := msgs
			for len(want) > 2 && size(want) >= limit {
				want = slices.Concat(msgs[:1], want[3:])
			}
			attempts, checks := 0, 0
			count := func(m []api.Message) (int, error) {
				checks++
				return size(m), nil
			}
			run := func(m []api.Message, send func(string)) error {
				attempts++
				if attempts == 1 && (len(m) != len(msgs) || checks != 0) {
					t.Fatal("expected the full request before any counts")
				}
				if n := size(m); n >= limit {
					return &llm.ContextOverflowError{PromptTokens: n, ContextLength: limit}
				}
				if diff := cmp.Diff(want, m); diff != "" {
					t.Fatalf("limit %d (-want +got)\n%s", limit, diff)
				}
				send("ok")
				return nil
			}
			err := chatWithTruncation(t.Context(), msgs, true, count, run, func(string) {})
			var overflow *llm.ContextOverflowError
			if n := size(want); n >= limit {
				if !errors.As(err, &overflow) || overflow.PromptTokens != n {
					t.Fatalf("limit %d error %v, want overflow with %d tokens", limit, err, n)
				}
			} else if err != nil {
				t.Fatalf("limit %d: %v", limit, err)
			}
			if attempts > 2 || checks > 9 || !skew && checks > 3 || size(msgs) < limit && checks != 0 {
				t.Fatalf("limit %d, skew %t: %d attempts, %d checks", limit, skew, attempts, checks)
			}
		}
	}
}

func TestChatTruncationFallback(t *testing.T) {
	// A custom template can add a header when the first exchange changes.
	// Without exact counts, retry whole exchanges in order.
	var sizes []int
	count := func([]api.Message) (int, error) { return 0, errors.ErrUnsupported }
	err := chatWithTruncation(t.Context(), truncationHistory(13), true, count, func(m []api.Message, send func(string)) error {
		sizes = append(sizes, len(m))
		if len(m) != 9 {
			return &llm.ContextOverflowError{PromptTokens: 100, ContextLength: 10}
		}
		return nil
	}, func(string) {})
	if err != nil || !slices.Equal(sizes, []int{13, 11, 9}) {
		t.Fatalf("tried %v, error %v", sizes, err)
	}
}

func TestChatRetryVerifiesCount(t *testing.T) {
	// The measured cut appears to fit but the runner rejects it. Keep
	// removing complete exchanges until generation actually succeeds.
	var sizes []int
	count := func(m []api.Message) (int, error) { return len(m), nil }
	run := func(m []api.Message, send func(string)) error {
		sizes = append(sizes, len(m))
		if len(m) >= 5 {
			return &llm.ContextOverflowError{PromptTokens: len(m) + 1, ContextLength: 6}
		}
		send("ok")
		return nil
	}
	err := chatWithTruncation(t.Context(), truncationHistory(9), true, count, run, func(string) {})
	if err != nil || !slices.Equal(sizes, []int{9, 5, 3}) {
		t.Fatalf("tried %v, error %v", sizes, err)
	}
}

func TestChatHandlerOversizedCurrentRequest(t *testing.T) {
	for _, native := range []bool{true, false} {
		t.Run(fmt.Sprintf("native=%t", native), func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			t.Setenv("OLLAMA_GO_TEMPLATE", "0")
			tmpl := ""
			if !native {
				t.Setenv("OLLAMA_GO_TEMPLATE", "1")
				tmpl = "{{range .Messages}}{{.Content}} {{end}}"
			}
			const question = "keep my entire request"
			overflow := &llm.ContextOverflowError{PromptTokens: 8, ContextLength: 8}
			calls := 0
			r := &mockRunner{
				contextLength: 8,
				ChatFn: func(_ context.Context, in llm.ChatRequest, _ func(llm.ChatResponse)) error {
					calls++
					if in.Messages[len(in.Messages)-1].Content != question {
						return fmt.Errorf("question changed")
					}
					return overflow
				},
				CompletionFn: func(_ context.Context, in llm.CompletionRequest, _ func(llm.CompletionResponse)) error {
					calls++
					if in.Truncate || !strings.Contains(in.Prompt, question) {
						return fmt.Errorf("question could be truncated")
					}
					return overflow
				},
			}
			s := newServerWithMockRunner(t, r)
			createMinimalGGUFModel(t, s, "chat-overflow", gguftest.KV{"tokenizer.chat_template": "{{ messages[0]['content'] }}"}, tmpl, nil)
			for _, stream := range []bool{false, true} {
				calls = 0
				w := createRequest(t, s.ChatHandler, api.ChatRequest{Model: "chat-overflow", Messages: []api.Message{
					{Role: "system", Content: "rule"}, {Role: "user", Content: "old"}, {Role: "assistant", Content: "done"}, {Role: "user", Content: question},
				}, Stream: &stream})
				if w.Code != http.StatusBadRequest || calls != 2 || !strings.Contains(w.Body.String(), overflow.Error()) {
					t.Fatalf("stream %t, %d calls, HTTP %d: %s", stream, calls, w.Code, w.Body.String())
				}
			}
		})
	}
}

func BenchmarkChatTruncation(b *testing.B) {
	old := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(old) })
	msgs := append([]api.Message{{Role: "system", Content: "rule"}}, truncationHistory(129)...)
	for _, limit := range []int{131, 47} {
		b.Run(fmt.Sprintf("context=%d", limit), func(b *testing.B) {
			checks := 0
			count := func(m []api.Message) (int, error) {
				checks++
				return len(m), nil
			}
			run := func(m []api.Message, _ func(string)) error {
				if len(m) >= limit {
					return &llm.ContextOverflowError{PromptTokens: len(m), ContextLength: limit}
				}
				return nil
			}
			b.ReportAllocs()
			for b.Loop() {
				if err := chatWithTruncation(b.Context(), msgs, true, count, run, func(string) {}); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(checks)/float64(b.N), "counts/op")
		})
	}
}
