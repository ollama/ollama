package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestChatHistoryCuts(t *testing.T) {
	sys := api.Message{Role: "system", Content: "rules", Images: []api.ImageData{{1}}}
	dev := api.Message{Role: "developer", Content: "instructions"}
	q := api.Message{Role: "user", Content: "question"}
	a := api.Message{Role: "assistant", Content: "answer"}
	call := api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}}
	x := api.Message{Role: "tool", ToolCallID: "a"}
	y := api.Message{Role: "tool", ToolCallID: "b"}
	for _, tc := range []struct {
		name       string
		msgs, want []api.Message
	}{
		{"instructions", []api.Message{sys, q, dev, a, sys, q}, []api.Message{sys, dev, sys, q}},
		{"prefill", []api.Message{q, a, q, a}, []api.Message{q, a}},
		{"user parts", []api.Message{q, a, q, q}, []api.Message{q, q}},
		{"active tools", []api.Message{q, a, q, call, x, y}, []api.Message{q, call, x, y}},
		{"completed tools", []api.Message{q, call, y, x, a, q}, []api.Message{q}},
		{"legacy tools", []api.Message{q, call, {Role: "tool"}, {Role: "tool"}, a, q}, []api.Message{q}},
		{"unresolved tools", []api.Message{q, call, x, a, q, y}, nil},
		{"orphan result", []api.Message{q, a, q, x}, nil},
		{"mismatched results", []api.Message{q, call, x, x, a, q}, nil},
		{"current request", []api.Message{sys, q, q}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got []api.Message
			if cuts := chatHistoryCuts(tc.msgs); len(cuts) > 0 {
				got = chatMessagesFrom(tc.msgs, cuts[0])
			}
			require.Equal(t, tc.want, got)
		})
	}
}

func TestChatRetryGuards(t *testing.T) {
	full := &llm.ContextOverflowError{PromptTokens: 9, ContextLength: 8}
	other := api.StatusError{StatusCode: 400, ErrorMessage: full.Error()}
	for _, tc := range []struct {
		name                      string
		truncate, started, cancel bool
		failure, want             error
	}{
		{"disabled", false, false, false, full, full},
		{"partial output", true, true, false, full, full},
		{"canceled", true, false, true, full, context.Canceled},
		{"other 400", true, false, false, other, other},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			calls := 0
			err := chatWithTruncation(ctx, truncationHistory(1), tc.truncate, nil, func(_ []api.Message, send func(string)) error {
				calls++
				if tc.started {
					send("partial")
				}
				if tc.cancel {
					cancel()
				}
				return tc.failure
			}, func(string) {})
			require.ErrorIs(t, err, tc.want)
			require.Equal(t, 1, calls)
		})
	}
}

func truncationHistory(exchanges int) []api.Message {
	msgs := []api.Message{{Role: "system", Content: "s"}}
	for range exchanges {
		msgs = append(msgs, api.Message{Role: "user", Content: "q"}, api.Message{Role: "assistant", Content: "a"})
	}
	return append(msgs, api.Message{Role: "user", Content: "?"})
}

// Compare every fit boundary with an ordered scan, including large pinned
// instructions and uneven exchanges. Each byte costs one token here.
func TestChatTruncation(t *testing.T) {
	size := func(m []api.Message) int {
		n := 0
		for _, msg := range m {
			n += len(msg.Content)
		}
		return n
	}
	msgs := truncationHistory(64)
	for _, skew := range []bool{false, true} {
		if skew {
			msgs[0].Content = strings.Repeat("s", 200)
			msgs[17].Content = strings.Repeat("q", 350)
			msgs[94].Content = strings.Repeat("a", 83)
		}
		for limit := 1; limit <= size(msgs)+1; limit++ {
			want := msgs
			for len(want) > 2 && size(want) >= limit {
				want = slices.Concat(msgs[:1], want[3:])
			}
			checks, attempts := 0, 0
			count := func(m []api.Message) (int, error) {
				checks++
				return size(m), nil
			}
			var got []api.Message
			run := func(m []api.Message, _ func(string)) error {
				if attempts == 0 && (len(m) != len(msgs) || checks != 0) {
					t.Fatal("expected full history first")
				}
				attempts++
				got = m
				if n := size(m); n >= limit {
					return &llm.ContextOverflowError{PromptTokens: n, ContextLength: limit}
				}
				return nil
			}
			err := chatWithTruncation(t.Context(), msgs, true, count, run, func(string) {})
			if len(got) != len(want) || size(got) != size(want) || (err != nil) != (size(want) >= limit) {
				t.Fatalf("limit %d: got %d messages, want %d, error %v", limit, len(got), len(want), err)
			}
			if attempts > 2 || checks > 9 || !skew && checks > 3 {
				t.Fatalf("limit %d: %d attempts, %d checks", limit, attempts, checks)
			}
		}
	}
}

func TestChatTruncationFallback(t *testing.T) {
	for _, tc := range []struct {
		name     string
		countErr error
		want     []int
	}{
		{"unsupported counter", errors.ErrUnsupported, []int{9, 7, 5, 3}},
		{"runner rejects measured cut", nil, []int{9, 5, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var sizes []int
			count := func(m []api.Message) (int, error) { return len(m), tc.countErr }
			run := func(m []api.Message, _ func(string)) error {
				sizes = append(sizes, len(m))
				if len(m) >= 5 {
					return &llm.ContextOverflowError{PromptTokens: len(m) + 1, ContextLength: 6}
				}
				return nil
			}
			require.NoError(t, chatWithTruncation(t.Context(), truncationHistory(4)[1:], true, count, run, func(string) {}))
			require.Equal(t, tc.want, sizes)
		})
	}
}

func BenchmarkChatTruncation(b *testing.B) {
	old := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(old) })
	msgs := truncationHistory(64)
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
