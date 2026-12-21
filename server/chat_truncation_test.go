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
	check := func(msgs, want []api.Message) {
		t.Helper()
		var got []api.Message
		if cuts := chatHistoryCuts(msgs); len(cuts) > 0 {
			got = chatMessagesFrom(msgs, cuts[0])
		}
		require.Equal(t, want, got)
	}
	check([]api.Message{sys, q, dev, a, sys, q}, []api.Message{sys, dev, sys, q})
	check([]api.Message{q, a, q, a}, []api.Message{q, a})
	check([]api.Message{q, a, q, q}, []api.Message{q, q})
	check([]api.Message{q, a, q, call, x, y}, []api.Message{q, call, x, y})
	check([]api.Message{q, call, y, x, a, q}, []api.Message{q})
	check([]api.Message{q, call, {Role: "tool"}, {Role: "tool"}, a, q}, []api.Message{q})
	check([]api.Message{q, call, x, a, q, y}, nil)
	check([]api.Message{q, a, q, x}, nil)
	check([]api.Message{q, call, x, x, a, q}, nil)
	check([]api.Message{sys, q, q}, nil)
}

func truncationHistory(n int) []api.Message {
	msgs := []api.Message{{Role: "system", Content: "s"}}
	for range n {
		msgs = append(msgs, api.Message{Role: "user", Content: "q"}, api.Message{Role: "assistant", Content: "a"})
	}
	return append(msgs, api.Message{Role: "user", Content: "?"})
}

// Use one token per byte to compare every cutoff with an ordered scan.
func TestChatTruncation(t *testing.T) {
	msgs := truncationHistory(64)
	for _, skew := range []bool{false, true} {
		if skew {
			msgs[0].Content = strings.Repeat("s", 200)
			msgs[17].Content = strings.Repeat("q", 350)
			msgs[94].Content = strings.Repeat("a", 83)
		}
		total := chatSize(msgs)
		for limit := 1; limit <= total+1; limit++ {
			want := msgs
			for len(want) > 2 && chatSize(want) >= limit {
				want = slices.Concat(msgs[:1], want[3:])
			}
			got, checks, attempts, err := truncateTestChat(t.Context(), msgs, limit)
			require.Equal(t, want, got, "limit %d", limit)
			require.Equal(t, chatSize(want) >= limit, err != nil)
			// A misleading estimate can cost one extra rejected request.
			if attempts > 3 || checks > 9 || !skew && (attempts > 2 || checks > 3) {
				t.Fatalf("limit %d: %d attempts, %d checks", limit, attempts, checks)
			}
			if limit >= total-1 {
				require.Zero(t, checks, "no count for a fit or one exchange")
			}
		}
	}
}

func chatSize(msgs []api.Message) int {
	n := 0
	for _, msg := range msgs {
		n += len(msg.Content)
	}
	return n
}

func truncateTestChat(ctx context.Context, msgs []api.Message, limit int) (got []api.Message, checks, attempts int, err error) {
	count := func(m []api.Message) (int, error) {
		checks++
		return chatSize(m), nil
	}
	run := func(m []api.Message, _ func(string)) error {
		if attempts == 0 && (len(m) != len(msgs) || checks != 0) {
			return errors.New("expected full history first")
		}
		attempts++
		got = m
		if n := chatSize(m); n >= limit {
			return &llm.ContextOverflowError{PromptTokens: n, ContextLength: limit}
		}
		return nil
	}
	err = chatWithTruncation(ctx, msgs, true, count, run, func(string) {})
	return
}

func TestChatRetries(t *testing.T) {
	full := &llm.ContextOverflowError{PromptTokens: 10, ContextLength: 6}
	other := api.StatusError{StatusCode: 400, ErrorMessage: full.Error()}
	msgs := truncationHistory(4)[1:]
	for _, tc := range []struct {
		name                      string
		disabled, started, cancel bool
		failure, countErr, want   error
		sizes                     []int
	}{
		{name: "disabled", disabled: true, failure: full, want: full, sizes: []int{9}},
		{name: "partial output", started: true, failure: full, want: full, sizes: []int{9}},
		{name: "canceled", cancel: true, failure: full, want: context.Canceled, sizes: []int{9}},
		{name: "other 400", failure: other, want: other, sizes: []int{9}},
		{name: "unsupported", failure: full, countErr: errors.ErrUnsupported, sizes: []int{9, 7, 5, 3}},
		{name: "measured cut overflows", failure: full, sizes: []int{9, 5, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var sizes []int
			count := func(m []api.Message) (int, error) { return len(m), tc.countErr }
			run := func(m []api.Message, send func(string)) error {
				sizes = append(sizes, len(m))
				if tc.started {
					send("partial")
				}
				if tc.cancel {
					cancel()
				}
				if len(m) >= 5 {
					return tc.failure
				}
				return nil
			}
			err := chatWithTruncation(ctx, msgs, !tc.disabled, count, run, func(string) {})
			require.ErrorIs(t, err, tc.want)
			require.Equal(t, tc.sizes, sizes)
		})
	}
}

func BenchmarkChatTruncation(b *testing.B) {
	old := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(old) })
	msgs := truncationHistory(64)
	for _, limit := range []int{131, 130, 47} {
		b.Run(fmt.Sprintf("context=%d", limit), func(b *testing.B) {
			checks := 0
			b.ReportAllocs()
			for b.Loop() {
				_, n, _, err := truncateTestChat(b.Context(), msgs, limit)
				if err != nil {
					b.Fatal(err)
				}
				checks += n
			}
			b.ReportMetric(float64(checks)/float64(b.N), "counts/op")
		})
	}
}
