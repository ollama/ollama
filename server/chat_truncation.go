package server

import (
	"context"
	"errors"
	"log/slog"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

// Only retry a prompt rejected before the first runner callback. A parser
// may have consumed output even if the client hasn't seen any text yet.
func chatWithTruncation[T any](
	ctx context.Context, msgs []api.Message, truncate bool,
	count func([]api.Message) (int, error),
	run func([]api.Message, func(T)) error,
	respond func(T),
) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	started := false
	send := func(r T) {
		started = true
		respond(r)
	}

	err := run(msgs, send)
	var overflow *llm.ContextOverflowError
	if !truncate || started || !errors.As(err, &overflow) {
		return err
	}

	cuts := chatHistoryCuts(msgs)
	if count != nil && len(cuts) > 1 {
		first, err := chatHistoryStart(cuts, overflow, func(i int) (int, error) {
			if err := ctx.Err(); err != nil {
				return 0, err
			}
			return count(chatMessagesFrom(msgs, i))
		})
		if err != nil && !errors.Is(err, errors.ErrUnsupported) {
			return err
		}
		cuts = cuts[first:]
	}

	// The runner has the final say. If it can't count a rendered prompt
	// (e.g. media), try the complete exchanges in order.
	for _, cut := range cuts {
		if err := ctx.Err(); err != nil {
			return err
		}
		candidate := chatMessagesFrom(msgs, cut)
		err = run(candidate, send)
		if err == nil {
			slog.Debug("truncated chat history", "truncated", len(msgs)-len(candidate))
			return nil
		}
		if started || !errors.As(err, &overflow) {
			break
		}
	}
	return err
}

// A cut starts a new user request after a complete exchange. Keep adjacent
// user messages, assistant prefills and tool calls with their results.
func chatHistoryCuts(msgs []api.Message) []int {
	var cuts []int
	var user, answered bool
	var pending int
	calls := make(map[string]int)
	for i, msg := range msgs {
		switch msg.Role {
		case "system", "developer":
		case "user":
			if user && answered && pending == 0 {
				cuts = append(cuts, i)
			}
			user, answered = true, false
		case "assistant":
			answered = len(msg.ToolCalls) == 0
			for _, call := range msg.ToolCalls {
				pending++
				calls[call.ID]++
			}
		case "tool":
			// Older clients omit result IDs. Wait for the whole batch
			// and validate any IDs that were supplied.
			if pending == 0 || (msg.ToolCallID != "" && calls[msg.ToolCallID] == 0) {
				return nil
			}
			if msg.ToolCallID != "" {
				calls[msg.ToolCallID]--
			}
			pending--
			if pending == 0 {
				clear(calls)
			}
		default:
			return nil
		}
	}
	return cuts
}

// The runner requires room for at least one output token. Estimate how
// many exchanges to remove, then verify the fit and the adjacent longer
// history. Bisect if the estimate was off by more than one exchange.
func chatHistoryStart(cuts []int, overflow *llm.ContextOverflowError, count func(int) (int, error)) (int, error) {
	total, budget := overflow.PromptTokens, overflow.ContextLength-1
	if total <= budget || budget < 0 {
		return 0, overflow
	}
	// lo overflows. hi either fits or is the current request alone,
	// which the runner must accept in full or reject with its own error.
	lo, hi := 0, len(cuts)
	probe := min(hi-1, hi-hi*budget/total)
	for attempt := 0; lo+1 < hi; attempt++ {
		n, err := count(cuts[probe-1])
		if err != nil {
			return 0, err
		}
		if n <= budget {
			hi = probe
		} else {
			lo = probe
		}

		switch {
		case attempt < 2 && n <= budget:
			probe--
		case attempt == 0 && n < total:
			// The retained instructions or media can dominate the prompt.
			// Refine the estimate using the actual savings from the first cut.
			saved := total - n
			probe = min(hi-1, probe+(probe*(n-budget)+saved-1)/saved)
		default:
			probe = lo + (hi-lo)/2
		}
	}
	return hi - 1, nil
}
