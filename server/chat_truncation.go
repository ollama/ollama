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
	started := false
	send := func(r T) {
		started = true
		respond(r)
	}

	var cuts []int
	current := msgs
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := run(current, send)
		if err == nil && len(current) < len(msgs) {
			slog.Debug("truncated chat history", "truncated", len(msgs)-len(current))
		}
		var overflow *llm.ContextOverflowError
		if !truncate || started || !errors.As(err, &overflow) {
			return err
		}

		if cuts == nil {
			cuts = chatHistoryCuts(msgs)
			if count != nil && len(cuts) > 1 {
				first, err := chatHistoryStart(msgs, cuts, overflow, count)
				if err != nil && !errors.Is(err, errors.ErrUnsupported) {
					return err
				}
				cuts = cuts[first:]
			}
		}
		// Without a counter, or if the measured cut still overflows,
		// let the runner try the remaining exchanges in order.
		if len(cuts) == 0 {
			return err
		}
		current = chatMessagesFrom(msgs, cuts[0])
		cuts = cuts[1:]
	}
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
			if pending == 0 {
				return nil
			}
			if id := msg.ToolCallID; id != "" {
				if calls[id] == 0 {
					return nil
				}
				calls[id]--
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
func chatHistoryStart(msgs []api.Message, cuts []int, overflow *llm.ContextOverflowError, count func([]api.Message) (int, error)) (int, error) {
	total, budget := overflow.PromptTokens, overflow.ContextLength-1
	if total <= budget || budget < 0 {
		return 0, overflow
	}
	// lo overflows. hi either fits or is the current request alone,
	// which the runner must accept in full or reject with its own error.
	lo, hi := 0, len(cuts)
	probe := min(hi-1, hi-hi*budget/total)
	for attempt := 0; lo+1 < hi; attempt++ {
		n, err := count(chatMessagesFrom(msgs, cuts[probe-1]))
		if err != nil {
			return 0, err
		}
		if n <= budget {
			hi = probe
			if attempt < 2 {
				probe--
				continue
			}
		} else {
			lo = probe
			if attempt == 0 && n < total {
				// Re-estimate using the measured savings per exchange.
				saved := total - n
				probe = min(hi-1, (lo*(total-budget)+saved-1)/saved)
				continue
			}
		}
		probe = (lo + hi) / 2
	}
	return hi - 1, nil
}

// chatMessagesFrom retains all instructions and the suffix at start.
// Give each render its own slice because templates can merge adjacent turns.
func chatMessagesFrom(msgs []api.Message, start int) []api.Message {
	var system []api.Message
	for _, msg := range msgs[:start] {
		if msg.Role == "system" || msg.Role == "developer" {
			system = append(system, msg)
		}
	}
	return append(system, msgs[start:]...)
}
