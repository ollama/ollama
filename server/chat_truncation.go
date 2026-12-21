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
	send := func(r T) {
		truncate = false
		respond(r)
	}
	var cuts []int
	current := msgs
	for ctx.Err() == nil {
		err := run(current, send)
		if err == nil && len(current) < len(msgs) {
			slog.Debug("truncated chat history", "truncated", len(msgs)-len(current))
		}
		overflow, ok := errors.AsType[*llm.ContextOverflowError](err)
		if !truncate || !ok || overflow.ContextLength <= 0 || overflow.PromptTokens < overflow.ContextLength {
			return err
		}
		if cuts == nil {
			cuts = chatHistoryCuts(msgs)
		}
		if len(cuts) == 0 {
			return err
		}

		// The first cut is the smallest safe retry. Skip counting if
		// that should suffice, but search if the retry also overflows.
		deficit := overflow.PromptTokens - overflow.ContextLength + 1
		tryOne := len(current) == len(msgs) && deficit <= overflow.PromptTokens/len(cuts)
		if count != nil && len(cuts) > 1 && !tryOne {
			i, err := chatHistoryStart(msgs, cuts, overflow, count)
			if err != nil && !errors.Is(err, errors.ErrUnsupported) {
				return err
			}
			cuts = cuts[i:]
			count = nil // Try subsequent cuts in order if the runner disagrees.
		}
		current = chatMessagesFrom(msgs, cuts[0])
		cuts = cuts[1:]
	}
	return ctx.Err()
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
			id := msg.ToolCallID
			if pending == 0 || (id != "" && calls[id] == 0) {
				return nil
			}
			if id != "" {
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

// Find the first cut that fits. If the estimate falls short, refine it
// once using the observed savings. Check the adjacent longer history
// before falling back to binary search.
func chatHistoryStart(msgs []api.Message, cuts []int, overflow *llm.ContextOverflowError, count func([]api.Message) (int, error)) (int, error) {
	total, limit := overflow.PromptTokens, overflow.ContextLength
	lo, hi := 0, len(cuts)-1
	// cuts[0] drops one exchange. Leave one token for output.
	estimate := func(exchanges, tokens int) int {
		return min(hi-1, (exchanges*(total-limit+1)-1)/tokens)
	}
	i := estimate(len(cuts), total)
	for attempt := 0; lo < hi; attempt++ {
		n, err := count(chatMessagesFrom(msgs, cuts[i]))
		if err != nil {
			return 0, err
		}
		if n < limit {
			hi = i
			if attempt < 2 {
				i--
				continue
			}
		} else {
			lo = i + 1
			if attempt == 0 && n < total {
				i = estimate(lo, total-n)
				continue
			}
		}
		i = (lo + hi) / 2
	}
	return lo, nil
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
