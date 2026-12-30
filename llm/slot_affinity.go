package llm

import (
	"hash/maphash"
	"sync"
)

// Keep only a fingerprint of each completed prompt. llama-server still checks
// the actual tokens before reusing any KV state.
type slotAffinity struct {
	mu       sync.Mutex
	seed     maphash.Seed
	slots    []*slotPrompt
	unpinned int
}

type slotPrompt struct {
	size int
	hash uint64
}

// unpinnedSlot tracks an in-flight request sent without an explicit slot.
// Until llama-server reports its assigned slot, the request may occupy any
// slot that still carries a hint.
type unpinnedSlot struct {
	affinity *slotAffinity
	observed bool
}

// take prefers the longest completed prompt extended by this turn. Consume
// the hint so concurrent branches of a conversation don't queue on one slot.
// While an unpinned request is in flight, leave hints untouched and request no
// slot: that request may already have taken one of them.
func (a *slotAffinity) take(prompt string) *int {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.unpinned > 0 {
		return nil
	}
	best, longest := -1, 0
	for id, p := range a.slots {
		if p != nil && p.size > longest && p.size < len(prompt) && maphash.String(a.seed, prompt[:p.size]) == p.hash {
			best, longest = id, p.size
		}
	}
	if best < 0 {
		return nil
	}
	a.slots[best] = nil
	return &best
}

func (a *slotAffinity) beginUnpinned() *unpinnedSlot {
	a.mu.Lock()
	a.unpinned++
	a.mu.Unlock()
	return &unpinnedSlot{affinity: a}
}

// assigned records that llama-server identified this request's slot.
func (u *unpinnedSlot) assigned() {
	if u != nil {
		u.observed = true
	}
}

// done releases the unpinned request. If its slot was never identified, it
// may have changed the KV state of any slot, so drop every earlier hint.
func (u *unpinnedSlot) done() {
	if u == nil {
		return
	}
	a := u.affinity
	a.mu.Lock()
	defer a.mu.Unlock()
	a.unpinned--
	if !u.observed {
		a.slots = nil
	}
}

// observe invalidates a previous hint as soon as the runner reports the
// assigned slot, even if this stream subsequently fails.
func (a *slotAffinity) observe(id, parallel int) *slotPrompt {
	if parallel <= 1 || id < 0 || id >= parallel {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.slots == nil {
		a.slots = make([]*slotPrompt, parallel)
		a.seed = maphash.MakeSeed()
	}
	// A previous stream may still be draining. Give each assignment its own
	// record so a late completion cannot overwrite the newer prompt.
	a.slots[id] = new(slotPrompt)
	return a.slots[id]
}

func (a *slotAffinity) remember(slot *slotPrompt, prompt string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	*slot = slotPrompt{len(prompt), maphash.String(a.seed, prompt)}
}
