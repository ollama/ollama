//go:build cgo && (darwin || (linux && cuda))

package main

import (
	"context"
	"slices"
	"time"
)

// A slot owns the KV and convolution rings for one sequence. Only inputs
// actually sent to the GPU are cached. Re-evaluate the last matching token
// when the caller needs its logits again.
type slot struct {
	cached []int32
	floor  int // earliest position still in both rings, even across multiple rewinds
	*request
}

type request struct {
	ctx                       context.Context
	ids                       []int32
	maxNew, reused, generated int
	first                     time.Time
	out                       chan result
}

type result struct {
	id     int32
	reason string
	err    error
}

type token struct{ id, pos, slot uint32 }

func (s slot) prefix(prompt []int32) int {
	cache := s.cached
	i := 0
	for i < len(cache) && i+1 < len(prompt) && cache[i] == prompt[i] {
		i++
	}
	if i < s.floor {
		return 0
	}
	return i
}

func assign(slots []slot, req *request) {
	best, n := -1, -1
	for i, s := range slots {
		if s.request != nil {
			continue
		}
		if k := s.prefix(req.ids); k > n || k == n && len(s.cached) < len(slots[best].cached) {
			best, n = i, k
		}
	}
	req.reused = n
	s := &slots[best]
	s.request = req
	s.cached = s.cached[:n]
	if n == 0 {
		s.floor = 0
	}
}

// Prompt lookup is useful for code edits. Propose a short continuation
// from this request only. The GPU still checks every token greedily.
func propose(ids []int32, limit int) []int32 {
	const match = 4
	end := len(ids)
	for i := end - match - 1; i >= max(0, end-8192); i-- {
		if ids[i] == ids[end-match] && slices.Equal(ids[i:i+match], ids[end-match:]) {
			return ids[i+match : min(end, i+match+limit)]
		}
	}
	return nil
}

// One goroutine owns the GPU. Fill free slots between steps, chunk long
// prompts and keep each sequence's last row together at the end. Only
// those rows need the large vocabulary projection.
func schedule(queue <-chan *request, parallel int, step func([]token, int) ([]int32, error), eos func(int32) bool) {
	slots := make([]slot, parallel)
	active := 0
	for {
		if active == 0 {
			req, ok := <-queue
			if !ok {
				return
			}
			assign(slots, req)
			active++
		}
		for active < parallel && len(queue) > 0 {
			assign(slots, <-queue)
			active++
		}
		var rows, heads []token
		for i := range slots {
			s := &slots[i]
			if s.request == nil {
				continue
			}
			if s.ctx.Err() != nil {
				s.request = nil
				active--
				continue
			}
			end := min(len(s.ids), len(s.cached)+batch/active)
			for j := len(s.cached); j < end; j++ {
				v := token{uint32(s.ids[j]), uint32(j), uint32(i)}
				if j+1 == len(s.ids) {
					heads = append(heads, v)
					if s.generated > 0 {
						limit := min(15, batch/active-1, s.maxNew-s.generated-1)
						for k, id := range propose(s.ids, limit) {
							heads = append(heads, token{uint32(id), uint32(end + k), uint32(i)})
						}
					}
				} else {
					rows = append(rows, v)
				}
			}
			s.cached = s.ids[:end]
			s.floor = max(s.floor, end-rewind)
		}
		if active == 0 {
			continue
		}
		predictions, err := step(append(rows, heads...), len(heads))
		if err != nil {
			for i, s := range slots {
				if s.request != nil {
					select {
					case s.out <- result{err: err}:
					case <-s.ctx.Done():
					default:
						close(s.out)
					}
				}
				slots[i] = slot{}
			}
			active = 0
			continue
		}
		for j, t := range heads {
			s := &slots[t.slot]
			// The first mismatched proposal invalidates the rest of that
			// slot's rows. Its KV suffix will be overwritten on the next step.
			if s.request == nil || int(t.pos) != len(s.ids)-1 || int32(t.id) != s.ids[t.pos] {
				continue
			}
			s.cached = s.ids
			s.floor = max(s.floor, len(s.ids)-rewind)
			if s.generated == 0 {
				s.first = time.Now()
			}
			s.generated++
			next := result{id: predictions[j]}
			if eos(next.id) {
				next.reason = "stop"
			} else if s.generated == s.maxNew {
				next.reason = "length"
			} else {
				s.ids = append(s.ids, next.id)
			}
			select {
			case s.out <- next:
			case <-s.ctx.Done():
				next.reason = "cancelled"
			default:
				// A stalled stream must not stall other slots.
				close(s.out)
				next.reason = "cancelled"
			}
			if next.reason != "" {
				s.request = nil
				active--
			}
		}
	}
}
