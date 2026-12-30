//go:build cgo && (darwin || (linux && cuda))

package main

// #include "runner.h"
import "C"

import (
	"context"
	"time"
)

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

func (q *request) send(v result) bool {
	select {
	case q.out <- v:
		return true
	case <-q.ctx.Done():
	default:
		close(q.out) // A stalled stream must not stall other slots.
	}
	return false
}

// One goroutine owns the device. C++ copies the prompt on submit and
// returns all verified tokens for all streams in a single call per step.
func (r *runner) run(parallel int) {
	clients := make([]*request, parallel)
	var out [C.InkBatch]C.Completion
	active := 0
	var cancel C.uint64_t
	for {
		for cancel == 0 && active < parallel && (active == 0 || len(r.queue) > 0) {
			q, ok := <-r.queue
			if !ok {
				return
			}
			if q.ctx.Err() != nil {
				continue
			}
			var slot, reused C.int
			if err := check(C.submit(r.ptr, (*C.int32_t)(&q.ids[0]), C.int(len(q.ids)), C.int(q.maxNew), &slot, &reused)); err != nil {
				q.send(result{err: err})
				continue
			}
			q.reused = int(reused)
			clients[slot] = q
			active++
		}
		for i, q := range clients {
			if q != nil && q.ctx.Err() != nil {
				cancel |= 1 << i
			}
		}
		var count C.int
		err := check(C.advance(r.ptr, cancel, &out[0], &count))
		for i, q := range clients {
			if q != nil && (err != nil || cancel&(1<<i) != 0) {
				if err != nil && cancel&(1<<i) == 0 {
					q.send(result{err: err})
				}
				clients[i] = nil
				active--
			}
		}
		cancel = 0
		for _, v := range out[:count] {
			q := clients[v.slot]
			if cancel&(1<<v.slot) != 0 {
				continue
			}
			if q.generated == 0 {
				q.first = time.Now()
			}
			q.generated++
			reason := [...]string{"", "stop", "length"}[v.reason]
			if !q.send(result{id: int32(v.id), reason: reason}) {
				cancel |= 1 << v.slot
			} else if reason != "" {
				clients[v.slot] = nil
				active--
			}
		}
	}
}
