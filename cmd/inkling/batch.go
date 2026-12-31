//go:build cgo && (darwin || ((linux || windows) && cuda))

package main

// #include "runner.h"
import "C"

import (
	"context"
	"time"
)

type request struct {
	ctx    context.Context
	ids    []int32
	maxNew int
	stop   int32
	out    chan result
}

type result struct {
	id                int32
	reused, generated int
	prompt, decode    time.Duration
	reason            string
	err               error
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
	clients := make(map[C.uint64_t]*request)
	var out [C.InkBatch]C.Completion
	var seq C.uint64_t
	cancel := func(id C.uint64_t) {
		C.cancel_request(r.ptr, id)
		delete(clients, id)
	}
	for {
		var deadline <-chan time.Time
	admit:
		for len(clients) < parallel && (len(clients) == 0 || len(r.queue) > 0 || deadline != nil) {
			var q *request
			var ok bool
			select {
			case q, ok = <-r.queue:
			case <-deadline:
				break admit
			}
			if !ok {
				return
			}
			if q.ctx.Err() != nil {
				continue
			}
			var wait C.int
			seq++
			if err := check(C.submit(r.ptr, seq, (*C.int32_t)(&q.ids[0]), C.int(len(q.ids)), C.int(q.maxNew), C.int(q.stop), &wait)); err != nil {
				q.send(result{err: err})
				continue
			}
			clients[seq] = q
			if wait > 0 {
				deadline = time.After(time.Duration(wait) * time.Microsecond)
			}
		}
		for id, q := range clients {
			if q.ctx.Err() != nil {
				cancel(id)
			}
		}
		var count C.int
		if err := check(C.advance(r.ptr, &out[0], &count)); err != nil {
			for _, q := range clients {
				q.send(result{err: err})
			}
			clear(clients)
			continue
		}
		for _, v := range out[:count] {
			q := clients[v.request]
			if q == nil {
				continue
			}
			next := result{
				id: int32(v.id), reason: [...]string{"", "stop", "length"}[v.reason],
				generated: int(v.generated), reused: int(v.reused),
				prompt: time.Duration(v.prompt_ns), decode: time.Duration(v.decode_ns),
			}
			if !q.send(next) {
				cancel(v.request)
			} else if next.reason != "" {
				delete(clients, v.request)
			}
		}
	}
}
