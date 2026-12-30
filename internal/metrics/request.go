package metrics

import (
	"context"
	"sync"
	"sync/atomic"
	"time"
)

type contextKey struct{}

// Request records one inference request. A nil Request records nothing.
type Request struct {
	m     *Metrics
	ctx   context.Context //nolint:containedctx
	start time.Time

	mu             sync.Mutex
	gauge          *atomic.Int64
	waits, working int
	status         int
	hasFirstToken  bool
	done           bool
	discarded      bool
	finished       bool

	// The server can still fail to parse the final chunk after Done.
	promptTokens, cachedTokens, completionTokens uint64
}

// Start returns a context that carries a new Request to the runner.
func (m *Metrics) Start(ctx context.Context) (context.Context, *Request) {
	r := &Request{m: m, ctx: ctx, start: time.Now()}
	return context.WithValue(ctx, contextKey{}, r), r
}

func FromContext(ctx context.Context) *Request {
	r, _ := ctx.Value(contextKey{}).(*Request)
	return r
}

// Wait counts the request as waiting until the returned function is called.
func (r *Request) Wait() func() {
	if r == nil {
		return func() {}
	}
	r.update(func() { r.waits++; r.done = false })
	return func() { r.update(func() { r.waits-- }) }
}

// Work counts the request as running until the returned function is called,
// even if other parts of it are waiting.
func (r *Request) Work() func() {
	if r == nil {
		return func() {}
	}
	r.update(func() { r.working++ })
	return func() { r.update(func() { r.working-- }) }
}

func (r *Request) update(change func()) {
	r.mu.Lock()
	defer r.mu.Unlock()
	change()
	var gauge *atomic.Int64
	switch {
	case r.finished:
	case r.waits > 0 && r.working == 0:
		gauge = &r.m.waiting
	default:
		gauge = &r.m.running
	}
	if gauge == r.gauge {
		return
	}
	if r.gauge != nil {
		r.gauge.Add(-1)
	}
	if gauge != nil {
		gauge.Add(1)
	}
	r.gauge = gauge
}

func (r *Request) FirstToken() {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.hasFirstToken {
		r.hasFirstToken = true
		r.m.firstToken.observe(firstTokenBuckets, time.Since(r.start))
	}
}

// Done records the tokens of a complete response.
func (r *Request) Done(prompt, cached, completion int, generation time.Duration) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.done, r.status = true, 0
	r.promptTokens += uint64(max(prompt, 0))
	r.cachedTokens += uint64(max(cached, 0))
	r.completionTokens += uint64(max(completion, 0))
	r.mu.Unlock()

	if completion > 1 {
		r.m.perToken.observe(perTokenBuckets, generation/time.Duration(completion))
	}
}

// Fail sets the status of a request that may have already sent a 200.
func (r *Request) Fail(status int) {
	if r == nil || r.ctx.Err() != nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.status = status
}

// Discard leaves the request out, for those that another server handles.
func (r *Request) Discard() {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.discarded = true
}

// ModelLoaded records a load and counts the memory of the model until the
// returned function is called. Each scrape calls size, so it must not block.
func (r *Request) ModelLoaded(size func() (total, vram uint64)) func() {
	if r == nil {
		return func() {}
	}
	m := r.m
	id := m.loaded.Add(1)
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.models == nil {
		m.models = make(map[uint64]func() (uint64, uint64))
	}
	m.models[id] = size
	return func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		delete(m.models, id)
	}
}

func (r *Request) ModelLoadFailed() {
	if r != nil {
		r.m.loadFailed.Add(1)
	}
}

// Finish records how the request ended, given the status sent to the client.
func (r *Request) Finish(status int) {
	var ran, discarded bool
	r.update(func() {
		ran, discarded = r.gauge != nil, r.discarded
		r.finished = true
		switch {
		case r.status != 0:
			status = r.status
		case !r.done && r.ctx.Err() != nil:
			status = 499
		}
		if !discarded && status < 400 {
			r.m.promptTokens.Add(r.promptTokens)
			r.m.cachedTokens.Add(r.cachedTokens)
			r.m.completionTokens.Add(r.completionTokens)
		}
	})
	if discarded {
		return
	}
	r.m.countStatus(status)
	if ran && status == 200 {
		r.m.duration.observe(durationBuckets, time.Since(r.start))
	}
}
