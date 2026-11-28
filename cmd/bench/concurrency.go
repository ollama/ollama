package main

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

// chatSample retains one physical attempt, including short responses and errors.
type chatSample struct {
	Request            int
	Attempt            int
	Started            time.Time
	Finished           time.Time
	TTFT               time.Duration
	PromptTokens       int
	OutputTokens       int
	CachedPromptTokens *int
	FinishReason       string
	Metrics            []Metrics
	Text               string
	Err                error
}

type chatRun struct {
	Samples      []chatSample
	Elapsed      time.Duration
	PeakInFlight int
	Err          error
}

// runChatRequests runs a bounded, closed-loop workload. The caller prepares
// transport state; one must honor its context so cancellation can drain workers.
// Only this function's collector owns the returned samples, never the workers.
func runChatRequests(ctx context.Context, total, concurrency, retries, maxTokens int, timeout, pause time.Duration, one func(context.Context, int, int) chatSample) chatRun {
	if total < 0 || concurrency < 1 || retries < 0 || timeout <= 0 || pause < 0 {
		return chatRun{Err: errors.New("invalid chat scheduler parameters")}
	}
	if pause > 0 && concurrency > 1 {
		return chatRun{Err: errors.New("cold-load pause requires serial chat requests")}
	}
	if total == 0 {
		return chatRun{}
	}
	runCtx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	concurrency = min(concurrency, total)
	results := make(chan chatSample, concurrency)
	start := make(chan struct{})
	var ready, workers sync.WaitGroup
	var next, inFlight, peak atomic.Int64
	ready.Add(concurrency)
	for range concurrency {
		workers.Go(func() {
			ready.Done()
			<-start
			for runCtx.Err() == nil {
				request := int(next.Add(1)) - 1
				if request >= total {
					return
				}
				for attempt := 0; ; attempt++ {
					if runCtx.Err() != nil {
						return
					}
					attemptCtx, attemptCancel := context.WithTimeout(runCtx, timeout)
					n := inFlight.Add(1)
					for p := peak.Load(); n > p; p = peak.Load() {
						if peak.CompareAndSwap(p, n) {
							break
						}
					}
					started := time.Now()
					sample := one(attemptCtx, request, attempt)
					finished := time.Now()
					inFlight.Add(-1)
					if sample.Err == nil {
						sample.Err = attemptCtx.Err()
					}
					// Publish failure before handing off a result or admitting
					// another attempt; canceled peers cannot replace its cause.
					if sample.Err != nil {
						cancel(sample.Err)
					}
					attemptCancel()
					sample.Request, sample.Attempt = request, attempt
					if sample.Started.IsZero() {
						sample.Started = started
					}
					if sample.Finished.IsZero() {
						sample.Finished = finished
					}
					results <- sample
					if sample.Err != nil || maxTokens <= 0 || sample.OutputTokens >= maxTokens || attempt == retries {
						break
					}
				}
				// A cold-load pause separates logical requests, never retries,
				// and is forbidden for concurrent runs by validation above.
				if pause > 0 && request+1 < total {
					timer := time.NewTimer(pause)
					select {
					case <-runCtx.Done():
						timer.Stop()
						return
					case <-timer.C:
					}
				}
			}
		})
	}
	ready.Wait()
	// Readiness is outside the interval; all workers share this initial gate.
	started := time.Now()
	close(start)
	go func() {
		workers.Wait()
		close(results)
	}()
	var run chatRun
	for sample := range results {
		run.Samples = append(run.Samples, sample)
		// Result delivery and collection must not extend the measured interval.
		run.Elapsed = max(run.Elapsed, sample.Finished.Sub(started))
	}
	run.PeakInFlight = int(peak.Load())
	run.Err = context.Cause(runCtx)
	slices.SortFunc(run.Samples, func(a, b chatSample) int {
		if order := cmp.Compare(a.Request, b.Request); order != 0 {
			return order
		}
		return cmp.Compare(a.Attempt, b.Attempt)
	})
	return run
}
