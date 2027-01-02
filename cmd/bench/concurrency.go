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

// Reasoning-token count provenance for chatSample.ReasoningSource: reported by
// usage, or derived from streamed reasoning chunks (approximate: a speculative
// engine emits several tokens per chunk).
const (
	reasoningSourceUsage  = "usage"
	reasoningSourceChunks = "chunks"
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
	ReasoningTokens    int
	ReasoningSource    string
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

// chatAttemptSettled reports whether s ends its request: a failure, which
// cancels the run, or a success that runChatRequests would not retry.
func chatAttemptSettled(retries, maxTokens int, s chatSample) bool {
	return s.Err != nil || maxTokens <= 0 || s.OutputTokens >= maxTokens || s.Attempt >= retries
}

// runChatRequests runs a bounded, closed-loop workload. The caller prepares
// transport state; one must honor its context so cancellation can drain workers.
// Workers append completed attempts in arrival order. The collector reports
// them in that order without holding up the next request on a slow writer.
func runChatRequests(ctx context.Context, total, concurrency, retries, maxTokens int, timeout, pause time.Duration, report func(chatSample), one func(context.Context, int, int) chatSample) chatRun {
	if total < 0 || concurrency < 1 || retries < 0 || timeout <= 0 || pause < 0 {
		return chatRun{Err: errors.New("invalid chat scheduler parameters")}
	}
	if total == 0 {
		return chatRun{}
	}
	runCtx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	concurrency = min(concurrency, total)
	var run chatRun
	var samplesMu sync.Mutex
	samplesReady := make(chan struct{}, 1)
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
					samplesMu.Lock()
					run.Samples = append(run.Samples, sample)
					samplesMu.Unlock()
					// One notification covers all samples the collector has yet to read.
					select {
					case samplesReady <- struct{}{}:
					default:
					}
					if chatAttemptSettled(retries, maxTokens, sample) {
						break
					}
				}
				// A cold-load pause separates logical requests, never retries;
				// validateChatOptions allows it only for serial runs.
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
		close(samplesReady)
	}()
	collected := 0
	for range samplesReady {
		// Workers only append, so this batch stays valid after we release the lock.
		samplesMu.Lock()
		batch := run.Samples[collected:]
		samplesMu.Unlock()
		for _, sample := range batch {
			run.Elapsed = max(run.Elapsed, sample.Finished.Sub(started))
			if report != nil {
				report(sample)
			}
		}
		collected += len(batch)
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
