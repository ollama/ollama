package main

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

func TestRunChatRequestsInvalidParameters(t *testing.T) {
	for _, tt := range []struct {
		name        string
		total       int
		concurrency int
		retries     int
		timeout     time.Duration
		pause       time.Duration
	}{
		{name: "negative total", total: -1, concurrency: 1, timeout: time.Second},
		{name: "zero concurrency", total: 1, timeout: time.Second},
		{name: "negative concurrency", total: 1, concurrency: -1, timeout: time.Second},
		{name: "negative retries", total: 1, concurrency: 1, retries: -1, timeout: time.Second},
		{name: "zero timeout", total: 1, concurrency: 1},
		{name: "negative timeout", total: 1, concurrency: 1, timeout: -time.Second},
		{name: "negative pause", total: 1, concurrency: 1, timeout: time.Second, pause: -time.Second},
		{name: "concurrent pause", total: 1, concurrency: 2, timeout: time.Second, pause: time.Second},
		{name: "empty invalid concurrency", total: 0, timeout: time.Second},
	} {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if p := recover(); p != nil {
					t.Errorf("invalid parameters panicked instead of returning an error: %v", p)
				}
			}()
			var calls atomic.Int64
			run := runChatRequests(t.Context(), tt.total, tt.concurrency, tt.retries, 0, tt.timeout, tt.pause, func(context.Context, int, int) chatSample {
				calls.Add(1)
				return chatSample{}
			})
			if run.Err == nil || len(run.Samples) != 0 || calls.Load() != 0 || run.PeakInFlight != 0 || run.Elapsed != 0 {
				t.Errorf("invalid parameters did not fail closed: run=%+v calls=%d", run, calls.Load())
			}
		})
	}
}

func TestRunChatRequestsEmpty(t *testing.T) {
	run := runChatRequests(t.Context(), 0, 4, 0, 0, time.Second, 0, nil)
	if run.Err != nil || len(run.Samples) != 0 || run.PeakInFlight != 0 || run.Elapsed != 0 {
		t.Errorf("disabled warmup must be empty success: %+v", run)
	}
}

func TestRunChatRequestsRetries(t *testing.T) {
	counts := [][]int{{1, 2, 5}, {7}, {0, 0, 0}}
	run := runChatRequests(t.Context(), len(counts), 2, 2, 5, time.Second, 0, func(ctx context.Context, request, attempt int) chatSample {
		if attempt >= len(counts[request]) {
			t.Errorf("unexpected retry: request=%d attempt=%d", request, attempt)
			return chatSample{OutputTokens: 5}
		}
		cached := request
		return chatSample{
			Request: -1, Attempt: -1,
			TTFT: time.Duration(attempt + 1), PromptTokens: request + 10,
			OutputTokens: counts[request][attempt], CachedPromptTokens: &cached,
			FinishReason: "stop", Text: fmt.Sprintf("%d/%d", request, attempt),
			Metrics: []Metrics{{Model: fmt.Sprint(request), Step: "generate", Count: counts[request][attempt]}},
		}
	})
	if run.Err != nil {
		t.Fatal(run.Err)
	}
	wantAttempts := 0
	for _, attempts := range counts {
		wantAttempts += len(attempts)
	}
	if len(run.Samples) != wantAttempts {
		t.Fatalf("recorded attempts = %d, want %d (all short and successful attempts)", len(run.Samples), wantAttempts)
	}
	i := 0
	for request, attempts := range counts {
		for attempt, count := range attempts {
			s := run.Samples[i]
			i++
			if s.Request != request || s.Attempt != attempt || s.OutputTokens != count || s.PromptTokens != request+10 || s.TTFT != time.Duration(attempt+1) || s.FinishReason != "stop" || s.Text != fmt.Sprintf("%d/%d", request, attempt) {
				t.Errorf("attempt identity/payload mismatch: %+v", s)
			}
			if s.CachedPromptTokens == nil || *s.CachedPromptTokens != request || len(s.Metrics) != 1 || s.Metrics[0].Model != fmt.Sprint(request) || s.Metrics[0].Count != count {
				t.Errorf("attempt cache/server metrics mismatch: %+v", s)
			}
		}
	}
}

func TestRunChatRequestsErrorAfterShortAttempt(t *testing.T) {
	failure := errors.New("retry transport failure")
	run := runChatRequests(t.Context(), 3, 1, 3, 5, time.Second, 0, func(ctx context.Context, request, attempt int) chatSample {
		if request != 0 || attempt > 1 {
			t.Errorf("work continued after retry error: %d/%d", request, attempt)
		}
		if attempt == 0 {
			return chatSample{OutputTokens: 2, FinishReason: "stop"}
		}
		return chatSample{OutputTokens: 1, Err: failure}
	})
	if !errors.Is(run.Err, failure) || len(run.Samples) != 2 {
		t.Fatalf("retry failure lost attempts or continued dispatch: %+v", run)
	}
	for attempt, sample := range run.Samples {
		if sample.Request != 0 || sample.Attempt != attempt || sample.OutputTokens != 2-attempt {
			t.Errorf("retry sample mismatch: %+v", sample)
		}
	}
	if run.Samples[0].Err != nil || run.Samples[0].FinishReason != "stop" || !errors.Is(run.Samples[1].Err, failure) {
		t.Errorf("short success and retry error must both be retained: %+v", run.Samples)
	}
}

func TestRunChatRequestsNoRetry(t *testing.T) {
	for _, tt := range []struct {
		name      string
		retries   int
		maxTokens int
	}{
		{name: "retries disabled", retries: 0, maxTokens: 5},
		{name: "zero output budget", retries: 3, maxTokens: 0},
		{name: "unlimited output budget", retries: 3, maxTokens: -1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var calls atomic.Int64
			run := runChatRequests(t.Context(), 3, 2, tt.retries, tt.maxTokens, time.Second, 0, func(context.Context, int, int) chatSample {
				calls.Add(1)
				return chatSample{OutputTokens: 1}
			})
			if run.Err != nil || calls.Load() != 3 || len(run.Samples) != 3 {
				t.Errorf("unexpected retry: calls=%d run=%+v", calls.Load(), run)
			}
			for _, sample := range run.Samples {
				if sample.Attempt != 0 {
					t.Errorf("unexpected attempt: %+v", sample)
				}
			}
		})
	}
}

func TestRunChatRequestsFailureCancelsAndDrains(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const total, concurrency = 9, 3
		failure := errors.New("original transport failure")
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		entered := make(chan int, total)
		fail := make(chan struct{})
		peersMayReturn := make(chan struct{})
		peerCauses := make(chan error, concurrency-1)
		done := make(chan chatRun, 1)
		go func() {
			done <- runChatRequests(ctx, total, concurrency, 3, 5, time.Hour, 0, func(ctx context.Context, request, attempt int) chatSample {
				entered <- request
				if request >= concurrency || attempt != 0 {
					t.Errorf("work admitted after failure: request=%d attempt=%d", request, attempt)
					return chatSample{Err: errors.New("unexpected work")}
				}
				if request == 0 {
					<-fail
					return chatSample{Err: failure, Text: "partial output", OutputTokens: 2}
				}
				<-ctx.Done()
				peerCauses <- context.Cause(ctx)
				<-peersMayReturn
				return chatSample{Err: ctx.Err()}
			})
		}()
		for range concurrency {
			<-entered
		}
		close(fail)
		synctest.Wait()
		if len(peerCauses) != concurrency-1 {
			t.Errorf("failure did not cancel peers before result collection: canceled=%d", len(peerCauses))
			cancel()
			synctest.Wait()
		}
		for range concurrency - 1 {
			if cause := <-peerCauses; !errors.Is(cause, failure) {
				t.Errorf("peer cancellation cause = %v, want %v", cause, failure)
			}
		}
		select {
		case <-done:
			t.Fatal("scheduler returned before canceled callbacks drained")
		default:
		}
		close(peersMayReturn)
		run := <-done
		if !errors.Is(run.Err, failure) {
			t.Errorf("run error = %v, want original failure", run.Err)
		}
		if len(run.Samples) != concurrency || len(entered) != 0 || run.PeakInFlight != concurrency {
			t.Fatalf("failure did not stop queue/drain initial work: samples=%d queued callbacks=%d peak=%d", len(run.Samples), len(entered), run.PeakInFlight)
		}
		for request, sample := range run.Samples {
			if sample.Request != request || sample.Attempt != 0 || sample.Err == nil {
				t.Errorf("failed attempt missing identity/error: %+v", sample)
			}
		}
		if run.Samples[0].Text != "partial output" || run.Samples[0].OutputTokens != 2 || !errors.Is(run.Samples[0].Err, failure) {
			t.Errorf("failure sample lost partial output/cause: %+v", run.Samples[0])
		}
	})
}

func TestRunChatRequestsCanceledParent(t *testing.T) {
	failure := errors.New("parent stopped benchmark")
	ctx, cancel := context.WithCancelCause(t.Context())
	cancel(failure)
	var calls atomic.Int64
	run := runChatRequests(ctx, 9, 3, 0, 0, time.Second, 0, func(context.Context, int, int) chatSample {
		calls.Add(1)
		return chatSample{}
	})
	if !errors.Is(run.Err, failure) || len(run.Samples) != 0 || calls.Load() != 0 || run.Elapsed != 0 || run.PeakInFlight != 0 {
		t.Errorf("pre-canceled parent did not fail closed: calls=%d run=%+v", calls.Load(), run)
	}
}

func TestRunChatRequestsAttemptContexts(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const timeout = 3 * time.Second
		var previous context.Context
		run := runChatRequests(t.Context(), 2, 1, 1, 2, timeout, 0, func(ctx context.Context, request, attempt int) chatSample {
			if deadline, ok := ctx.Deadline(); !ok || deadline != time.Now().Add(timeout) {
				t.Errorf("attempt %d/%d deadline = %v (set %t), want now + %v", request, attempt, deadline, ok, timeout)
			}
			if previous != nil && (previous == ctx || previous.Err() == nil) {
				t.Errorf("attempt %d/%d reused an uncanceled context", request, attempt)
			}
			previous = ctx
			<-time.After(time.Second)
			return chatSample{OutputTokens: 1}
		})
		if run.Err != nil || len(run.Samples) != 4 {
			t.Fatalf("each physical attempt needs its own timeout: %+v", run)
		}
		if previous.Err() == nil || t.Context().Err() != nil {
			t.Error("attempt cleanup must cancel the final attempt, not the caller context")
		}
	})
}

func TestRunChatRequestsAttemptTimeout(t *testing.T) {
	for _, omitError := range []bool{false, true} {
		t.Run(fmt.Sprintf("callback omits error=%t", omitError), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const timeout = 3 * time.Second
				run := runChatRequests(t.Context(), 4, 1, 2, 5, timeout, 0, func(ctx context.Context, request, attempt int) chatSample {
					select {
					case <-ctx.Done():
						if omitError {
							return chatSample{OutputTokens: 2}
						}
						return chatSample{Err: ctx.Err(), OutputTokens: 2}
					case <-time.After(2 * timeout):
						return chatSample{Err: errors.New("request timeout not propagated")}
					}
				})
				if !errors.Is(run.Err, context.DeadlineExceeded) || len(run.Samples) != 1 {
					t.Fatalf("timeout must fail run without retrying or continuing queue: %+v", run)
				}
				if !errors.Is(run.Samples[0].Err, context.DeadlineExceeded) || run.Samples[0].OutputTokens != 2 || run.Elapsed != timeout {
					t.Errorf("timeout attempt lost error, partial output, or timing: %+v", run)
				}
			})
		})
	}
}

func TestRunChatRequestsParentCancellationDuringRun(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		failure := errors.New("caller stopped benchmark")
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(nil)
		entered := make(chan struct{}, 2)
		done := make(chan chatRun, 1)
		go func() {
			done <- runChatRequests(ctx, 9, 2, 3, 5, time.Hour, 0, func(ctx context.Context, request, attempt int) chatSample {
				entered <- struct{}{}
				<-ctx.Done()
				// Even callbacks that swallow cancellation cannot turn an
				// incomplete parent-canceled run into success.
				return chatSample{}
			})
		}()
		<-entered
		<-entered
		cancel(failure)
		run := <-done
		if !errors.Is(run.Err, failure) || len(run.Samples) != 2 || len(entered) != 0 {
			t.Errorf("parent cancellation did not stop work and preserve cause: %+v", run)
		}
	})
}

func TestRunChatRequestsParentDeadline(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 7*time.Second)
		defer cancel()
		run := runChatRequests(ctx, 9, 2, 0, 0, time.Hour, 0, func(ctx context.Context, request, attempt int) chatSample {
			<-ctx.Done()
			return chatSample{Err: ctx.Err()}
		})
		if !errors.Is(run.Err, context.DeadlineExceeded) || len(run.Samples) != 2 || run.Elapsed != 7*time.Second {
			t.Errorf("parent deadline did not stop work: %+v", run)
		}
	})
}

func TestRunChatRequestsPauseBetweenLogicalRequests(t *testing.T) {
	for _, total := range []int{1, 3} {
		t.Run(fmt.Sprintf("total=%d", total), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const pause, attemptDuration = 5 * time.Second, time.Second
				start := time.Now()
				run := runChatRequests(t.Context(), total, 1, 1, 2, time.Hour, pause, func(ctx context.Context, request, attempt int) chatSample {
					wantStart := start.Add(time.Duration(request)*(2*attemptDuration+pause) + time.Duration(attempt)*attemptDuration)
					if now := time.Now(); now != wantStart {
						t.Errorf("attempt %d/%d started at %v, want %v (pause only between requests)", request, attempt, now, wantStart)
					}
					<-time.After(attemptDuration)
					return chatSample{OutputTokens: 1}
				})
				wantElapsed := time.Duration(2*total)*attemptDuration + time.Duration(total-1)*pause
				if run.Err != nil || len(run.Samples) != 2*total || run.Elapsed != wantElapsed {
					t.Errorf("cold-load run = %+v, want elapsed=%v", run, wantElapsed)
				}
				if time.Since(start) != wantElapsed {
					t.Errorf("scheduler waited beyond final attempt: wall=%v want=%v", time.Since(start), wantElapsed)
				}
			})
		})
	}
}

func TestRunChatRequestsPauseCancellation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		var calls atomic.Int64
		done := make(chan chatRun, 1)
		go func() {
			done <- runChatRequests(ctx, 3, 1, 0, 0, time.Hour, time.Hour, func(context.Context, int, int) chatSample {
				calls.Add(1)
				return chatSample{}
			})
		}()
		synctest.Wait()
		if calls.Load() != 1 {
			t.Errorf("pause did not hold the next logical request: calls=%d", calls.Load())
		}
		<-time.After(time.Second)
		cancel()
		run := <-done
		if !errors.Is(run.Err, context.Canceled) || len(run.Samples) != 1 || run.Elapsed != 0 {
			t.Errorf("pause cancellation must return partial run, ending at last attempt (not cancellation): %+v", run)
		}
		if time.Since(run.Samples[0].Finished) != time.Second {
			t.Error("pause was not interrupted by cancellation")
		}
	})
}

// These clock and warmup cases characterize behavior established by the
// bounded-pool slice, independently of transport/reporting integration.
func TestRunChatRequestsElapsedUsesLatestMeasuredFinish(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := time.Now()
		finishes := []time.Duration{3 * time.Second, 2 * time.Second}
		returns := []time.Duration{8 * time.Second, 10 * time.Second}
		run := runChatRequests(t.Context(), 2, 2, 0, 0, time.Hour, 0, func(ctx context.Context, request, attempt int) chatSample {
			<-time.After(returns[request])
			return chatSample{
				Started: start.Add(time.Second), Finished: start.Add(finishes[request]),
				TTFT: time.Millisecond,
			}
		})
		if run.Err != nil || len(run.Samples) != 2 || run.PeakInFlight != 2 || run.Elapsed != finishes[0] {
			t.Fatalf("elapsed must end at latest measured finish, not latest result arrival: %+v", run)
		}
		if time.Since(start) != returns[1] {
			t.Fatalf("fixture did not delay result delivery: wall=%v", time.Since(start))
		}
		for request, sample := range run.Samples {
			if sample.Started != start.Add(time.Second) || sample.Finished != start.Add(finishes[request]) || sample.TTFT != time.Millisecond {
				t.Errorf("scheduler replaced request-local clocks: %+v", sample)
			}
		}
	})
}

func TestRunChatRequestsClockFallbacks(t *testing.T) {
	for _, tt := range []struct {
		name           string
		supplyStarted  bool
		supplyFinished bool
	}{
		{name: "both missing"},
		{name: "start missing", supplyFinished: true},
		{name: "finish missing", supplyStarted: true},
		{name: "neither missing", supplyStarted: true, supplyFinished: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				start := time.Now()
				wantStart, wantFinish := start, start.Add(2*time.Second)
				run := runChatRequests(t.Context(), 1, 1, 0, 0, time.Hour, 0, func(context.Context, int, int) chatSample {
					sample := chatSample{TTFT: time.Millisecond}
					if tt.supplyStarted {
						wantStart = start.Add(time.Second)
						sample.Started = wantStart
					}
					if tt.supplyFinished {
						wantFinish = start.Add(1500 * time.Millisecond)
						sample.Finished = wantFinish
					}
					<-time.After(2 * time.Second)
					return sample
				})
				if run.Err != nil || len(run.Samples) != 1 {
					t.Fatalf("run = %+v", run)
				}
				sample := run.Samples[0]
				if sample.Started != wantStart || sample.Finished != wantFinish || sample.TTFT != time.Millisecond || run.Elapsed != wantFinish.Sub(start) {
					t.Errorf("clock fallback changed supplied clocks or used wrong boundary: %+v", run)
				}
			})
		})
	}
}

func TestRunChatRequestsElapsedNonnegative(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := time.Now()
		run := runChatRequests(t.Context(), 1, 1, 0, 0, time.Second, 0, func(context.Context, int, int) chatSample {
			return chatSample{Started: start.Add(-2 * time.Second), Finished: start.Add(-time.Second)}
		})
		if run.Err != nil || len(run.Samples) != 1 || run.Elapsed != 0 {
			t.Errorf("elapsed must not become negative for old measured clocks: %+v", run)
		}
	})
}

func TestRunChatRequestsWarmupBelowConcurrency(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const total = 2
		entered := make(chan struct{}, total)
		release := make(chan struct{})
		done := make(chan chatRun, 1)
		go func() {
			done <- runChatRequests(t.Context(), total, 4, 0, 0, time.Hour, 0, func(ctx context.Context, request, attempt int) chatSample {
				entered <- struct{}{}
				<-release
				return chatSample{}
			})
		}()
		for range total {
			<-entered
		}
		synctest.Wait()
		close(release)
		run := <-done
		if run.Err != nil || len(run.Samples) != total || run.PeakInFlight != total || len(entered) != 0 {
			t.Errorf("warmup must cap workers to request count: %+v", run)
		}
		for request, sample := range run.Samples {
			if sample.Request != request || sample.Attempt != 0 {
				t.Errorf("warmup identity = %+v", sample)
			}
		}
	})
}

func TestRunChatRequestsBoundedClosedLoop(t *testing.T) {
	for _, concurrency := range []int{1, 2, 3, 4} {
		t.Run(fmt.Sprintf("C%d", concurrency), func(t *testing.T) {
			const total = 9
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			entered := make(chan int, total)
			release := make([]chan struct{}, total)
			for i := range release {
				release[i] = make(chan struct{})
			}
			var active, peak atomic.Int64
			done := make(chan chatRun, 1)
			go func() {
				done <- runChatRequests(ctx, total, concurrency, 0, 0, time.Second, 0, func(ctx context.Context, request, attempt int) chatSample {
					n := active.Add(1)
					defer active.Add(-1)
					for p := peak.Load(); n > p; p = peak.Load() {
						if peak.CompareAndSwap(p, n) {
							break
						}
					}
					if n > int64(concurrency) {
						t.Errorf("active callbacks = %d, limit %d", n, concurrency)
					}
					entered <- request
					select {
					case <-release[request]:
					case <-ctx.Done():
						return chatSample{Err: ctx.Err()}
					}
					return chatSample{Request: -1, Attempt: -1, Text: fmt.Sprintf("request %d attempt %d", request, attempt), OutputTokens: request + 1}
				})
			}()
			awaitEntry := func() int {
				t.Helper()
				select {
				case request := <-entered:
					return request
				case run := <-done:
					t.Fatalf("scheduler finished before admitting the required work: %+v", run)
				case <-ctx.Done():
					t.Fatalf("callbacks did not overlap/replenish: %v", ctx.Err())
				}
				return -1
			}
			seen := make(map[int]bool)
			pending := make([]int, 0, concurrency)
			for range concurrency {
				request := awaitEntry()
				seen[request] = true
				pending = append(pending, request)
			}
			// Hold all but one initial callback while that slot processes the
			// rest of the queue: fixed waves cannot satisfy this handshake.
			for range total - concurrency {
				close(release[pending[len(pending)-1]])
				request := awaitEntry()
				if seen[request] {
					t.Fatalf("duplicate request %d", request)
				}
				seen[request] = true
				pending[len(pending)-1] = request
			}
			for _, request := range pending {
				close(release[request])
			}
			var run chatRun
			select {
			case run = <-done:
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			if run.Err != nil {
				t.Fatal(run.Err)
			}
			if len(run.Samples) != total || len(seen) != total {
				t.Fatalf("samples = %d, distinct callbacks = %d, want %d", len(run.Samples), len(seen), total)
			}
			if run.PeakInFlight != concurrency || peak.Load() != int64(concurrency) || active.Load() != 0 {
				t.Errorf("peak = %d, observed peak = %d, active after return = %d", run.PeakInFlight, peak.Load(), active.Load())
			}
			for request, sample := range run.Samples {
				if sample.Request != request || sample.Attempt != 0 || sample.Text != fmt.Sprintf("request %d attempt 0", request) || sample.OutputTokens != request+1 {
					t.Errorf("sample %d mixed identity/payload: %+v", request, sample)
				}
				if sample.Started.IsZero() || sample.Finished.Before(sample.Started) {
					t.Errorf("sample %d has invalid fallback clocks: %+v", request, sample)
				}
			}
			if run.Elapsed <= 0 {
				t.Errorf("elapsed = %v, want positive", run.Elapsed)
			}
		})
	}
}
