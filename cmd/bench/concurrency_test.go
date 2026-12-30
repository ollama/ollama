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

func TestRunChatRequestsRetries(t *testing.T) {
	counts := [][]int{{1, 2, 5}, {7}, {0, 0, 0}}
	run := runChatRequests(t.Context(), len(counts), 2, 2, 5, time.Second, 0, nil, func(ctx context.Context, request, attempt int) chatSample {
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
			done <- runChatRequests(ctx, total, concurrency, 3, 5, time.Hour, 0, nil, func(ctx context.Context, request, attempt int) chatSample {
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

func TestRunChatRequestsAttemptTimeout(t *testing.T) {
	for _, omitError := range []bool{false, true} {
		t.Run(fmt.Sprintf("callback omits error=%t", omitError), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const timeout = 3 * time.Second
				run := runChatRequests(t.Context(), 4, 1, 2, 5, timeout, 0, nil, func(ctx context.Context, request, attempt int) chatSample {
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

func TestRunChatRequestsPauseBetweenLogicalRequests(t *testing.T) {
	for _, total := range []int{1, 3} {
		t.Run(fmt.Sprintf("total=%d", total), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const pause, attemptDuration = 5 * time.Second, time.Second
				start := time.Now()
				run := runChatRequests(t.Context(), total, 1, 1, 2, time.Hour, pause, nil, func(ctx context.Context, request, attempt int) chatSample {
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

// These clock and warmup cases characterize behavior established by the
// bounded-pool slice, independently of transport/reporting integration.
func TestRunChatRequestsElapsedUsesLatestMeasuredFinish(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		start := time.Now()
		finishes := []time.Duration{3 * time.Second, 2 * time.Second}
		returns := []time.Duration{8 * time.Second, 10 * time.Second}
		run := runChatRequests(t.Context(), 2, 2, 0, 0, time.Hour, 0, nil, func(ctx context.Context, request, attempt int) chatSample {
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

func TestRunChatRequestsSlowReport(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const total = 8
		start := time.Now()
		var reported int
		report := func(s chatSample) {
			if s.Request != reported {
				t.Errorf("reported request %d, want %d", s.Request, reported)
			}
			reported++
			time.Sleep(10 * time.Second)
		}
		run := runChatRequests(t.Context(), total, 1, 0, 0, time.Hour, 0, report, func(context.Context, int, int) chatSample {
			time.Sleep(time.Second)
			return chatSample{}
		})
		if run.Err != nil || reported != total || len(run.Samples) != total {
			t.Fatalf("reported %d of %d samples, err = %v", reported, len(run.Samples), run.Err)
		}
		if run.Elapsed != total*time.Second {
			t.Errorf("measured %v, want %v excluding reporting (wall %v)", run.Elapsed, total*time.Second, time.Since(start))
		}
	})
}

func TestRunChatRequestsBoundedClosedLoop(t *testing.T) {
	for _, concurrency := range []int{1, 2, 3, 4} {
		runClosedLoop := func(t *testing.T) {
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
				done <- runChatRequests(ctx, total, concurrency, 0, 0, time.Second, 0, nil, func(ctx context.Context, request, attempt int) chatSample {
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
			time.Sleep(time.Millisecond)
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
			if run.Elapsed != time.Millisecond {
				t.Errorf("elapsed = %v, want 1ms", run.Elapsed)
			}
		}
		t.Run(fmt.Sprintf("C%d", concurrency), func(t *testing.T) {
			synctest.Test(t, runClosedLoop)
		})
	}
}
