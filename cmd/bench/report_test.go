package main

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"io"
	"math"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func reportPtr[T any](v T) *T { return &v }

func reportOptions(concurrency, epochs int) flagOptions {
	return flagOptions{
		concurrency: reportPtr(concurrency), epochs: reportPtr(epochs),
		format: reportPtr("csv"), verbose: reportPtr(false), debug: reportPtr(false),
		maxTokens: reportPtr(0), promptTokens: reportPtr(0), timeout: reportPtr(30),
		openaiURL: reportPtr(""),
	}
}

func reportSample(request, attempt, prompt, output int, start, duration time.Duration) chatSample {
	started := time.Unix(100, 0).Add(start)
	return chatSample{
		Request: request, Attempt: attempt, Started: started, Finished: started.Add(duration),
		PromptTokens: prompt, OutputTokens: output, FinishReason: "stop",
	}
}

func reportSummary(t *testing.T, diagnostics string) map[string]any {
	t.Helper()
	var summaries []map[string]any
	for line := range strings.Lines(diagnostics) {
		var decoded map[string]any
		if json.Unmarshal([]byte(line), &decoded) == nil && decoded["type"] == "chat_summary" {
			summaries = append(summaries, decoded)
		}
	}
	if len(summaries) != 1 {
		t.Fatalf("got %d chat summaries, want one: %s", len(summaries), diagnostics)
	}
	return summaries[0]
}

func assertReportFields(t *testing.T, got, want map[string]any) {
	t.Helper()
	for key, value := range want {
		actual, ok := got[key]
		if !ok || actual != value {
			t.Errorf("summary[%q] = %v (present %t), want %v", key, actual, ok, value)
		}
	}
}

func TestChatReportRetryAccounting(t *testing.T) {
	opts := reportOptions(2, 2)
	opts.maxTokens, opts.promptTokens = reportPtr(50), reportPtr(10)
	opts.openaiURL = reportPtr("http://example.invalid/v1")
	samples := []chatSample{
		reportSample(0, 0, 10, 5, 0, time.Second),
		reportSample(0, 1, 11, 50, time.Second, 2*time.Second),
		reportSample(1, 0, 10, 20, 0, 4*time.Second),
	}
	samples[0].CachedPromptTokens, samples[2].CachedPromptTokens = reportPtr(2), reportPtr(0)
	samples[0].FinishReason, samples[1].FinishReason, samples[2].FinishReason = "stop", "length", ""
	var out, diagnostics bytes.Buffer
	if err := outputChatRun(&out, &diagnostics, "retry", opts, chatRun{Samples: samples, Elapsed: 4 * time.Second, PeakInFlight: 2}); err != nil {
		t.Fatal(err)
	}
	summary := reportSummary(t, diagnostics.String())
	assertReportFields(t, summary, map[string]any{
		"api": "openai", "attempts": float64(3), "successful_attempts": float64(3),
		"completed_requests": float64(2), "complete": true,
		"output_tokens": float64(75), "prompt_tokens": float64(31), "cached_prompt_tokens": float64(2),
		"cache_samples": float64(2), "short_responses": float64(2), "prompt_size_drift": float64(1),
		"output_tokens_per_second": 18.75, "requests_per_second": 0.5,
		"latency_samples": float64(3), "attempt_latency_p50_ms": float64(2000), "attempt_latency_p95_ms": float64(4000),
		"ttft_samples": float64(0), "ttft_p50_ms": nil, "ttft_p95_ms": nil,
	})
	reasons, ok := summary["finish_reasons"].(map[string]any)
	if !ok {
		t.Fatalf("finish_reasons missing: %v", summary)
	}
	assertReportFields(t, reasons, map[string]any{"stop": float64(1), "length": float64(1), "unknown": float64(1)})
	for _, message := range []string{"WARNING", "short responses", "prompt size other than the requested 10 tokens"} {
		if !strings.Contains(diagnostics.String(), message) {
			t.Errorf("missing %q in %s", message, diagnostics.String())
		}
	}
}

func TestChatReportPartialRun(t *testing.T) {
	root := errors.New("transport failed")
	samples := []chatSample{
		reportSample(0, 0, 10, 8, 0, time.Second),
		reportSample(1, 0, 999, 999, 0, time.Second),
		reportSample(2, 0, 999, 999, 0, time.Second),
		reportSample(3, 0, 999, 999, 0, time.Second),
	}
	samples[1].Err, samples[2].Err, samples[3].Err = context.DeadlineExceeded, context.Canceled, root
	var out, diagnostics bytes.Buffer
	err := outputChatRun(&out, &diagnostics, "partial", reportOptions(4, 6), chatRun{Samples: samples, Elapsed: 2 * time.Second, PeakInFlight: 4, Err: root})
	for _, cause := range []error{root, context.DeadlineExceeded, context.Canceled} {
		if !errors.Is(err, cause) {
			t.Errorf("error %v does not retain %v", err, cause)
		}
	}
	assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{
		"expected_requests": float64(6), "completed_requests": float64(1), "failed_requests": float64(2),
		"canceled_requests": float64(1), "unstarted_requests": float64(2), "attempts": float64(4),
		"successful_attempts": float64(1), "complete": false, "output_tokens": float64(8), "prompt_tokens": float64(10),
		"output_tokens_per_second": float64(4), "requests_per_second": 0.5,
		"cached_prompt_tokens": nil, "cache_samples": float64(0), "latency_samples": float64(1),
	})
	for _, message := range []string{"ERROR: Request timed out", "ERROR: Couldn't generate with model", "transport failed", "partial"} {
		if !strings.Contains(diagnostics.String(), message) {
			t.Errorf("missing %q in %s", message, diagnostics.String())
		}
	}
}

func TestChatReportInterruptedPendingRetry(t *testing.T) {
	for _, tc := range []struct {
		name               string
		retries, maxTokens int
		outputs            []int
		canceled           bool
	}{
		{name: "pending first retry", retries: 2, maxTokens: 5, outputs: []int{2}, canceled: true},
		{name: "pending later retry", retries: 2, maxTokens: 5, outputs: []int{2, 3}, canceled: true},
		{name: "retries disabled", retries: 0, maxTokens: 5, outputs: []int{2}},
		{name: "budget exhausted", retries: 1, maxTokens: 5, outputs: []int{2, 3}},
		{name: "target reached", retries: 2, maxTokens: 5, outputs: []int{5}},
		{name: "zero target", retries: 2, maxTokens: 0, outputs: []int{2}},
		{name: "unlimited target", retries: 2, maxTokens: -1, outputs: []int{2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := reportOptions(3, 4)
			opts.retries, opts.maxTokens = reportPtr(tc.retries), reportPtr(tc.maxTokens)
			root := errors.New("peer failed")
			var samples []chatSample
			outputTokens := 0
			for attempt, count := range tc.outputs {
				s := reportSample(0, attempt, 10, count, time.Duration(attempt)*time.Second, time.Second)
				s.CachedPromptTokens = reportPtr(1)
				samples = append(samples, s)
				outputTokens += count
			}
			samples = append(samples, chatSample{Request: 1, Err: root}, chatSample{Request: 2, Err: context.Canceled})
			var out, diagnostics bytes.Buffer
			if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: samples, Elapsed: 2 * time.Second, Err: root}); !errors.Is(err, root) {
				t.Fatalf("lost run failure: %v", err)
			}
			completed, canceled := float64(1), float64(1)
			if tc.canceled {
				completed, canceled = 0, 2
			}
			assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{
				"complete": false, "completed_requests": completed, "failed_requests": float64(1),
				"canceled_requests": canceled, "unstarted_requests": float64(1),
				"requests_per_second": completed / 2,
				"attempts":            float64(len(samples)), "successful_attempts": float64(len(tc.outputs)),
				"output_tokens": float64(outputTokens), "output_tokens_per_second": float64(outputTokens) / 2,
				"prompt_tokens": float64(10 * len(tc.outputs)), "cached_prompt_tokens": float64(len(tc.outputs)),
				"cache_samples": float64(len(tc.outputs)), "latency_samples": float64(len(tc.outputs)),
			})
			rows, err := csv.NewReader(&out).ReadAll()
			if err != nil {
				t.Fatal(err)
			}
			if len(rows) != len(samples)+1 { // Physical attempts plus the unstarted-run error.
				t.Fatalf("invented attempt rows: %v", rows)
			}
			if tc.canceled && rows[len(tc.outputs)-1][9] != "short" {
				t.Errorf("successful physical attempt lost short status: %v", rows)
			}
		})
	}
}

func TestChatReportSchedulerCancellationAfterShortAttempt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		root := errors.New("peer failed after short response")
		firstAttempt := make(chan context.Context, 1)
		run := runChatRequests(t.Context(), 4, 2, 3, 5, time.Hour, 0, func(ctx context.Context, request, attempt int) chatSample {
			switch {
			case request == 0 && attempt == 0:
				firstAttempt <- ctx
				<-time.After(time.Second)
				return chatSample{PromptTokens: 10, OutputTokens: 2}
			case request == 1 && attempt == 0:
				// Attempt cleanup occurs after its successful result is fixed.
				first := <-firstAttempt
				<-first.Done()
				return chatSample{Err: root}
			case request == 0 && attempt == 1:
				// Cancellation may precede retry admission or interrupt it.
				<-ctx.Done()
				return chatSample{Err: ctx.Err()}
			default:
				t.Errorf("unexpected attempt: %d/%d", request, attempt)
				return chatSample{Err: errors.New("unexpected attempt")}
			}
		})
		if !errors.Is(run.Err, root) || len(run.Samples) < 2 || len(run.Samples) > 3 {
			t.Fatalf("unexpected scheduler result: %+v", run)
		}
		if first := run.Samples[0]; first.Request != 0 || first.Attempt != 0 || first.Err != nil || first.OutputTokens != 2 {
			t.Fatalf("short successful attempt was not preserved: %+v", first)
		}
		opts := reportOptions(2, 4)
		opts.retries, opts.maxTokens = reportPtr(3), reportPtr(5)
		var out, diagnostics bytes.Buffer
		if err := outputChatRun(&out, &diagnostics, "model", opts, run); !errors.Is(err, root) {
			t.Fatalf("lost run failure: %v", err)
		}
		assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{
			"complete": false, "completed_requests": float64(0), "failed_requests": float64(1),
			"canceled_requests": float64(1), "unstarted_requests": float64(2), "requests_per_second": float64(0),
			"attempts": float64(len(run.Samples)), "successful_attempts": float64(1),
			"prompt_tokens": float64(10), "output_tokens": float64(2), "short_responses": float64(1),
		})
	})
}

func TestChatReportMissingRequestsFailsClosed(t *testing.T) {
	var out, diagnostics bytes.Buffer
	err := outputChatRun(&out, &diagnostics, "missing", reportOptions(1, 2), chatRun{Samples: []chatSample{reportSample(0, 0, 10, 4, 0, time.Second)}, Elapsed: time.Second})
	if err == nil {
		t.Error("incomplete logical requests returned success")
	}
	assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"complete": false, "unstarted_requests": float64(1)})
	if !strings.Contains(diagnostics.String(), "ERROR") {
		t.Errorf("partial run has no diagnostic: %s", diagnostics.String())
	}
}

func TestChatReportCachedAvailability(t *testing.T) {
	for _, known := range []bool{false, true} {
		t.Run(map[bool]string{false: "unknown", true: "zero"}[known], func(t *testing.T) {
			sample := reportSample(0, 0, 0, 0, 0, time.Second)
			var want any
			count := float64(0)
			if known {
				sample.CachedPromptTokens = reportPtr(0)
				want = float64(0)
				count = 1
			}
			var out, diagnostics bytes.Buffer
			if err := outputChatRun(&out, &diagnostics, "cache", reportOptions(1, 1), chatRun{Samples: []chatSample{sample}, Elapsed: time.Second}); err != nil {
				t.Fatal(err)
			}
			assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"cached_prompt_tokens": want, "cache_samples": count})
		})
	}
}

func TestChatReportRejectsInvalidSuccessfulSamples(t *testing.T) {
	for name, mutate := range map[string]func(*chatSample){
		"negative latency":         func(s *chatSample) { s.Finished = s.Started.Add(-time.Second) },
		"latency exceeds run":      func(s *chatSample) { s.Finished = s.Started.Add(5 * time.Second) },
		"zero latency":             func(s *chatSample) { s.Finished = s.Started },
		"missing start":            func(s *chatSample) { s.Started = time.Time{} },
		"missing finish":           func(s *chatSample) { s.Finished = time.Time{} },
		"negative ttft":            func(s *chatSample) { s.TTFT = -1 },
		"ttft after finish":        func(s *chatSample) { s.TTFT = 3 * time.Second },
		"negative prompt":          func(s *chatSample) { s.PromptTokens = -1 },
		"negative output":          func(s *chatSample) { s.OutputTokens = -1 },
		"negative cache":           func(s *chatSample) { s.CachedPromptTokens = reportPtr(-1) },
		"cache exceeds prompt":     func(s *chatSample) { s.CachedPromptTokens = reportPtr(s.PromptTokens + 1) },
		"negative metric count":    func(s *chatSample) { s.Metrics = []Metrics{{Step: "generate", Count: -1, Duration: time.Second}} },
		"negative metric duration": func(s *chatSample) { s.Metrics = []Metrics{{Step: "generate", Count: 1, Duration: -1}} },
		"zero metric duration":     func(s *chatSample) { s.Metrics = []Metrics{{Step: "generate", Count: 1, Duration: 0}} },
	} {
		t.Run(name, func(t *testing.T) {
			valid := reportSample(0, 0, 10, 20, 0, time.Second)
			invalid := reportSample(1, 0, 10, 40, 0, 2*time.Second)
			mutate(&invalid)
			var out, diagnostics bytes.Buffer
			err := outputChatRun(&out, &diagnostics, "invalid", reportOptions(2, 2), chatRun{Samples: []chatSample{valid, invalid}, Elapsed: 4 * time.Second})
			if err == nil {
				t.Error("invalid sample returned success")
			}
			assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{
				"complete": false, "completed_requests": float64(1), "failed_requests": float64(1),
				"successful_attempts": float64(1), "latency_samples": float64(1), "output_tokens": float64(20),
				"prompt_tokens": float64(10), "output_tokens_per_second": float64(5),
			})
			if !strings.Contains(diagnostics.String(), "ERROR") {
				t.Errorf("no validation diagnostic: %s", diagnostics.String())
			}
		})
	}
}

func TestChatReportInvalidWallClockRatesAreNull(t *testing.T) {
	for _, elapsed := range []time.Duration{0, -time.Second} {
		t.Run(elapsed.String(), func(t *testing.T) {
			var out, diagnostics bytes.Buffer
			err := outputChatRun(&out, &diagnostics, "clock", reportOptions(1, 1), chatRun{Samples: []chatSample{reportSample(0, 0, 10, 20, 0, time.Second)}, Elapsed: elapsed})
			if err == nil {
				t.Error("nonpositive wall clock returned success")
			}
			assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"complete": false, "output_tokens_per_second": nil, "requests_per_second": nil})
		})
	}
}

func TestChatReportEmptyLatencySamplesAreNull(t *testing.T) {
	var out, diagnostics bytes.Buffer
	if err := outputChatRun(&out, &diagnostics, "empty", reportOptions(1, 1), chatRun{}); err == nil {
		t.Error("empty run returned success")
	}
	assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{
		"latency_samples": float64(0), "attempt_latency_p50_ms": nil, "attempt_latency_p95_ms": nil,
		"ttft_samples": float64(0), "ttft_p50_ms": nil, "ttft_p95_ms": nil,
	})
}

func TestChatReportSerialOutputCompatibility(t *testing.T) {
	first := reportSample(0, 0, 2, 1, 0, time.Second)
	first.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 1, Duration: time.Second}}
	last := reportSample(0, 1, 2, 6, time.Second, time.Second)
	last.Metrics = []Metrics{
		{Model: "model", Step: "prefill", Count: 2, Duration: 20 * time.Millisecond, CachedPromptCount: reportPtr(0)},
		{Model: "model", Step: "generate", Count: 6, Duration: 120 * time.Millisecond},
		{Model: "model", Step: "ttft", Count: 1, Duration: 10 * time.Millisecond},
	}
	for _, format := range []string{"csv", "benchstat"} {
		t.Run(format, func(t *testing.T) {
			opts := reportOptions(1, 1)
			opts.concurrency, opts.format = nil, &format
			var out, diagnostics bytes.Buffer
			if err := outputChatHeader(&out, opts); err != nil {
				t.Fatal(err)
			}
			if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: []chatSample{first, last}, Elapsed: 2 * time.Second}); err != nil {
				t.Fatal(err)
			}
			var want bytes.Buffer
			outputFormatHeader(&want, format, false)
			OutputMetrics(&want, format, last.Metrics, false)
			if out.String() != want.String() {
				t.Errorf("serial output changed:\ngot %q\nwant %q", out.String(), want.String())
			}
			if format == "csv" {
				const exact = "NAME,STEP,COUNT,NS_PER_COUNT,TOKEN_PER_SEC,CACHED_PROMPT_COUNT\nmodel,prefill,2,10000000.00,100.00,0\nmodel,generate,6,20000000.00,50.00,\nmodel,ttft,1,10000000,0,\n"
				if out.String() != exact {
					t.Errorf("unexpected historical CSV: %q", out.String())
				}
			}
			assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"concurrency": float64(1), "attempts": float64(2), "completed_requests": float64(1), "output_tokens": float64(7)})
		})
	}
}

func TestChatReportHeaders(t *testing.T) {
	for _, format := range []string{"csv", "benchstat"} {
		for _, concurrency := range []int{1, 3} {
			for _, verbose := range []bool{false, true} {
				opts := reportOptions(concurrency, 3)
				opts.format, opts.verbose = &format, &verbose
				var out, want bytes.Buffer
				if err := outputChatHeader(&out, opts); err != nil {
					t.Fatal(err)
				}
				if format == "csv" && concurrency > 1 {
					rows, err := csv.NewReader(&out).ReadAll()
					if err != nil {
						t.Fatal(err)
					}
					expected := []string{"NAME", "STEP", "COUNT", "NS_PER_COUNT", "TOKEN_PER_SEC", "CACHED_PROMPT_COUNT", "CONCURRENCY", "REQUEST", "ATTEMPT", "STATUS", "FINISH_REASON", "ERROR", "PROMPT_TOKENS", "OUTPUT_TOKENS", "CLIENT_LATENCY_NS", "TTFT_NS"}
					if len(rows) != 1 || !slices.Equal(rows[0], expected) {
						t.Errorf("concurrent header: %v", rows)
					}
				} else {
					outputFormatHeader(&want, format, verbose)
					if out.String() != want.String() {
						t.Errorf("header %s C=%d verbose=%t: got %q want %q", format, concurrency, verbose, out.String(), want.String())
					}
				}
			}
		}
	}
}

func TestChatReportConcurrentCSVAttemptMetadata(t *testing.T) {
	model := "model,\"quoted\"\nnext"
	root := errors.New("bad,\"frame\"\nnext")
	opts := reportOptions(3, 4)
	opts.maxTokens, opts.debug = reportPtr(10), reportPtr(true)
	samples := []chatSample{
		reportSample(0, 0, 12, 2, 0, time.Second),
		reportSample(0, 1, 12, 10, time.Second, 2*time.Second),
		reportSample(1, 0, 12, 10, 0, 3*time.Second),
		reportSample(2, 0, 999, 999, 0, time.Second),
		reportSample(3, 0, 999, 999, 0, time.Second),
	}
	for i := range samples {
		samples[i].Metrics = []Metrics{
			{Model: model, Step: "prefill", Count: 10, Duration: 100 * time.Millisecond, CachedPromptCount: reportPtr(2)},
			{Model: model, Step: "generate", Count: samples[i].OutputTokens, Duration: time.Second},
		}
	}
	samples[0].TTFT = 25 * time.Millisecond
	samples[0].Text = "debug-only-text"
	samples[0].FinishReason = "stop,\"now\"\nnext"
	samples[1].Metrics = nil // Usage-only completions still need an attempt record.
	samples[2].Metrics = append(samples[2].Metrics, Metrics{Model: model, Step: "ttft", Count: 1, Duration: 0})
	samples[3].Err, samples[4].Err = root, context.Canceled
	var out, diagnostics bytes.Buffer
	if err := outputChatHeader(&out, opts); err != nil {
		t.Fatal(err)
	}
	if err := outputChatRun(&out, &diagnostics, model, opts, chatRun{Samples: samples, Elapsed: 3 * time.Second, PeakInFlight: 3, Err: root}); !errors.Is(err, root) {
		t.Fatalf("error = %v", err)
	}
	rows, err := csv.NewReader(&out).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 8 {
		t.Fatalf("got %d records, want header and seven data records: %v", len(rows), rows)
	}
	wantAttempts := [][3]string{{"0", "0", "short"}, {"0", "0", "short"}, {"0", "1", "complete"}, {"1", "0", "complete"}, {"1", "0", "complete"}, {"2", "0", "error"}, {"3", "0", "canceled"}}
	for i, row := range rows[1:] {
		if len(row) != 16 {
			t.Fatalf("mixed row width: %v", row)
		}
		if row[0] != model || row[6] != "3" || row[7] != wantAttempts[i][0] || row[8] != wantAttempts[i][1] || row[9] != wantAttempts[i][2] {
			t.Errorf("attempt %d metadata: %v", i, row)
		}
		if row[7] == "0" && row[8] == "0" {
			if row[10] != samples[0].FinishReason || row[12] != "12" || row[13] != "2" || row[14] != "1000000000" || row[15] != "25000000" {
				t.Errorf("first attempt counters: %v", row)
			}
		} else if row[15] != "" {
			t.Errorf("invented missing TTFT: %v", row)
		}
		if row[7] == "2" && row[11] != root.Error() {
			t.Errorf("escaped error = %q", row[11])
		}
		if row[9] == "error" || row[9] == "canceled" {
			for _, column := range []int{2, 3, 4, 5, 12, 13} {
				if row[column] != "" {
					t.Errorf("failed counts/rates presented as authoritative: %v", row)
				}
			}
		}
		if strings.Contains(strings.Join(row, ""), "debug-only-text") {
			t.Error("debug text leaked into CSV")
		}
	}
	if !slices.Equal(rows[1][:6], []string{model, "prefill", "10", "10000000.00", "100.00", "2"}) {
		t.Errorf("legacy metric fields changed: %v", rows[1])
	}
	if !strings.Contains(diagnostics.String(), "# request=0 attempt=0\ndebug-only-text\n") {
		t.Errorf("missing labeled debug: %s", diagnostics.String())
	}
}

func TestChatReportConcurrentBenchstatIdentities(t *testing.T) {
	first := reportSample(0, 0, 10, 2, 0, time.Second)
	last := reportSample(0, 1, 10, 10, time.Second, time.Second)
	failed := reportSample(1, 0, 500, 500, 0, time.Second)
	failed.Err = errors.New("bad\nBenchmarkInjected")
	for _, s := range []*chatSample{&first, &last, &failed} {
		s.Metrics = []Metrics{{Model: "model", Step: "generate", Count: s.OutputTokens, Duration: time.Second}}
	}
	opts := reportOptions(2, 2)
	opts.format, opts.maxTokens = reportPtr("benchstat"), reportPtr(10)
	var out, diagnostics bytes.Buffer
	if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: []chatSample{first, last, failed}, Elapsed: 2 * time.Second, Err: failed.Err}); !errors.Is(err, failed.Err) {
		t.Fatalf("error = %v", err)
	}
	var names []string
	comments := 0
	for line := range strings.Lines(out.String()) {
		if strings.HasPrefix(line, "Benchmark") {
			name := strings.Fields(line)[0]
			if name != "BenchmarkModel/name=model/concurrency=2/step=generate" {
				t.Errorf("benchmark identity = %q", name)
			}
			names = append(names, name)
		} else if strings.HasPrefix(line, "# request=") {
			comments++
		}
	}
	if len(names) != 2 || comments != 3 {
		t.Errorf("got %d metric lines and %d attempt comments: %s", len(names), comments, out.String())
	}
	for _, want := range []string{"request=0 attempt=0", "request=0 attempt=1", "request=1 attempt=0", "status=short", "status=complete", "status=error", `finish_reason="stop"`, "prompt_tokens=10", "output_tokens=2", "client_latency_ns=1000000000", `error="bad\nBenchmarkInjected"`} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("missing %q: %s", want, out.String())
		}
	}
	if first.Metrics[0].Model != "model" || first.Metrics[0].Step != "generate" {
		t.Fatal("formatting mutated original metrics")
	}
}

func TestChatReportSerialErrorRetainsLastSuccess(t *testing.T) {
	first := reportSample(0, 0, 10, 2, 0, time.Second)
	first.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 2, Duration: time.Second}}
	failed := reportSample(0, 1, 900, 900, time.Second, time.Second)
	failed.Err = errors.New("No metrics received, stream failed")
	for _, format := range []string{"csv", "benchstat"} {
		t.Run(format, func(t *testing.T) {
			opts := reportOptions(1, 1)
			opts.format = &format
			var out, diagnostics bytes.Buffer
			if err := outputChatHeader(&out, opts); err != nil {
				t.Fatal(err)
			}
			if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: []chatSample{first, failed}, Elapsed: 2 * time.Second, Err: failed.Err}); !errors.Is(err, failed.Err) {
				t.Fatalf("error = %v", err)
			}
			if !strings.Contains(out.String(), "generate") || !strings.Contains(out.String(), "error") || !strings.Contains(out.String(), "No metrics received") {
				t.Errorf("missing successful attempt or error: %s", out.String())
			}
			if format == "csv" {
				if rows, err := csv.NewReader(&out).ReadAll(); err != nil || len(rows) != 3 {
					t.Errorf("invalid historical-width rows: %v %v", rows, err)
				}
			}
			assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"complete": false, "completed_requests": float64(0), "failed_requests": float64(1), "output_tokens": float64(2)})
		})
	}
}

type reportWriter struct {
	bytes.Buffer
	calls int
	err   error
	short bool
}

func (w *reportWriter) Write(p []byte) (int, error) {
	w.calls++
	if w.err != nil {
		return 0, w.err
	}
	if w.short {
		return w.Buffer.Write(p[:len(p)/2])
	}
	return w.Buffer.Write(p)
}

func TestChatReportWriterErrors(t *testing.T) {
	root, outputErr, summaryErr := errors.New("run root"), errors.New("output writer"), errors.New("summary writer")
	sample := reportSample(0, 0, 10, 20, 0, time.Second)
	sample.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 20, Duration: time.Second}}
	for _, format := range []string{"csv", "benchstat"} {
		for _, concurrency := range []int{1, 2} {
			for _, failure := range []string{"none", "output", "diagnostics", "both", "short output", "short diagnostics"} {
				t.Run(format+"/"+failure+"/"+string(rune('0'+concurrency)), func(t *testing.T) {
					opts := reportOptions(concurrency, 1)
					opts.format = &format
					out, diagnostics := &reportWriter{}, &reportWriter{}
					var runErr error
					switch failure {
					case "output":
						out.err = outputErr
					case "diagnostics":
						diagnostics.err = summaryErr
					case "both":
						out.err, diagnostics.err, runErr = outputErr, summaryErr, root
					case "short output":
						out.short = true
					case "short diagnostics":
						diagnostics.short = true
					}
					err := outputChatRun(out, diagnostics, "model", opts, chatRun{Samples: []chatSample{sample}, Elapsed: time.Second, Err: runErr})
					if failure == "none" && err != nil {
						t.Fatal(err)
					}
					for _, cause := range []error{out.err, diagnostics.err, runErr} {
						if cause != nil && !errors.Is(err, cause) {
							t.Errorf("%v lost %v", err, cause)
						}
					}
					if (out.short || diagnostics.short) && !errors.Is(err, io.ErrShortWrite) {
						t.Errorf("short write = %v", err)
					}
					if out.calls != 1 || diagnostics.calls != 1 {
						t.Errorf("writes = (%d,%d), want (1,1)", out.calls, diagnostics.calls)
					}
					if failure == "output" || failure == "short output" {
						assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"complete": false})
					}
				})
			}
		}
	}
}

func TestChatReportHeaderWriterErrors(t *testing.T) {
	sentinel := errors.New("header writer")
	for _, concurrency := range []int{1, 2} {
		out := &reportWriter{err: sentinel}
		if err := outputChatHeader(out, reportOptions(concurrency, 2)); !errors.Is(err, sentinel) {
			t.Errorf("header error = %v", err)
		}
		out = &reportWriter{short: true}
		if err := outputChatHeader(out, reportOptions(concurrency, 2)); !errors.Is(err, io.ErrShortWrite) {
			t.Errorf("short header write = %v", err)
		}
	}
}

func TestChatReportRunFailureVisibleWithoutSampleError(t *testing.T) {
	root := errors.New("scheduler stopped")
	for _, format := range []string{"csv", "benchstat"} {
		for _, concurrency := range []int{1, 2} {
			var out, diagnostics bytes.Buffer
			opts := reportOptions(concurrency, 2)
			opts.format = &format
			if err := outputChatHeader(&out, opts); err != nil {
				t.Fatal(err)
			}
			if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Err: root}); !errors.Is(err, root) {
				t.Fatalf("error = %v", err)
			}
			if !strings.Contains(out.String(), "error") || !strings.Contains(out.String(), root.Error()) {
				t.Errorf("silent partial output: %s", out.String())
			}
			if format == "csv" {
				if _, err := csv.NewReader(&out).ReadAll(); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
}

func TestChatReportRejectsUnknownFormat(t *testing.T) {
	opts := reportOptions(1, 1)
	opts.format = reportPtr("not-a-format")
	var out, diagnostics bytes.Buffer
	if err := outputChatHeader(&out, opts); err == nil {
		t.Error("invalid header format accepted")
	}
	if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: []chatSample{reportSample(0, 0, 10, 20, 0, time.Second)}, Elapsed: time.Second}); err == nil {
		t.Error("invalid report format accepted")
	}
	assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"complete": false})
}

func TestChatReportOpenAINoTimingsNote(t *testing.T) {
	for _, prefill := range []bool{false, true} {
		opts := reportOptions(1, 1)
		opts.openaiURL = reportPtr("http://example.invalid/v1")
		sample := reportSample(0, 0, 10, 20, 0, time.Second)
		if prefill {
			sample.Metrics = []Metrics{{Model: "model", Step: "prefill", Count: 10, Duration: time.Millisecond}}
		}
		var out, diagnostics bytes.Buffer
		if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: []chatSample{sample}, Elapsed: time.Second}); err != nil {
			t.Fatal(err)
		}
		note := "# NOTE: Server reported no timings; no prefill rate available (see ttft)"
		if strings.Contains(diagnostics.String(), note) == prefill {
			t.Errorf("no-timings note with prefill=%t: %s", prefill, diagnostics.String())
		}
	}
}

func TestChatReportUsesWallClockForOverlappingAttempts(t *testing.T) {
	samples := []chatSample{
		reportSample(0, 0, 100, 30, 0, 3*time.Second),
		reportSample(1, 0, 200, 50, time.Second, 3*time.Second),
	}
	samples[0].TTFT, samples[1].TTFT = 100*time.Millisecond, 300*time.Millisecond
	var out, diagnostics bytes.Buffer
	if err := outputChatRun(&out, &diagnostics, "model", reportOptions(2, 2), chatRun{
		Samples: samples, Elapsed: 4 * time.Second, PeakInFlight: 2,
	}); err != nil {
		t.Fatal(err)
	}
	summary := reportSummary(t, diagnostics.String())
	assertReportFields(t, summary, map[string]any{
		"type": "chat_summary", "api": "chat", "model": "model", "concurrency": float64(2),
		"peak_in_flight": float64(2), "expected_requests": float64(2), "completed_requests": float64(2),
		"failed_requests": float64(0), "canceled_requests": float64(0), "unstarted_requests": float64(0),
		"attempts": float64(2), "successful_attempts": float64(2), "complete": true,
		"elapsed_ns": float64(4 * time.Second), "output_tokens": float64(80), "prompt_tokens": float64(300),
		"output_tokens_per_second": float64(20), "requests_per_second": 0.5,
		"latency_samples": float64(2), "attempt_latency_p50_ms": float64(3000), "attempt_latency_p95_ms": float64(3000),
		"ttft_samples": float64(2), "ttft_p50_ms": float64(100), "ttft_p95_ms": float64(300),
	})
	if math.Abs(summary["output_tokens_per_second"].(float64)-80.0/6) < 1e-9 {
		t.Fatal("throughput divided by summed overlapping attempt durations")
	}
}
