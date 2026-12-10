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
	"strconv"
	"strings"
	"testing"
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

func TestChatReportSerialOutputCompatibility(t *testing.T) {
	first := reportSample(0, 0, 2, 1, 0, time.Second)
	first.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 1, Duration: time.Second}}
	last := reportSample(0, 1, 2, 6, time.Second, time.Second)
	// Both transports append the ttft metric only alongside a first-token
	// timestamp, so a realistic final attempt carries both.
	last.TTFT = 10 * time.Millisecond
	last.Metrics = []Metrics{
		{Model: "model", Step: "prefill", Count: 2, Duration: 20 * time.Millisecond, CachedPromptCount: reportPtr(0)},
		{Model: "model", Step: "generate", Count: 6, Duration: 120 * time.Millisecond},
		{Model: "model", Step: "ttft", Count: 1, Duration: 10 * time.Millisecond},
	}
	for _, format := range []string{"csv", "benchstat"} {
		t.Run(format, func(t *testing.T) {
			opts := reportOptions(1, 1)
			opts.concurrency, opts.format, opts.maxTokens = nil, &format, reportPtr(5)
			var out, diagnostics bytes.Buffer
			if err := outputChatHeader(&out, opts); err != nil {
				t.Fatal(err)
			}
			if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: []chatSample{first, last}, Elapsed: 2 * time.Second}); err != nil {
				t.Fatal(err)
			}
			if format == "csv" {
				// Serial keeps its row selection (the attempt that ends the request;
				// the short first attempt is retried) and its metric columns; the
				// per-attempt metadata is appended, never interleaved.
				const exact = "NAME,STEP,COUNT,NS_PER_COUNT,TOKEN_PER_SEC,CACHED_PROMPT_COUNT,CONCURRENCY,REQUEST,ATTEMPT,STATUS,FINISH_REASON,ERROR,PROMPT_TOKENS,OUTPUT_TOKENS,CLIENT_LATENCY_NS,TTFT_NS,REASONING_TOKENS,REASONING_SOURCE\n" +
					"model,prefill,2,10000000.00,100.00,0,1,0,1,complete,stop,,2,6,1000000000,10000000,0,\n" +
					"model,generate,6,20000000.00,50.00,,1,0,1,complete,stop,,2,6,1000000000,10000000,0,\n" +
					"model,ttft,1,10000000,0,,1,0,1,complete,stop,,2,6,1000000000,10000000,0,\n"
				if out.String() != exact {
					t.Errorf("unexpected serial CSV:\ngot %q\nwant %q", out.String(), exact)
				}
			} else {
				var want bytes.Buffer
				outputFormatHeader(&want, format, false)
				OutputMetrics(&want, format, last.Metrics, false)
				if out.String() != want.String() {
					t.Errorf("serial output changed:\ngot %q\nwant %q", out.String(), want.String())
				}
			}
			assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{"concurrency": float64(1), "attempts": float64(2), "completed_requests": float64(1), "output_tokens": float64(7)})
		})
	}
}

// Per-attempt reasoning columns name each count's provenance; the summary
// totals them and separates the chunk-derived (approximate) portion.
func TestChatReportReasoningColumns(t *testing.T) {
	usage := reportSample(0, 0, 10, 8, 0, time.Second)
	usage.ReasoningTokens, usage.ReasoningSource = 7, reasoningSourceUsage
	usage.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 8, Duration: time.Second}}
	chunks := reportSample(1, 0, 10, 6, 0, time.Second)
	chunks.ReasoningTokens, chunks.ReasoningSource = 3, reasoningSourceChunks
	chunks.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 6, Duration: time.Second}}
	opts := reportOptions(1, 2)
	var out, diagnostics bytes.Buffer
	if err := outputChatHeader(&out, opts); err != nil {
		t.Fatal(err)
	}
	if err := outputChatRun(&out, &diagnostics, "model", opts, chatRun{Samples: []chatSample{usage, chunks}, Elapsed: 2 * time.Second}); err != nil {
		t.Fatal(err)
	}
	assertReportFields(t, reportSummary(t, diagnostics.String()), map[string]any{
		"reasoning_tokens": float64(10), "approximate_reasoning_tokens": float64(3), "reasoning_samples": float64(2),
	})
	rows, err := csv.NewReader(&out).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	wantReasoning := map[int][2]string{0: {"7", "usage"}, 1: {"3", "chunks"}}
	for _, row := range rows[1:] {
		request, err := strconv.Atoi(row[7])
		if err != nil {
			t.Fatalf("request column: %v", row)
		}
		if got := row[16]; got != wantReasoning[request][0] || row[17] != wantReasoning[request][1] {
			t.Errorf("request %d reasoning = (%s, %s), want %v", request, row[16], row[17], wantReasoning[request])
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
		if len(row) != 18 {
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
			for _, column := range []int{2, 3, 4, 5, 12, 13, 16, 17} {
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

func TestChatRunStreamPrintsAttemptsAsTheySettle(t *testing.T) {
	short := reportSample(0, 0, 10, 5, 0, time.Second)
	full := reportSample(0, 1, 11, 50, time.Second, time.Second)
	short.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 5, Duration: time.Second}}
	full.Metrics = []Metrics{{Model: "model", Step: "generate", Count: 50, Duration: time.Second}}
	streamFor := func(out, diagnostics io.Writer, concurrency int) chatRunStream {
		opts := reportOptions(concurrency, 1)
		opts.format, opts.maxTokens = reportPtr("benchstat"), reportPtr(50)
		return chatRunStream{out: out, diagnostics: diagnostics, model: "model", opts: opts}
	}

	t.Run("serial holds a retried attempt", func(t *testing.T) {
		var out, diagnostics bytes.Buffer
		stream := streamFor(&out, &diagnostics, 1)
		stream.attempt(short)
		if out.String() != "" {
			t.Errorf("short attempt printed before its retry's outcome: %q", out.String())
		}
		stream.attempt(full)
		if !strings.Contains(out.String(), "step=generate") {
			t.Errorf("full attempt not printed as it arrived: %q", out.String())
		}
		before := out.String()
		if err := stream.finish(chatRun{Samples: []chatSample{short, full}, Elapsed: 2 * time.Second}); err != nil {
			t.Fatal(err)
		}
		if extra := out.String()[len(before):]; extra != "" {
			t.Errorf("finish printed rows for settled attempts: %q", extra)
		}
	})

	t.Run("serial prints a held-back attempt when its retry is canceled", func(t *testing.T) {
		var out, diagnostics bytes.Buffer
		stream := streamFor(&out, &diagnostics, 1)
		stream.attempt(short)
		if err := stream.finish(chatRun{Samples: []chatSample{short}, Elapsed: time.Second, Err: context.Canceled}); !errors.Is(err, context.Canceled) {
			t.Fatalf("finish error = %v", err)
		}
		if !strings.Contains(out.String(), "step=generate") {
			t.Errorf("held-back attempt lost at finish: %q", out.String())
		}
	})

	t.Run("concurrent prints every attempt", func(t *testing.T) {
		var out, diagnostics bytes.Buffer
		stream := streamFor(&out, &diagnostics, 2)
		stream.attempt(short)
		if !strings.Contains(out.String(), "# request=0 attempt=0 ") {
			t.Errorf("short attempt not printed as it arrived: %q", out.String())
		}
	})
}
