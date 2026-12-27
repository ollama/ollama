package main

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
)

type chatSummary struct {
	Type                  string         `json:"type"`
	API                   string         `json:"api"`
	Model                 string         `json:"model"`
	Concurrency           int            `json:"concurrency"`
	PeakInFlight          int            `json:"peak_in_flight"`
	ExpectedRequests      int            `json:"expected_requests"`
	CompletedRequests     int            `json:"completed_requests"`
	FailedRequests        int            `json:"failed_requests"`
	CanceledRequests      int            `json:"canceled_requests"`
	UnstartedRequests     int            `json:"unstarted_requests"`
	Attempts              int            `json:"attempts"`
	SuccessfulAttempts    int            `json:"successful_attempts"`
	Complete              bool           `json:"complete"`
	ElapsedNS             int64          `json:"elapsed_ns"`
	OutputTokens          int            `json:"output_tokens"`
	PromptTokens          int            `json:"prompt_tokens"`
	ReasoningTokens       int            `json:"reasoning_tokens"`
	ApproximateReasoning  int            `json:"approximate_reasoning_tokens"`
	ReasoningSamples      int            `json:"reasoning_samples"`
	CachedPromptTokens    *int           `json:"cached_prompt_tokens"`
	CacheSamples          int            `json:"cache_samples"`
	ShortResponses        int            `json:"short_responses"`
	PromptSizeDrift       int            `json:"prompt_size_drift"`
	FinishReasons         map[string]int `json:"finish_reasons"`
	OutputTokensPerSecond *float64       `json:"output_tokens_per_second"`
	RequestsPerSecond     *float64       `json:"requests_per_second"`
	LatencySamples        int            `json:"latency_samples"`
	AttemptLatencyP50MS   *float64       `json:"attempt_latency_p50_ms"`
	AttemptLatencyP95MS   *float64       `json:"attempt_latency_p95_ms"`
	TTFTSamples           int            `json:"ttft_samples"`
	TTFTP50MS             *float64       `json:"ttft_p50_ms"`
	TTFTP95MS             *float64       `json:"ttft_p95_ms"`
}

// chatAttemptColumns are the per-attempt metadata CSV columns appended to the
// six metric columns for every chat run, serial included.
var chatAttemptColumns = []string{
	"CONCURRENCY", "REQUEST", "ATTEMPT", "STATUS", "FINISH_REASON", "ERROR",
	"PROMPT_TOKENS", "OUTPUT_TOKENS", "CLIENT_LATENCY_NS", "TTFT_NS",
	"REASONING_TOKENS", "REASONING_SOURCE",
}

func outputChatHeader(out io.Writer, opts flagOptions) error {
	if *opts.format != "csv" && *opts.format != "benchstat" {
		return fmt.Errorf("unknown output format %q", *opts.format)
	}
	var header bytes.Buffer
	if *opts.format == "csv" {
		w := csv.NewWriter(&header)
		if err := w.Write(append([]string{"NAME", "STEP", "COUNT", "NS_PER_COUNT", "TOKEN_PER_SEC", "CACHED_PROMPT_COUNT"}, chatAttemptColumns...)); err != nil {
			return err
		}
		w.Flush()
		if err := w.Error(); err != nil {
			return err
		}
	} else {
		outputFormatHeader(&header, *opts.format, *opts.verbose)
	}
	return writeChatReport(out, header.Bytes())
}

func outputChatRun(out, diagnostics io.Writer, model string, opts flagOptions, run chatRun) error {
	stream := chatRunStream{out: out, diagnostics: diagnostics, model: model, opts: opts}
	for _, s := range run.Samples {
		stream.attempt(s)
	}
	return stream.finish(run)
}

// chatRunStream prints a chat run while its attempts arrive. An attempt's rows
// and diagnostics print once it settles, so a serial run reports each request
// when it finishes rather than when the whole run ends, and an interrupted run
// keeps what it printed. Run-wide messages and the summary wait for the end of
// the run.
type chatRunStream struct {
	out, diagnostics io.Writer
	model            string
	opts             flagOptions
	// formatErr carries row formatting and write failures into the summary.
	formatErr error
}

// attempt prints one attempt's diagnostics, and its rows unless a serial run
// may still replace them with a retry's.
func (st *chatRunStream) attempt(s chatSample) {
	if chatConcurrency(st.opts) > 1 || chatAttemptSettled(chatRetries(st.opts), *st.opts.maxTokens, s) {
		st.formatErr = errors.Join(st.formatErr, outputChatAttempt(st.out, st.model, st.opts, s))
	}
	if st.opts.debug != nil && *st.opts.debug && s.Text != "" {
		fmt.Fprintf(st.diagnostics, "# request=%d attempt=%d\n%s\n", s.Request, s.Attempt, s.Text)
	}
	if s.Err == nil {
		return
	}
	if errors.Is(s.Err, context.DeadlineExceeded) {
		fmt.Fprintf(st.diagnostics, "ERROR: Request timed out with model '%s' after %vs (request=%d attempt=%d): %v\n", st.model, *st.opts.timeout, s.Request, s.Attempt, s.Err)
	} else {
		fmt.Fprintf(st.diagnostics, "ERROR: Couldn't generate with model '%s' (request=%d attempt=%d): %v\n", st.model, s.Request, s.Attempt, s.Err)
	}
}

// finish validates the collected run, prints the rows held back for a serial
// run whose retry never started, then the run-wide messages and the summary.
func (st *chatRunStream) finish(run chatRun) error {
	out, diagnostics, model, opts := st.out, st.diagnostics, st.model, st.opts
	summary := chatSummary{
		Type: "chat_summary", API: "chat", Model: model, Concurrency: chatConcurrency(opts),
		PeakInFlight: run.PeakInFlight, ExpectedRequests: *opts.epochs, Attempts: len(run.Samples),
		ElapsedNS:     run.Elapsed.Nanoseconds(),
		FinishReasons: make(map[string]int),
	}
	if opts.openaiURL != nil && *opts.openaiURL != "" {
		summary.API = "openai"
	}
	var messages, rows bytes.Buffer
	var errs []error
	errs = append(errs, run.Err)
	final := make(map[int]chatSample)
	lastSuccess := make(map[int]chatSample)
	samples := slices.Clone(run.Samples)
	hasPrefill := false
	var latencies, ttfts []time.Duration
	for i, s := range samples {
		if s.Err == nil {
			s.Err = validateChatSample(s, run.Elapsed)
		}
		samples[i] = s
		final[s.Request] = s
		if s.Err != nil {
			errs = append(errs, s.Err)
			continue
		}
		summary.SuccessfulAttempts++
		for _, m := range s.Metrics {
			hasPrefill = hasPrefill || strings.HasPrefix(m.Step, "prefill")
		}
		lastSuccess[s.Request] = s
		summary.OutputTokens += s.OutputTokens
		summary.PromptTokens += s.PromptTokens
		if s.ReasoningSource != "" {
			summary.ReasoningSamples++
			summary.ReasoningTokens += s.ReasoningTokens
			if s.ReasoningSource == reasoningSourceChunks {
				summary.ApproximateReasoning += s.ReasoningTokens
			}
		}
		if s.CachedPromptTokens != nil {
			if summary.CachedPromptTokens == nil {
				summary.CachedPromptTokens = new(int)
			}
			*summary.CachedPromptTokens += *s.CachedPromptTokens
			summary.CacheSamples++
		}
		if opts.maxTokens != nil && *opts.maxTokens > 0 && s.OutputTokens < *opts.maxTokens {
			summary.ShortResponses++
		}
		if opts.promptTokens != nil && *opts.promptTokens > 0 && s.PromptTokens != *opts.promptTokens {
			summary.PromptSizeDrift++
		}
		reason := s.FinishReason
		if reason == "" {
			reason = "unknown"
		}
		summary.FinishReasons[reason]++
		latencies = append(latencies, s.Finished.Sub(s.Started))
		if s.TTFT > 0 {
			ttfts = append(ttfts, s.TTFT)
		}
	}
	for request := range summary.ExpectedRequests {
		s, ok := final[request]
		switch {
		case !ok:
			summary.UnstartedRequests++
		case s.Err == nil:
			// Cancellation can prevent a required retry from starting without
			// invalidating the successful short attempt already collected.
			if run.Err != nil && opts.maxTokens != nil && *opts.maxTokens > 0 && s.OutputTokens < *opts.maxTokens && s.Attempt < chatRetries(opts) {
				summary.CanceledRequests++
			} else {
				summary.CompletedRequests++
			}
		case errors.Is(s.Err, context.Canceled):
			summary.CanceledRequests++
		default:
			summary.FailedRequests++
		}
	}
	if summary.UnstartedRequests > 0 {
		errs = append(errs, fmt.Errorf("incomplete chat run: %d requests unstarted", summary.UnstartedRequests))
	}
	runErr := errors.Join(errs...)
	if runErr != nil {
		fmt.Fprintf(&messages, "ERROR: Partial chat run for '%s': %v\n", model, runErr)
	}
	if summary.ShortResponses > 0 {
		fmt.Fprintf(&messages, "WARNING: %d/%d attempts for '%s' had short responses (<%d tokens). Generation metrics may be unreliable.\n", summary.ShortResponses, summary.SuccessfulAttempts, model, *opts.maxTokens)
	}
	if summary.PromptSizeDrift > 0 {
		fmt.Fprintf(&messages, "WARNING: %d attempts for '%s' ran at a prompt size other than the requested %d tokens.\n", summary.PromptSizeDrift, model, *opts.promptTokens)
	}
	if summary.API == "openai" && summary.SuccessfulAttempts > 0 && !hasPrefill {
		fmt.Fprintln(&messages, "# NOTE: Server reported no timings; no prefill rate available (see ttft)")
	}
	if run.Elapsed > 0 {
		outputRate := float64(summary.OutputTokens) / run.Elapsed.Seconds()
		requestRate := float64(summary.CompletedRequests) / run.Elapsed.Seconds()
		summary.OutputTokensPerSecond, summary.RequestsPerSecond = &outputRate, &requestRate
	}
	summary.LatencySamples, summary.TTFTSamples = len(latencies), len(ttfts)
	summary.AttemptLatencyP50MS, summary.AttemptLatencyP95MS = chatPercentiles(latencies)
	summary.TTFTP50MS, summary.TTFTP95MS = chatPercentiles(ttfts)
	// Settled attempts printed as they arrived; what remains is a short
	// success whose required retry never started.
	formatErr := st.formatErr
	for _, s := range samples {
		if summary.Concurrency == 1 && lastSuccess[s.Request].Attempt == s.Attempt && !chatAttemptSettled(chatRetries(opts), *opts.maxTokens, s) {
			formatErr = errors.Join(formatErr, outputChatAttempt(out, model, opts, s))
		}
	}
	if runErr != nil && (summary.UnstartedRequests > 0 || summary.FailedRequests+summary.CanceledRequests == 0) {
		formatErr = errors.Join(formatErr, outputChatRunError(&rows, model, opts, runErr))
	}
	outputErr := writeChatReport(out, rows.Bytes())
	metricsErr := errors.Join(formatErr, outputErr)
	if metricsErr != nil {
		fmt.Fprintf(&messages, "ERROR: Couldn't write chat metrics: %v\n", metricsErr)
	}
	summary.Complete = runErr == nil && metricsErr == nil && summary.CompletedRequests == summary.ExpectedRequests
	encodeErr := json.NewEncoder(&messages).Encode(summary)
	writeErr := writeChatReport(diagnostics, messages.Bytes())
	return errors.Join(runErr, formatErr, encodeErr, outputErr, writeErr)
}

func writeChatReport(out io.Writer, data []byte) error {
	n, err := out.Write(data)
	if err == nil && n != len(data) {
		return io.ErrShortWrite
	}
	return err
}

func outputChatRunError(out *bytes.Buffer, model string, opts flagOptions, err error) error {
	if *opts.format == "benchstat" {
		fmt.Fprintf(out, "# chat run status=error complete=false error=%q\n", err.Error())
		return nil
	}
	row := append([]string{model, "error", "", "", "", ""},
		strconv.Itoa(chatConcurrency(opts)), "", "", "error", "", err.Error(), "", "", "", "", "", "")
	w := csv.NewWriter(out)
	if err := w.Write(row); err != nil {
		return err
	}
	w.Flush()
	return w.Error()
}

func outputChatAttempt(out io.Writer, model string, opts flagOptions, s chatSample) error {
	concurrency := chatConcurrency(opts)
	status := "complete"
	switch {
	case errors.Is(s.Err, context.Canceled):
		status = "canceled"
	case s.Err != nil:
		status = "error"
	case opts.maxTokens != nil && *opts.maxTokens > 0 && s.OutputTokens < *opts.maxTokens:
		status = "short"
	}
	var errText, prompt, output, latency, ttft string
	if s.Err != nil {
		errText = s.Err.Error()
	} else {
		prompt, output = strconv.Itoa(s.PromptTokens), strconv.Itoa(s.OutputTokens)
	}
	if s.Finished.After(s.Started) {
		latency = strconv.FormatInt(s.Finished.Sub(s.Started).Nanoseconds(), 10)
		if s.TTFT > 0 && s.TTFT <= s.Finished.Sub(s.Started) {
			ttft = strconv.FormatInt(s.TTFT.Nanoseconds(), 10)
		}
	}
	if *opts.format == "benchstat" {
		if concurrency > 1 || s.Err != nil {
			fmt.Fprintf(out, "# request=%d attempt=%d concurrency=%d status=%s finish_reason=%q error=%q prompt_tokens=%s output_tokens=%s client_latency_ns=%s ttft_ns=%s\n",
				s.Request, s.Attempt, concurrency, status, s.FinishReason, errText, prompt, output, latency, ttft)
		}
		if s.Err == nil {
			metrics := s.Metrics
			if concurrency > 1 {
				metrics = slices.Clone(metrics)
				for i := range metrics {
					metrics[i].Model += fmt.Sprintf("/concurrency=%d", concurrency)
				}
			}
			OutputMetrics(out, *opts.format, metrics, *opts.verbose)
		}
		return nil
	}
	// CSV: serial and concurrent attempts share one row layout. Serial keeps
	// its row selection (outputChatRun emits the final successful attempt per
	// request plus failures); columns 0-5 hold the same metric fields as the
	// historical serial rows.
	metadata := []string{strconv.Itoa(concurrency), strconv.Itoa(s.Request), strconv.Itoa(s.Attempt), status, s.FinishReason, errText, prompt, output, latency, ttft}
	if s.Err == nil {
		metadata = append(metadata, strconv.Itoa(s.ReasoningTokens), s.ReasoningSource)
	} else {
		metadata = append(metadata, "", "")
	}
	w := csv.NewWriter(out)
	written := false
	if s.Err == nil {
		for _, m := range s.Metrics {
			if m.Step == "ttft" && s.TTFT == 0 {
				continue
			}
			row := []string{m.Model, m.Step, "1", strconv.FormatInt(m.Duration.Nanoseconds(), 10), "0", ""}
			if m.CachedPromptCount != nil {
				row[5] = strconv.Itoa(*m.CachedPromptCount)
			}
			if isRateStep(m.Step) {
				var nsPerToken, tokensPerSec float64
				if m.Count > 0 {
					nsPerToken = float64(m.Duration.Nanoseconds()) / float64(m.Count)
					tokensPerSec = float64(m.Count) / (float64(m.Duration.Nanoseconds()) + 1e-12) * 1e9
				}
				row[2], row[3], row[4] = strconv.Itoa(m.Count), fmt.Sprintf("%.2f", nsPerToken), fmt.Sprintf("%.2f", tokensPerSec)
			}
			if err := w.Write(append(row, metadata...)); err != nil {
				return err
			}
			written = true
		}
	}
	if !written {
		step := "attempt"
		if s.Err != nil {
			step = status
		}
		if err := w.Write(append([]string{model, step, "", "", "", ""}, metadata...)); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

func validateChatSample(s chatSample, elapsed time.Duration) error {
	latency := s.Finished.Sub(s.Started)
	if latency <= 0 || (elapsed > 0 && latency > elapsed) {
		return errors.New("invalid attempt latency")
	}
	if s.TTFT < 0 || s.TTFT > latency {
		return errors.New("invalid time to first token")
	}
	if s.PromptTokens < 0 || s.OutputTokens < 0 || (s.CachedPromptTokens != nil && (*s.CachedPromptTokens < 0 || *s.CachedPromptTokens > s.PromptTokens)) {
		return errors.New("invalid token counts")
	}
	for _, m := range s.Metrics {
		if m.Count < 0 || m.Duration < 0 || (m.CachedPromptCount != nil && *m.CachedPromptCount < 0) {
			return fmt.Errorf("invalid %s metrics", m.Step)
		}
		if isRateStep(m.Step) && m.Count > 0 && m.Duration == 0 {
			return fmt.Errorf("invalid %s duration for positive token count", m.Step)
		}
	}
	return nil
}

// nearestRankMS returns the p quantile of sorted, non-empty durations in
// milliseconds, by nearest rank.
func nearestRankMS(sorted []time.Duration, p float64) float64 {
	return float64(sorted[int(math.Ceil(p*float64(len(sorted))))-1]) / float64(time.Millisecond)
}

func chatPercentiles(durations []time.Duration) (p50, p95 *float64) {
	if len(durations) == 0 {
		return nil, nil
	}
	slices.Sort(durations)
	median, tail := nearestRankMS(durations, .5), nearestRankMS(durations, .95)
	return &median, &tail
}
