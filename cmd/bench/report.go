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

func outputChatHeader(out io.Writer, opts flagOptions) error {
	if *opts.format != "csv" && *opts.format != "benchstat" {
		return fmt.Errorf("unknown output format %q", *opts.format)
	}
	var header bytes.Buffer
	if *opts.format == "csv" && chatConcurrency(opts) > 1 {
		w := csv.NewWriter(&header)
		if err := w.Write([]string{
			"NAME", "STEP", "COUNT", "NS_PER_COUNT", "TOKEN_PER_SEC", "CACHED_PROMPT_COUNT",
			"CONCURRENCY", "REQUEST", "ATTEMPT", "STATUS", "FINISH_REASON", "ERROR",
			"PROMPT_TOKENS", "OUTPUT_TOKENS", "CLIENT_LATENCY_NS", "TTFT_NS",
		}); err != nil {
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
	var formatErr error
	if *opts.format != "csv" && *opts.format != "benchstat" {
		formatErr = fmt.Errorf("unknown output format %q", *opts.format)
		errs = append(errs, formatErr)
	}
	if run.Elapsed <= 0 && len(run.Samples) > 0 {
		errs = append(errs, errors.New("invalid chat run elapsed duration"))
	}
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
		if opts.debug != nil && *opts.debug && s.Text != "" {
			fmt.Fprintf(&messages, "# request=%d attempt=%d\n%s\n", s.Request, s.Attempt, s.Text)
		}
		if s.Err != nil {
			errs = append(errs, s.Err)
			if errors.Is(s.Err, context.DeadlineExceeded) {
				fmt.Fprintf(&messages, "ERROR: Request timed out with model '%s' after %vs (request=%d attempt=%d): %v\n", model, *opts.timeout, s.Request, s.Attempt, s.Err)
			} else {
				fmt.Fprintf(&messages, "ERROR: Couldn't generate with model '%s' (request=%d attempt=%d): %v\n", model, s.Request, s.Attempt, s.Err)
			}
			continue
		}
		summary.SuccessfulAttempts++
		for _, m := range s.Metrics {
			hasPrefill = hasPrefill || strings.HasPrefix(m.Step, "prefill")
		}
		lastSuccess[s.Request] = s
		summary.OutputTokens += s.OutputTokens
		summary.PromptTokens += s.PromptTokens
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
	summary.Complete = runErr == nil && summary.CompletedRequests == summary.ExpectedRequests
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
	if formatErr == nil {
		for _, s := range samples {
			if summary.Concurrency > 1 || s.Err != nil || lastSuccess[s.Request].Attempt == s.Attempt {
				formatErr = errors.Join(formatErr, outputChatAttempt(&rows, model, opts, s))
			}
		}
		if runErr != nil && (summary.UnstartedRequests > 0 || summary.FailedRequests+summary.CanceledRequests == 0) {
			formatErr = errors.Join(formatErr, outputChatRunError(&rows, model, opts, runErr))
		}
	}
	outputErr := writeChatReport(out, rows.Bytes())
	if err := errors.Join(formatErr, outputErr); err != nil {
		summary.Complete = false
		fmt.Fprintf(&messages, "ERROR: Couldn't write chat metrics: %v\n", err)
	}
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
	row := []string{model, "error: " + err.Error(), "", "", "", ""}
	if chatConcurrency(opts) > 1 {
		row[1] = "error"
		row = append(row, strconv.Itoa(chatConcurrency(opts)), "", "", "error", "", err.Error(), "", "", "", "")
	}
	w := csv.NewWriter(out)
	if err := w.Write(row); err != nil {
		return err
	}
	w.Flush()
	return w.Error()
}

func outputChatAttempt(out *bytes.Buffer, model string, opts flagOptions, s chatSample) error {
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
	if !s.Started.IsZero() && !s.Finished.IsZero() && s.Finished.After(s.Started) {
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
	if concurrency == 1 && s.Err == nil {
		OutputMetrics(out, *opts.format, s.Metrics, *opts.verbose)
		return nil
	}
	w := csv.NewWriter(out)
	if concurrency == 1 {
		if err := w.Write([]string{model, fmt.Sprintf("%s request=%d attempt=%d: %s", status, s.Request, s.Attempt, errText), "", "", "", ""}); err != nil {
			return err
		}
	} else {
		metadata := []string{strconv.Itoa(concurrency), strconv.Itoa(s.Request), strconv.Itoa(s.Attempt), status, s.FinishReason, errText, prompt, output, latency, ttft}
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
	}
	w.Flush()
	return w.Error()
}

func validateChatSample(s chatSample, elapsed time.Duration) error {
	latency := s.Finished.Sub(s.Started)
	if s.Started.IsZero() || s.Finished.IsZero() || latency <= 0 || (elapsed > 0 && latency > elapsed) {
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

// chatPercentiles uses nearest ranks, as the decision benchmark does.
func chatPercentiles(durations []time.Duration) (p50, p95 *float64) {
	if len(durations) == 0 {
		return nil, nil
	}
	slices.Sort(durations)
	percentile := func(p float64) *float64 {
		value := float64(durations[int(math.Ceil(p*float64(len(durations))))-1]) / float64(time.Millisecond)
		return &value
	}
	return percentile(.5), percentile(.95)
}
