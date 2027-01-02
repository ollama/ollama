package agent

import (
	"context"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/api"
)

type scriptedClient struct {
	steps    []scriptedStep
	requests []*api.ChatRequest
}

type scriptedStep struct {
	responses []api.ChatResponse
	delay     time.Duration
	err       error
}

func (c *scriptedClient) Chat(_ context.Context, req *api.ChatRequest, fn api.ChatResponseFunc) error {
	c.requests = append(c.requests, req)
	if len(c.requests) > len(c.steps) {
		return nil
	}
	step := c.steps[len(c.requests)-1]
	for _, response := range step.responses {
		time.Sleep(step.delay)
		if err := fn(response); err != nil {
			return err
		}
	}
	return step.err
}

func noRetryDelays(t *testing.T) {
	t.Helper()
	saved := modelRetryDelays
	modelRetryDelays = []time.Duration{0, 0, 0}
	t.Cleanup(func() { modelRetryDelays = saved })
}

func runScripted(t *testing.T, steps ...scriptedStep) (*RunResult, *scriptedClient, *recordingEventSink, error) {
	t.Helper()
	client := &scriptedClient{steps: steps}
	sink := &recordingEventSink{}
	session := &Session{Client: client, EventSinks: []EventSink{sink}}
	result, err := session.Run(context.Background(), RunOptions{
		Model:       "m",
		NewMessages: []api.Message{{Role: "user", Content: "hi"}},
	})
	return result, client, sink, err
}

func countEvents(events []Event, kind EventType) int {
	n := 0
	for _, ev := range events {
		if ev.Type() == kind {
			n++
		}
	}
	return n
}

var okStep = scriptedStep{responses: []api.ChatResponse{{Message: api.Message{Role: "assistant", Content: "ok"}, Done: true}}}

func TestRunRetriesTransientModelErrorWithoutHistory(t *testing.T) {
	noRetryDelays(t)
	result, client, sink, err := runScripted(t,
		scriptedStep{err: api.StatusError{StatusCode: 503, ErrorMessage: "overloaded"}},
		okStep,
	)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if len(client.requests) != 2 {
		t.Fatalf("requests = %d, want 2", len(client.requests))
	}
	if len(client.requests[1].Messages) != len(client.requests[0].Messages) {
		t.Fatal("a transient retry must resend the same request, not add messages")
	}
	if got := countEvents(sink.events, EventModelRetry); got != 1 {
		t.Fatalf("model_retry events = %d, want 1", got)
	}
	if n := len(result.Messages); n != 2 {
		t.Fatalf("history = %d messages, want prompt + answer", n)
	}
}

func TestRunGivesUpAfterRetryBudget(t *testing.T) {
	noRetryDelays(t)
	fail := scriptedStep{err: api.StatusError{StatusCode: 429, ErrorMessage: "rate limited"}}
	_, client, sink, err := runScripted(t, fail, fail, fail, fail, okStep)
	if err == nil || !strings.Contains(err.Error(), "rate limited") {
		t.Fatalf("Run err = %v, want the rate limit error", err)
	}
	if len(client.requests) != len(modelRetryDelays)+1 {
		t.Fatalf("requests = %d, want %d", len(client.requests), len(modelRetryDelays)+1)
	}
	if got := countEvents(sink.events, EventModelRetry); got != len(modelRetryDelays) {
		t.Fatalf("model_retry events = %d, want %d", got, len(modelRetryDelays))
	}
}

func TestRunDoesNotRetryAfterPartialOutput(t *testing.T) {
	noRetryDelays(t)
	_, client, _, err := runScripted(t,
		scriptedStep{
			responses: []api.ChatResponse{{Message: api.Message{Role: "assistant", Content: "partial"}}},
			err:       api.StatusError{StatusCode: 502, ErrorMessage: "bad gateway"},
		},
		okStep,
	)
	if err == nil {
		t.Fatal("a failure after streamed output should not be retried")
	}
	if len(client.requests) != 1 {
		t.Fatalf("requests = %d, want 1", len(client.requests))
	}
}

func metricsEvents(events []Event) []*MetricsEvent {
	var out []*MetricsEvent
	for _, event := range events {
		if metrics, ok := event.Payload.(*MetricsEvent); ok {
			out = append(out, metrics)
		}
	}
	return out
}

func TestMetricsReportsFirstTokenOnlyOnFirstModelRound(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		args := api.NewToolCallFunctionArguments()
		args.Set("value", "hello")
		registry := &Registry{}
		registry.Register(staticTool{})
		client := &scriptedClient{steps: []scriptedStep{
			{
				delay: 60 * time.Millisecond,
				responses: []api.ChatResponse{{
					Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
						ID:       "call-1",
						Function: api.ToolCallFunction{Name: "echo_tool", Arguments: args},
					}}},
					Metrics: api.Metrics{EvalCount: 1, EvalDuration: time.Second},
				}},
			},
			{
				delay: 20 * time.Millisecond,
				responses: []api.ChatResponse{{
					Message: api.Message{Role: "assistant", Content: "done"},
					Done:    true,
					Metrics: api.Metrics{EvalCount: 2, EvalDuration: time.Second},
				}},
			},
		}}
		sink := &recordingEventSink{}
		session := &Session{Client: client, EventSinks: []EventSink{sink}, Tools: registry}
		if _, err := session.Run(context.Background(), RunOptions{
			Model:       "m",
			NewMessages: []api.Message{{Role: "user", Content: "use a tool"}},
		}); err != nil {
			t.Fatalf("Run: %v", err)
		}
		metrics := metricsEvents(sink.events)
		if len(metrics) != 2 {
			t.Fatalf("metrics events = %d, want 2", len(metrics))
		}
		if metrics[0].FirstToken != 60*time.Millisecond {
			t.Fatalf("first round time to first token = %v, want 60ms", metrics[0].FirstToken)
		}
		if metrics[1].FirstToken != 0 {
			t.Fatalf("tool loop time to first token = %v, want 0", metrics[1].FirstToken)
		}
	})
}

func TestMetricsKeepsFirstTokenUntilUsageMetrics(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		args := api.NewToolCallFunctionArguments()
		args.Set("value", "hello")
		registry := &Registry{}
		registry.Register(staticTool{})
		client := &scriptedClient{steps: []scriptedStep{
			{
				delay: 60 * time.Millisecond,
				responses: []api.ChatResponse{{
					Message: api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{
						ID:       "call-1",
						Function: api.ToolCallFunction{Name: "echo_tool", Arguments: args},
					}}},
				}},
			},
			{
				delay: 20 * time.Millisecond,
				responses: []api.ChatResponse{{
					Message: api.Message{Role: "assistant", Content: "done"},
					Done:    true,
					Metrics: api.Metrics{EvalCount: 2, EvalDuration: time.Second},
				}},
			},
		}}
		sink := &recordingEventSink{}
		session := &Session{Client: client, EventSinks: []EventSink{sink}, Tools: registry}
		if _, err := session.Run(context.Background(), RunOptions{
			Model:       "m",
			NewMessages: []api.Message{{Role: "user", Content: "use a tool"}},
		}); err != nil {
			t.Fatalf("Run: %v", err)
		}
		metrics := metricsEvents(sink.events)
		if len(metrics) != 1 {
			t.Fatalf("metrics events = %d, want 1", len(metrics))
		}
		if metrics[0].FirstToken != 60*time.Millisecond {
			t.Fatalf("time to first token = %v, want 60ms", metrics[0].FirstToken)
		}
	})
}

func TestMetricsDoesNotKeepFirstTokenFromFailedRetry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		noRetryDelays(t)
		_, client, sink, err := runScripted(t,
			scriptedStep{
				delay:     250 * time.Millisecond,
				responses: []api.ChatResponse{{Message: api.Message{Role: "assistant"}}},
				err:       api.StatusError{StatusCode: 503, ErrorMessage: "overloaded"},
			},
			scriptedStep{
				delay: 5 * time.Millisecond,
				responses: []api.ChatResponse{{
					Message: api.Message{Role: "assistant", Content: "ok"},
				}, {
					Done:    true,
					Metrics: api.Metrics{EvalCount: 1, EvalDuration: time.Second},
				}},
			},
		)
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if len(client.requests) != 2 {
			t.Fatalf("requests = %d, want 2", len(client.requests))
		}
		metrics := metricsEvents(sink.events)
		if len(metrics) != 1 {
			t.Fatalf("metrics events = %d, want 1", len(metrics))
		}
		if metrics[0].FirstToken != 5*time.Millisecond {
			t.Fatalf("retry time to first token = %v, want 5ms", metrics[0].FirstToken)
		}
	})
}

func TestRunDoesNotRetryClientErrors(t *testing.T) {
	noRetryDelays(t)
	_, client, _, err := runScripted(t, scriptedStep{err: api.StatusError{StatusCode: 404, ErrorMessage: "model not found"}}, okStep)
	if err == nil || len(client.requests) != 1 {
		t.Fatalf("404 should fail without retry: err=%v requests=%d", err, len(client.requests))
	}
}

func TestRunNudgesModelOnToolCallParseError(t *testing.T) {
	noRetryDelays(t)
	result, client, sink, err := runScripted(t,
		scriptedStep{err: api.StatusError{StatusCode: 500, ErrorMessage: "error parsing tool call: raw='{bad'"}},
		okStep,
	)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if countEvents(sink.events, EventModelRetry) != 0 {
		t.Fatal("parse errors are corrected by the model, not resent")
	}
	last := client.requests[1].Messages[len(client.requests[1].Messages)-1]
	if last.Role != "user" || !strings.Contains(last.Content, "error parsing tool call") {
		t.Fatalf("second request should carry the correction prompt, got %+v", last)
	}
	if len(result.Messages) != 3 {
		t.Fatalf("history = %d messages, want prompt + correction + answer", len(result.Messages))
	}
}
