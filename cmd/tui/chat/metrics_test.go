package chat

import (
	"strings"
	"testing"
	"time"

	coreagent "github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func cachedTokens(v int) *int { return &v }

func TestTurnMetricsStatus(t *testing.T) {
	cases := []struct {
		name    string
		metrics *api.Metrics
		want    string
	}{
		{
			name: "in out and cache hit",
			metrics: &api.Metrics{
				PromptEvalCount:       68,
				EvalCount:             11,
				PromptEvalCachedCount: cachedTokens(40),
			},
			want: "68 in · 11 out · 59% cached",
		},
		{
			name: "no cache hit yet",
			metrics: &api.Metrics{
				PromptEvalCount:       68,
				EvalCount:             11,
				PromptEvalCachedCount: cachedTokens(0),
			},
			want: "68 in · 11 out · 0% cached",
		},
		{
			name: "cache hit not reported",
			metrics: &api.Metrics{
				PromptEvalCount: 68,
				EvalCount:       11,
			},
			want: "68 in · 11 out",
		},
		{
			name:    "slow generation with output only",
			metrics: &api.Metrics{EvalCount: 1, EvalDuration: 4 * time.Second},
			want:    "1 out · 0.25 tok/s",
		},
		{
			name:    "invalid cache and duration are omitted",
			metrics: &api.Metrics{PromptEvalCount: 68, EvalCount: 11, EvalDuration: -time.Second, PromptEvalCachedCount: cachedTokens(69)},
			want:    "68 in · 11 out",
		},
		{
			name:    "no usage reported",
			metrics: &api.Metrics{TotalDuration: 10_000_000},
			want:    "",
		},
		{
			name:    "no metrics at all",
			metrics: nil,
			want:    "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := transcript{lastTurnMetrics: tc.metrics}
			if got := m.turnMetricsStatus(120); got != tc.want {
				t.Fatalf("turnMetricsStatus = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestFooterMetricsFitWithoutDisplacingStatusOrHint(t *testing.T) {
	state := State{SessionState: SessionState{Model: "writer", Context: 8192}}
	transcript := transcript{lastTurnMetrics: &api.Metrics{
		PromptEvalCount:       2921,
		EvalCount:             103,
		EvalDuration:          2450 * time.Millisecond,
		PromptEvalCachedCount: cachedTokens(2892),
	}}
	for _, tc := range []struct {
		width int
		want  string
	}{
		{100, "2,921 in · 103 out · 99% cached · 42 tok/s"},
		{70, "2,921 in · 103 out · 42 tok/s"},
		{60, "2,921 in · 42 tok/s"},
		{49, "42 tok/s"},
		{40, ""},
	} {
		line := stripChatANSI(newLayout(tc.width, 24).footer(state, &transcript, false, false))
		left, ok := strings.CutSuffix(line, "/ for commands")
		if !ok {
			t.Fatalf("width %d lost command hint: %q", tc.width, line)
		}
		want := "writer  ·  0% of 8K"
		if tc.want != "" {
			want += "  ·  " + tc.want
		}
		if got := strings.TrimSpace(left); got != want {
			t.Errorf("width %d footer = %q, want %q", tc.width, got, want)
		}
	}
}

func TestApplyAgentEventMetricsFeedsStatusLine(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(120, 24)}
	m.Update(coreagent.Event{Payload: &coreagent.MetricsEvent{Metrics: &api.Metrics{
		PromptEvalCount:       68,
		EvalCount:             11,
		PromptEvalCachedCount: cachedTokens(40),
	}}})
	if m.transcript.lastTurnMetrics == nil || m.transcript.lastTurnMetrics.PromptEvalCount != 68 {
		t.Fatalf("lastTurnMetrics = %#v", m.transcript.lastTurnMetrics)
	}

	line := strings.TrimSpace(stripChatANSI(m.View()))
	if !strings.Contains(line, "68 in · 11 out · 59% cached") {
		t.Fatalf("status line without model = %q, want metrics segment", line)
	}

	m.Update(coreagent.Event{Payload: &coreagent.MetricsEvent{}})
	if m.transcript.lastTurnMetrics == nil {
		t.Fatal("nil metrics event clobbered last known usage")
	}

	m.Update(coreagent.Event{Payload: &coreagent.MetricsEvent{Metrics: &api.Metrics{
		EvalCount:     24,
		EvalDuration:  2 * time.Second,
		TotalDuration: 12 * time.Second,
	}}})
	if line := stripChatANSI(m.View()); !strings.Contains(line, "24 out · 12 tok/s") || strings.Contains(line, "59% cached") {
		t.Fatalf("status line after second generation = %q, want latest metrics", line)
	}
}

func TestApplyAgentEventMetricsClearsOnNewChat(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(120, 24)}
	m.Update(coreagent.Event{Payload: &coreagent.MetricsEvent{Metrics: &api.Metrics{
		PromptEvalCount: 68,
		EvalCount:       11,
	}}})

	m.Update(doneMsg{reply: Reply{Result: Result{Action: Clear{}}}})
	if m.transcript.lastTurnMetrics != nil {
		t.Fatalf("metrics survived /new: %#v", m.transcript.lastTurnMetrics)
	}
	if line := stripChatANSI(m.View()); strings.Contains(line, "68 in") {
		t.Fatalf("status line still shows metrics after /new: %q", line)
	}
}
