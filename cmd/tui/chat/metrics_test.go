package chat

import (
	"strings"
	"testing"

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
			want: "in 68  out 11  ch 59%",
		},
		{
			name: "no cache hit yet",
			metrics: &api.Metrics{
				PromptEvalCount:       68,
				EvalCount:             11,
				PromptEvalCachedCount: cachedTokens(0),
			},
			want: "in 68  out 11  ch 0%",
		},
		{
			name: "cache hit not reported",
			metrics: &api.Metrics{
				PromptEvalCount: 68,
				EvalCount:       11,
			},
			want: "in 68  out 11",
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
			if got := m.turnMetricsStatus(); got != tc.want {
				t.Fatalf("turnMetricsStatus = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestTurnMetricsStatusClampsAndCompacts(t *testing.T) {
	m := transcript{lastTurnMetrics: &api.Metrics{
		PromptEvalCount:       20480,
		EvalCount:             1,
		PromptEvalCachedCount: cachedTokens(20480),
	}}
	if got := m.turnMetricsStatus(); got != "in 20k  out 1  ch 100%" {
		t.Fatalf("turnMetricsStatus = %q", got)
	}

	m.lastTurnMetrics.PromptEvalCount = 100
	*m.lastTurnMetrics.PromptEvalCachedCount = 120
	if got := m.turnMetricsStatus(); got != "in 100  out 1  ch 100%" {
		t.Fatalf("over-reporting cache clamp = %q, want clamped 100%%", got)
	}
}

func TestApplyAgentEventMetricsFeedsStatusLine(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(120, 24)}
	m.Update(coreagent.Event{
		Type: coreagent.EventMetrics,
		Metrics: &api.Metrics{
			PromptEvalCount:       68,
			EvalCount:             11,
			PromptEvalCachedCount: cachedTokens(40),
		},
	})
	if m.transcript.lastTurnMetrics == nil || m.transcript.lastTurnMetrics.PromptEvalCount != 68 {
		t.Fatalf("lastTurnMetrics = %#v", m.transcript.lastTurnMetrics)
	}

	line := strings.TrimSpace(stripChatANSI(m.View()))
	if !strings.Contains(line, "in 68  out 11  ch 59%") {
		t.Fatalf("status line without model = %q, want metrics segment", line)
	}

	// A nil-metrics event must not clobber the last known usage.
	m.Update(coreagent.Event{Type: coreagent.EventMetrics})
	if m.transcript.lastTurnMetrics == nil {
		t.Fatal("nil metrics event clobbered last known usage")
	}
}

func TestApplyAgentEventMetricsClearsOnNewChat(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(120, 24)}
	m.Update(coreagent.Event{
		Type: coreagent.EventMetrics,
		Metrics: &api.Metrics{
			PromptEvalCount: 68,
			EvalCount:       11,
		},
	})

	m.Update(doneMsg{reply: Reply{Clear: true}})
	if m.transcript.lastTurnMetrics != nil {
		t.Fatalf("metrics survived /new: %#v", m.transcript.lastTurnMetrics)
	}
	if line := stripChatANSI(m.View()); strings.Contains(line, "in ") {
		t.Fatalf("status line still shows metrics after /new: %q", line)
	}
}
