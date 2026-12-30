//go:build windows || darwin

package ui

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestStatsKeepsExactDurationsAndLegacyFields(t *testing.T) {
	cached := 2
	s := &Stats{}
	s.add(&api.Metrics{
		PromptEvalCount:       10,
		PromptEvalCachedCount: &cached,
		PromptEvalDuration:    1500 * time.Microsecond,
		EvalCount:             7,
		EvalDuration:          2 * time.Second,
		LoadDuration:          3 * time.Second,
		TotalDuration:         5 * time.Second,
	}, 180*time.Millisecond)
	s.add(&api.Metrics{
		PromptEvalCount:    5,
		PromptEvalDuration: 2500 * time.Microsecond,
		EvalCount:          3,
		EvalDuration:       time.Second,
		LoadDuration:       time.Second,
		TotalDuration:      2 * time.Second,
	}, 999*time.Millisecond)

	if s.Requests != 2 || s.Prompt != 15 || s.Cached != 2 || s.Reply != 10 {
		t.Fatalf("counts = %+v", s)
	}
	if s.PromptDuration != 4*time.Millisecond || s.ReplyDuration != 3*time.Second {
		t.Fatalf("exact durations = prompt %v, reply %v",
			s.PromptDuration, s.ReplyDuration)
	}
	if s.PromptTime != 3 || s.ReplyTime != 3000 || s.Load != 4000 || s.Total != 7000 {
		t.Fatalf("legacy milliseconds = prompt %d, reply %d, load %d, total %d",
			s.PromptTime, s.ReplyTime, s.Load, s.Total)
	}
	if s.FirstToken != 180*time.Millisecond {
		t.Fatalf("first token = %v, want first model round's 180ms", s.FirstToken)
	}

	var old ending
	if err := json.Unmarshal([]byte(`{"requests":2,"prompt":10,"cached":2,"reply":5,"load":40,"promptTime":15,"replyTime":80,"total":150}`), &old); err != nil {
		t.Fatal(err)
	}
	if old.Stats == nil || old.Requests != 2 || old.Reply != 5 || old.Load != 40 ||
		old.PromptTime != 15 || old.ReplyTime != 80 || old.Total != 150 || old.FirstToken != 0 {
		t.Fatalf("old stats = %+v", old.Stats)
	}
}
