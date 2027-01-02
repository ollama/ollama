package agent

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestPromptBudgetZeroValueDisablesSizing(t *testing.T) {
	var b PromptBudget
	if b.ContextWindow() != 0 || b.Threshold() != 0 {
		t.Fatalf("zero-value budget = (%d,%d), want (0,0)", b.ContextWindow(), b.Threshold())
	}
	msg := b.FitToolResult("bash", "c1", "hello", 0, CeilingThreshold)
	if msg.Content != "hello" || msg.Role != "tool" || msg.ToolName != "bash" || msg.ToolCallID != "c1" {
		t.Fatalf("FitToolResult = %+v, want unchanged short tool message", msg)
	}
}

func TestPromptBudgetRuneCapAppliesWithoutCeiling(t *testing.T) {
	var b PromptBudget
	large := strings.Repeat("x", maxToolResultRunes+10_000)
	msg := b.FitToolResult("bash", "c1", large, 0, CeilingThreshold)
	if !strings.Contains(msg.Content, "tool output truncated") {
		t.Fatalf("expected rune-cap truncation marker, got len=%d", len([]rune(msg.Content)))
	}
	if len([]rune(msg.Content)) >= len(large) {
		t.Fatalf("rune-cap did not shorten content: got %d runes", len([]rune(msg.Content)))
	}
}

func TestNewPromptBudgetComputesThreshold(t *testing.T) {
	b := NewPromptBudget(10_000, 0.5, "", nil, "")
	if b.ContextWindow() != 10_000 {
		t.Fatalf("ContextWindow = %d, want 10000", b.ContextWindow())
	}
	if b.Threshold() != 5_000 {
		t.Fatalf("Threshold = %d, want 5000", b.Threshold())
	}
}

func TestNewPromptBudgetZeroWindowYieldsZeroBudget(t *testing.T) {
	b := NewPromptBudget(0, 0.8, "", nil, "")
	if b.ContextWindow() != 0 || b.Threshold() != 0 {
		t.Fatalf("NewPromptBudget(0,...) = (%d,%d), want (0,0)", b.ContextWindow(), b.Threshold())
	}
}

func TestFitToolResultFitsUnchanged(t *testing.T) {
	b := NewPromptBudget(10_000, 0.5, "", nil, "")
	msg := b.FitToolResult("bash", "c1", "hello world", 0, CeilingThreshold)
	if msg.Content != "hello world" {
		t.Fatalf("expected unchanged content, got %q", msg.Content)
	}
}

func TestFitToolResultCeilingSelection(t *testing.T) {
	b := NewPromptBudget(10_000, 0.5, "", nil, "")
	const baseTokens = 4000
	large := strings.Repeat("x", maxToolResultRunes+5_000)

	thresholdMsg := b.FitToolResult("bash", "c1", large, baseTokens, CeilingThreshold)
	windowMsg := b.FitToolResult("bash", "c1", large, baseTokens, CeilingContextWindow)
	if kept := strings.Count(thresholdMsg.Content, "x"); kept != b.previewLimit("bash", "c1", baseTokens) {
		t.Fatalf("tool preview budget disagrees with the %d characters kept", kept)
	}

	if !strings.Contains(thresholdMsg.Content, "tool output truncated") {
		t.Fatalf("CeilingThreshold should truncate oversized output, got len=%d", len([]rune(thresholdMsg.Content)))
	}
	if !strings.Contains(windowMsg.Content, "tool output truncated") {
		t.Fatalf("CeilingContextWindow should truncate oversized output, got len=%d", len([]rune(windowMsg.Content)))
	}
	thresholdRunes := len([]rune(thresholdMsg.Content))
	windowRunes := len([]rune(windowMsg.Content))
	if thresholdRunes >= windowRunes {
		t.Fatalf("CeilingThreshold (%d runes) should be smaller than CeilingContextWindow (%d runes)", thresholdRunes, windowRunes)
	}
}

func TestFitToolResultFullOmissionWhenBudgetExhausted(t *testing.T) {
	b := NewPromptBudget(100, 0.8, "", nil, "")
	large := strings.Repeat("x", 50_000)
	// Leave too little room for even the truncation marker.
	msg := b.FitToolResult("bash", "c1", large, 78, CeilingThreshold)
	if !strings.HasPrefix(msg.Content, toolOutputFullOmissionPrefix) {
		t.Fatalf("expected full-omission marker, got %q", msg.Content)
	}
}

func TestPromptBudgetEstimateNonZero(t *testing.T) {
	b := NewPromptBudget(10_000, 0.5, "you are helpful", nil, "")
	n := b.Estimate([]api.Message{{Role: "user", Content: "hello there"}})
	if n <= 0 {
		t.Fatalf("Estimate = %d, want > 0", n)
	}
}

func TestPromptBudgetEstimateBindsShape(t *testing.T) {
	messages := []api.Message{{Role: "user", Content: "hello there"}}
	without := NewPromptBudget(10_000, 0.5, "", nil, "").Estimate(messages)
	with := NewPromptBudget(10_000, 0.5, strings.Repeat("you are helpful ", 100), nil, "").Estimate(messages)
	if with <= without {
		t.Fatalf("bound system prompt should raise estimate: with=%d without=%d", with, without)
	}
}

func TestFitToolResultCountsEscapedContent(t *testing.T) {
	budget := NewPromptBudget(4096, 0.8, "", nil, "")
	history := []api.Message{{Role: "user", Content: strings.Repeat("x", 8800)}}
	base := budget.Estimate(history)
	for _, tt := range []struct {
		name, text string
		ceiling    BudgetCeiling
		limit      int
		unchanged  bool
	}{
		{"plain", strings.Repeat("x", 2800), CeilingThreshold, budget.Threshold(), true},
		{"short JSON", "[\"a\", \"b\"]", CeilingThreshold, budget.Threshold(), true},
		{"unicode", strings.Repeat("图", 2800), CeilingThreshold, budget.Threshold(), true},
		{"quotes", strings.Repeat("\"a\"", 900), CeilingThreshold, budget.Threshold(), false},
		{"HTML after compaction", strings.Repeat("<i>", 900), CeilingContextWindow, budget.ContextWindow(), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			msg := budget.FitToolResult("read", "c1", tt.text, base, tt.ceiling)
			if got := budget.Estimate(append(history, msg)); got >= tt.limit {
				t.Fatalf("estimated %d tokens with tool result, want below %d", got, tt.limit)
			}
			if (msg.Content == tt.text) != tt.unchanged || toolOutputFullyOmitted(msg.Content) {
				t.Fatalf("kept %d of %d bytes, want unchanged=%t and a nonempty preview", len(msg.Content), len(tt.text), tt.unchanged)
			}
		})
	}
}

func TestToolBatchCountsEscapedEarlierResults(t *testing.T) {
	budget := NewPromptBudget(4096, 0.8, "", nil, "")
	history := []api.Message{{Role: "user", Content: strings.Repeat("x", 7800)}}
	first, second := strings.Repeat("<i>", 280), strings.Repeat("y", 2600)
	batch := (&Session{}).newToolBatch("run", RunOptions{}, budget, history)
	for _, result := range []struct{ id, text string }{{"a", first}, {"b", second}} {
		plan := toolCallPlan{toolName: "read", call: api.ToolCall{ID: result.id}}
		if err := batch.settle(t.Context(), plan, toolDone(ToolResult{Content: result.text})); err != nil {
			t.Fatal(err)
		}
	}
	msgs := batch.result.messages
	if got := budget.Estimate(append(history, msgs...)); got >= budget.Threshold() {
		t.Fatalf("estimated %d tokens after two results, want below %d", got, budget.Threshold())
	}
	if msgs[0].Content != first || msgs[1].Content == second || toolOutputFullyOmitted(msgs[1].Content) {
		t.Fatal("want the full first result and a partial second result")
	}
}

func TestFitToolResultNearCeiling(t *testing.T) {
	budget := NewPromptBudget(4096, 0.8, "", nil, "")
	text := strings.Repeat("x", 400)
	history := []api.Message{{Role: "user", Content: "question"}}
	full := api.Message{Role: "tool", ToolName: "read", ToolCallID: "c1", Content: text}
	needed := budget.Estimate(append(history, full))
	for _, spare := range []int{0, 1} {
		history[0].Content = "question" + strings.Repeat("x", 4*(budget.Threshold()-needed-spare))
		msg := budget.FitToolResult("read", "c1", text, budget.Estimate(history), CeilingThreshold)
		if got := budget.Estimate(append(history, msg)); got >= budget.Threshold() {
			t.Fatalf("estimated %d with %d spare tokens, want below %d", got, spare, budget.Threshold())
		}
		if (msg.Content == text) != (spare > 0) {
			t.Fatalf("kept %d bytes with %d spare tokens", len(msg.Content), spare)
		}
	}
}

func TestRefitToolBatchCountsEscapedEarlierResults(t *testing.T) {
	budget := NewPromptBudget(4096, 0.8, "", nil, "")
	first, second := strings.Repeat("<i>", 1000), strings.Repeat("y", 3200)
	tools := []api.Message{
		{Role: "tool", ToolName: "read", ToolCallID: "a", Content: first},
		{Role: "tool", ToolName: "read", ToolCallID: "b", Content: toolOutputFullOmissionPrefix},
	}
	overflow := []toolOutputOverflow{{toolCallID: "b", content: second}}
	s := Session{Compactor: &recordingCompactor{}}
	msgs, compacted, _, err := s.compactForToolOutputOverflow(t.Context(), "run", RunOptions{}, budget, tools, api.ChatResponse{}, api.Message{}, tools, overflow, false)
	if err != nil || !compacted {
		t.Fatalf("expected a successful refit after compaction, got compacted=%t, err=%v", compacted, err)
	}
	if len(msgs) < 2 || msgs[len(msgs)-2].Content != first || !strings.Contains(msgs[len(msgs)-1].Content, "tool output truncated: showing first") {
		t.Fatal("want the full first result and a partial second result after compaction")
	}
}

func TestFitToolResultCountsSanitizedPreview(t *testing.T) {
	history := []api.Message{{Role: "user", Content: "z"}}
	text := strings.Repeat("a", maxToolResultRunes+1)
	capped := toolMessage("read", "bb", text)
	// The marker makes the capped preview long enough to be sanitized again.
	window := (PromptBudget{}).Estimate(append(history, capped))
	budget := NewPromptBudget(window, 1, "", nil, "")
	msg := budget.FitToolResult("read", "bb", text, budget.Estimate(history), CeilingThreshold)
	if got := budget.Estimate(append(history, msg)); got >= window {
		t.Fatalf("estimated %d after sanitizing the preview, want below %d", got, window)
	}
}
