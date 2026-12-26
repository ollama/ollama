package chat

import (
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestReviewFollowsOnlyReviewedCalls(t *testing.T) {
	m := chatModel{layout: newLayout(85, 30), turn: testTurn(t)}
	emit := func(payload agent.EventPayload) { m.Update(agent.Event{Payload: payload}) }
	emit(&agent.ToolCallDetected{ToolCalls: []api.ToolCall{
		{ID: "read", Function: api.ToolCallFunction{Name: "read"}},
		{ID: "test", Function: api.ToolCallFunction{Name: "bash"}},
	}})
	review := &agent.ReviewDecision{Model: "grader:cloud", Risk: "low", Outcome: "allow", Rationale: "Requested test.\x1b[2J"}
	emit(&agent.ApprovalReviewed{Review: review, ToolCallIDs: []string{"test"}})
	emit(&agent.ToolFinished{ToolCallID: "read", ToolName: "read", ToolStatus: agent.ToolStatusDone, Content: "file contents"})
	emit(&agent.ToolFinished{ToolCallID: "test", ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: map[string]any{"command": "go test"}, Content: "test passed"})
	m.Update(doneMsg{})
	if strings.Contains(m.shown(), "Requested test.") {
		t.Fatal("quiet chat showed the review")
	}
	m.transcript.show.output = true
	before, after, ok := strings.Cut(m.shown(), "go test")
	if !ok || strings.Contains(before, "Requested test.") || strings.Count(after, "Requested test.") != 1 ||
		!strings.Contains(after, "Auto review allowed (low risk) · grader:cloud") || strings.Contains(after, "\x1b[2J") {
		t.Fatalf("review missing, unsafe, or attributed to the wrong call: %q", before+"go test"+after)
	}
}

func TestManualDecisionShownAfterReview(t *testing.T) {
	m := chatModel{layout: newLayout(88, 20), turn: testTurn(t)}
	review := &agent.ReviewDecision{Model: "grader", Risk: "medium", Outcome: "deny", Rationale: "Would overwrite the config."}
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.DeniedReview = review
	msg.req.AddToolCall("a", "write", "config", map[string]any{"path": "config"})
	m.Update(agent.Event{Payload: &agent.ToolCallDetected{ToolCalls: []api.ToolCall{{ID: "a", Function: api.ToolCallFunction{Name: "write"}}}}})
	m.askNow(msg)
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("2")})
	m.Update(agent.Event{Payload: &agent.ApprovalReviewed{Review: review, ToolCallIDs: []string{"a"}}})
	m.Update(agent.Event{Payload: &agent.ToolFinished{
		ToolCallID: "a", ToolName: "write", ToolStatus: agent.ToolStatusDone, Args: map[string]any{"path": "config", "content": "new config"},
	}})
	m.Update(doneMsg{})
	m.transcript.show.output = true
	view := m.shown()
	for _, want := range []string{"Auto review denied (medium risk) · grader", review.Rationale, "Approved by you · session", "new config"} {
		if strings.Count(view, want) != 1 {
			t.Fatalf("expected %q once in %s", want, view)
		}
	}
}

func TestApprovalPagesPreserveCommandAndExtraArguments(t *testing.T) {
	m := chatModel{layout: newLayout(29, 12), turn: testTurn(t)}
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	command := "printf '" + strings.Repeat("abc  def ", 20) + "END'"
	msg.req.AddToolCall("shell", "bash", "scope", map[string]any{"command": command, "timeout": 45})
	m.askNow(msg)
	view := func() string {
		text := stripChatANSI(m.View())
		for _, row := range strings.Split(text, "\n") {
			if lipgloss.Width(row) > m.layout.width {
				t.Fatalf("clipped approval row %q", row)
			}
		}
		return text
	}
	if first := view(); !strings.Contains(first, "printf") || !strings.Contains(first, "pgup/pgdn") {
		t.Fatal(first)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnd})
	if last := view(); !strings.Contains(last, "END'") || !strings.Contains(last, "timeout 45") || !strings.Contains(last, "▸ 1. Yes") {
		t.Fatal(last)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyHome})
	if !strings.Contains(view(), "printf") || len(msg.answer) != 0 {
		t.Fatal("navigation should return to the beginning without approving")
	}
}

func TestStepsFold(t *testing.T) {
	step := func(command string, status agent.ToolStatus) chatEntry {
		return newChatEntry(chatEntry{role: "tool", detail: "bash", status: status, args: map[string]any{"command": command}, content: "output of " + command})
	}
	read := newChatEntry(chatEntry{role: "tool", detail: "read", status: agent.ToolStatusDone, args: map[string]any{"path": "src/config.ts"}})
	rows := func(live, open bool, steps ...chatEntry) string {
		return stripChatANSI(strings.Join(groupRows(steps, 80, showing{output: open}, live), "\n"))
	}
	few := []chatEntry{read, step("ls", agent.ToolStatusDone), step("make", agent.ToolStatusFailed)}
	if got := rows(false, false, few...); strings.Count(got, "\n") != 2 || !strings.Contains(got, "make failed") {
		t.Errorf("three steps = %q", got)
	}
	many := append(few, step("pwd", agent.ToolStatusDone))
	if got := rows(false, false, many...); got != "Read config.ts, ran 3 commands, 1 failed" {
		t.Errorf("four steps = %q", got)
	}
	if got := rows(true, false, many...); strings.Count(got, "\n") != 3 || !strings.Contains(got, "pwd") {
		t.Errorf("four steps while working = %q", got)
	}
	if got := rows(false, true, many...); strings.Count(got, "output of ") != 3 {
		t.Errorf("four steps opened = %q", got)
	}
}

func TestCountGivesWayToWords(t *testing.T) {
	m := chatModel{layout: newLayout(80, 30), state: State{Preferences: Preferences{WordWrap: true, HideThinking: true}}, turn: testTurn(t)}
	m.transcript.size = m.layout
	m.turn.elapsed = 5 * time.Second
	m.transcript.tally = tally{down: 1200}
	emit := func(p agent.EventPayload) { m.Update(agent.Event{Payload: p}) }
	prompt := 0
	see := func(when string, counts bool) {
		t.Helper()
		view := ansi.Strip(m.View())
		if strings.Contains(view, "Thinking 5s  ↓ 1,200 tokens") != counts {
			t.Fatalf("%s: count shown is not %v:\n%s", when, counts, view)
		}
		if at := m.transcript.sent + strings.Count(view, "\n"); at < prompt {
			t.Fatalf("%s: the prompt moved up %d rows:\n%s", when, prompt-at, view)
		} else {
			prompt = at
		}
	}
	m.turn.elapsed = 2 * time.Second
	if view := ansi.Strip(m.View()); !strings.Contains(view, "Thinking\n") {
		t.Fatalf("a short wait should say one word:\n%s", view)
	}
	m.turn.elapsed = 5 * time.Second
	see("waiting", true)
	for _, id := range []string{"a", "b", "c", "d"} {
		args := map[string]any{"command": "go test ./" + id}
		emit(&agent.ToolStarted{ToolCallID: id, ToolName: "bash", Args: args})
		see("running", true)
		emit(&agent.ToolFinished{ToolCallID: id, ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: args})
		see("ran", true)
	}
	emit(&agent.ToolStarted{ToolName: "bash", Args: map[string]any{"command": "make"}})
	m.transcript.live.running.started = time.Now().Add(-time.Second)
	m.Update(turnTick{m.turn, m.turn.started.Add(5 * time.Second)})
	see("a long command", false)
	emit(&agent.ToolFinished{ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: map[string]any{"command": "make"}})
	see("before it goes on", false)
	m.Update(api.ChatRequest{})
	see("waiting again", true)
	emit(&agent.MessageDelta{Content: "Hello"})
	see("words", false)
	m.transcript.live.heard = time.Now().Add(-2 * time.Second)
	see("a pause", true)
	emit(&agent.MessageDelta{Content: " again"})
	see("more words", false)
}

func TestCountOnlyGrows(t *testing.T) {
	m := chatModel{turn: testTurn(t)}
	c := &m.transcript.tally
	asked := func(model string, tokens int, ago time.Duration) {
		c.ask(model, tokens)
		c.asked = time.Now().Add(-ago)
	}
	for _, step := range []struct {
		do   func()
		want string
	}{
		{func() { asked("a", 900, 2*time.Second) }, "  ↑ 900 tokens"},
		{func() { c.runes = 400 }, "  ↓ 1,000 tokens"},
		{func() { // fewer than it looked, and read at 500 tokens a second
			c.settle(&api.Metrics{PromptEvalCount: 900, PromptEvalDuration: 1800 * time.Millisecond, EvalCount: 80})
		}, "  ↓ 1,000 tokens"},
		{func() { asked("a", 9000, time.Second/2); c.runes = 480 }, "  ↓ 1,100 tokens"}, // a quick read goes unseen
		{func() { c.settle(&api.Metrics{EvalCount: 120}); asked("a", 1000, 10*time.Second) }, "  ↑ 2,100 tokens"},
		{func() { c.start(); asked("b", 10, time.Minute) }, "  ↑ 10 tokens"},
	} {
		step.do()
		for range 400 {
			before := c.up + c.down
			if c.roll(); c.up+c.down < before {
				t.Fatalf("dropped from %d to %d", before, c.up+c.down)
			}
		}
		if got := m.tokens(); got != step.want {
			t.Fatalf("got %q, want %q", got, step.want)
		}
	}
	if c.tokensPerSec != 0 {
		t.Fatal("kept another model's speed")
	}
	c.tokensPerSec = 500
	asked("b", 9000, 3*time.Second)
	if c.roll(); c.up < 1000 || c.up > 1100 {
		t.Fatalf("read %d tokens in 2 seconds in sight, want 500 a second", c.up)
	}
}
