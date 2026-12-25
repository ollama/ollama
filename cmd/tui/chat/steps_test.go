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
	m := chatModel{layout: newLayout(80, 24), state: State{Preferences: Preferences{WordWrap: true, HideThinking: true}}, turn: testTurn(t)}
	m.turn.elapsed = 5 * time.Second
	m.transcript.tally = tally{up: 1200, down: 30}
	const count = "Thinking 5s  ↑ 1,200  ↓ 30 tokens"
	m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "Hm."}})
	waiting := ansi.Strip(m.View())
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "Hello"}})
	talking := ansi.Strip(m.View())
	m.transcript.live.heard = time.Now().Add(-2 * time.Second)
	quiet := ansi.Strip(m.View())
	if !strings.Contains(waiting, count) || strings.Contains(talking, "tokens") || !strings.Contains(quiet, count) {
		t.Fatalf("count should show only while waiting:\n%s\n%s\n%s", waiting, talking, quiet)
	}
	if rows := strings.Count(waiting, "\n"); strings.Count(talking, "\n") != rows || strings.Count(quiet, "\n") != rows {
		t.Fatalf("the prompt moved:\n%s\n%s\n%s", waiting, talking, quiet)
	}
}

func TestCountsTakeTurns(t *testing.T) {
	c := tally{reading: 1000}
	for _, step := range []func(){
		func() {},
		func() { c.runes = 400 },
		func() { c.settle(&api.Metrics{PromptEvalCount: 1200, EvalCount: 150}, 0) },
		func() { c.reading = 500 },
	} {
		step()
		for range 100 {
			before := c
			if c.roll(); c.up < before.up || c.down < before.down || c.up > before.up && c.down > before.down {
				t.Fatalf("one count at a time, never down: %+v then %+v", before, c)
			}
		}
	}
	if c.up != 1700 || c.down != 150 {
		t.Fatalf("got ↑ %d ↓ %d", c.up, c.down)
	}
}
