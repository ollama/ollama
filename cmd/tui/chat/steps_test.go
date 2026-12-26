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
	many := []chatEntry{read, step("ls", agent.ToolStatusDone), step("make", agent.ToolStatusFailed)}
	if got := rows(false, false, many[1]); got != "Ran ls" {
		t.Errorf("one step = %q", got)
	}
	if got := rows(false, false, many...); got != "Read config.ts, ran 2 commands, 1 failed" {
		t.Errorf("steps in a row = %q", got)
	}
	if got := rows(true, false, append(many, step("pwd", agent.ToolStatusRunning))...); got != "Read src/config.ts\nRan ls\nRan make failed\nRunning pwd" {
		t.Errorf("while working = %q", got)
	}
	if got := rows(false, true, many...); strings.Count(got, "output of ") != 2 {
		t.Errorf("opened = %q", got)
	}
}

func TestWaitingIsAStep(t *testing.T) {
	m := chatModel{layout: newLayout(80, 30), state: State{Preferences: Preferences{WordWrap: true, HideThinking: true}}, turn: testTurn(t)}
	m.state.Loaded = true
	live := &m.transcript.live
	emit := func(p agent.EventPayload) { m.Update(agent.Event{Payload: p}) }
	see := func(when, want string) {
		t.Helper()
		view, _, _ := strings.Cut(ansi.Strip(m.View()), ">") // above the prompt
		var rows []string
		for line := range strings.Lines(view) {
			rows = append(rows, strings.TrimSpace(line))
		}
		if got := strings.TrimSpace(strings.Join(rows, "\n")); got != want {
			t.Fatalf("%s: got\n%s\nwant\n%s", when, got, want)
		}
	}
	wait := func(d time.Duration) {
		live.since, live.doingSince = live.since.Add(-d), live.doingSince.Add(-d)
		m.wait()
	}
	m.transcript.waiting = true
	see("at once", "")
	before := strings.Count(m.View(), "\n")
	request := api.ChatRequest{Messages: []api.Message{{Role: "user", Content: strings.Repeat("a", 50000)}}}
	m.Update(request)
	see("once asked", "Reading 12K tokens.")
	wait(time.Second)
	see("after a second", "Reading 12K tokens...   1s")
	if after := strings.Count(m.View(), "\n"); after != before {
		t.Fatalf("the prompt moved from row %d to %d", before, after)
	}
	emit(&agent.ThinkingDelta{Thinking: "Hm."})
	m.wait()
	see("a moment later", "Thinking...   1s")
	wait(3 * time.Second)
	m.transcript.tally.shown = 40
	see("after a while", "Thinking..    4s   40 tokens")
	for _, id := range []string{"a", "b", "c", "d", "e", "f"} {
		args := map[string]any{"command": "go test ./" + id}
		emit(&agent.ToolStarted{ToolCallID: id, ToolName: "bash", Args: args})
		if id == "b" {
			see("a command", "Ran go test ./a\n\nRunning go test ./b")
		}
		emit(&agent.ToolFinished{ToolCallID: id, ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: args})
		m.Update(request)
		if id == "b" {
			see("after it", "Ran go test ./a\nRan go test ./b\n\nThinking.")
		}
	}
	see("many steps", "Ran 2 commands\nRan go test ./c\nRan go test ./d\nRan go test ./e\nRan go test ./f\n\nThinking.")
	wait(2 * time.Second)
	see("a long read", "Ran 2 commands\nRan go test ./c\nRan go test ./d\nRan go test ./e\nRan go test ./f\n\nReading 12K tokens...   2s")
	emit(&agent.MessageDelta{Content: "Hello"})
	see("words", "Hello")
	wait(2 * time.Second)
	see("a pause", "Hello\n\nWorking...   2s")
}

func TestSaysWhenTheModelLoads(t *testing.T) {
	m := chatModel{turn: testTurn(t)}
	m.state.Model = "qwen4"
	check := func(want string) {
		t.Helper()
		m.wait()
		if got := m.transcript.live.doing; got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	}
	m.Update(api.ChatRequest{})
	check("Loading qwen4")
	m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "Hm."}})
	check("Thinking")
	history := []api.Message{{Role: "user", Content: strings.Repeat("a", 50000)}, {Role: "assistant", Content: "Hi."}}
	ask := func(text string) {
		m.Update(api.ChatRequest{Messages: append(history, api.Message{Role: "user", Content: text})})
	}
	ask("Fix it.")
	check("Working") // It has seen the rest.
	ask(strings.Repeat("b", 9000))
	check("Reading 2.2K tokens")
	m.state.Model, m.state.Loaded = "gemma3", true
	ask("Fix it.")
	check("Reading 12K tokens")
}
