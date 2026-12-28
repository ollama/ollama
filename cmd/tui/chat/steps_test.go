package chat

import (
	"os"
	"path/filepath"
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
	m := chatModel{layout: newLayout(29, 14), turn: testTurn(t)}
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	command := "printf '" + strings.Repeat("abc  def ", 20) + "END'"
	msg.req.AddToolCall("shell", "bash", "scope", map[string]any{"command": command, "timeout": 45, "other": "value"})
	m.askNow(msg)
	view := func() string {
		text := stripChatANSI(m.shows())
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
	if last := view(); !strings.Contains(last, "END'") || !strings.Contains(last, "timeout 45") || !strings.Contains(last, "other value") || !strings.Contains(last, "▸ 1. Yes") {
		t.Fatal(last)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyHome})
	if !strings.Contains(view(), "printf") || len(msg.answer) != 0 {
		t.Fatal("navigation should return to the beginning without approving")
	}
}

func TestApprovalShowsAllEditReplacements(t *testing.T) {
	req := agent.ApprovalRequest{WorkingDir: t.TempDir()}
	path := filepath.Join(req.WorkingDir, "notes.txt")
	if err := os.WriteFile(path, []byte("Monday\nJune\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	req.AddToolCall("1", "edit", "file", map[string]any{
		"path":     "notes.txt",
		"edits":    []any{map[string]any{"old_text": "Monday", "new_text": "Tuesday"}},
		"old_text": "June",
		"new_text": "July",
	})
	// The terminal suite approves the same edit and checks the file.
	shown := stripChatANSI(strings.Join(approvalBody(req, 80), "\n"))
	for _, line := range []string{"Monday", "June", "Tuesday", "July"} {
		if strings.Count(shown, line) != 1 {
			t.Errorf("expected %q once in\n%s", line, shown)
		}
	}
}

func TestApprovalWrapsLongFileTargets(t *testing.T) {
	const width = 48
	const path = "packages/front-end/src/views/settings/profile/notes.txt"
	var msg approvalMsg
	msg.req.WorkingDir = t.TempDir()
	msg.req.AddToolCall("1", "edit", "file", map[string]any{"path": path, "old_text": "blue", "new_text": "green"})
	for _, batch := range []bool{false, true} {
		if batch {
			msg.req.AddToolCall("2", "write", "file", map[string]any{"path": "more.txt", "content": "text"})
		}
		p := newApprovalPrompt(msg)
		rows := p.lines(width-1, 20)
		for _, row := range rows {
			if lipgloss.Width(row) >= width {
				t.Fatalf("approval row too wide: %q", row)
			}
		}
		got := stripChatANSI(strings.Join(rows, "\n"))
		if !strings.Contains(strings.Join(strings.Fields(got), ""), path) {
			t.Errorf("incomplete approval target:\n%s", got)
		}
	}

	// Even a question taller than the window must have a reachable filename.
	msg.req.Calls = msg.req.Calls[:1]
	msg.req.Calls[0].Args["path"] = strings.Repeat("directory/", 40) + "notes.txt"
	p := newApprovalPrompt(msg)
	p.lines(width-1, 12)
	p.choose(tea.KeyMsg{Type: tea.KeyEnd})
	if last := stripChatANSI(strings.Join(p.lines(width-1, 12), "\n")); !strings.Contains(last, "notes.txt") || !strings.Contains(last, "green") {
		t.Fatalf("missing filename or change on the last page:\n%s", last)
	}
}

func TestExpandedFailedWriteShowsError(t *testing.T) {
	e := chatEntry{
		role: "tool", detail: "write", status: agent.ToolStatusFailed,
		content: "Error: directory is read-only", args: map[string]any{"path": "text.txt", "content": "proposed data"},
	}
	got := stripChatANSI(strings.Join(stepRows(e, 80, true), "\n"))
	if !strings.Contains(got, "read-only") || strings.Contains(got, "proposed data") {
		t.Errorf("expected the write error in expanded output\n%s", got)
	}
}

func TestStepsStayListed(t *testing.T) {
	step := func(command string, status agent.ToolStatus) chatEntry {
		return newChatEntry(chatEntry{role: "tool", detail: "bash", status: status, args: map[string]any{"command": command}, content: "output of " + command})
	}
	read := newChatEntry(chatEntry{role: "tool", detail: "read", status: agent.ToolStatusDone, args: map[string]any{"path": "src/config.ts"}})
	rows := func(live, open bool, steps ...chatEntry) string {
		return stripChatANSI(strings.Join(rowTexts(groupRows(steps, 80, showing{output: open}, live)), "\n"))
	}
	many := []chatEntry{read, step("ls", agent.ToolStatusDone), step("make", agent.ToolStatusFailed)}
	if got := rows(false, false, many[1]); got != "Ran ls" {
		t.Errorf("one step = %q", got)
	}
	seven := append(many, step("a", agent.ToolStatusDone), step("b", agent.ToolStatusDone), step("c", agent.ToolStatusDone), step("d", agent.ToolStatusDone))
	if got := rows(false, false, seven...); got != "Read src/config.ts\nRan ls\nRan make failed\nRan a\nRan b\nRan c\nRan d" || got != rows(true, false, seven...) {
		t.Errorf("steps in a row = %q", got)
	}
	if got := rows(true, false, append(many, step("pwd", agent.ToolStatusRunning))...); got != "Read src/config.ts\nRan ls\nRan make failed\nRunning pwd" {
		t.Errorf("while working = %q", got)
	}
	if got := rows(false, true, many...); strings.Count(got, "output of ") != 2 {
		t.Errorf("opened = %q", got)
	}
}

func TestStepOutputHidesTruncationMarker(t *testing.T) {
	entry := chatEntry{role: "tool", detail: "bash", status: agent.ToolStatusDone, content: "head\n\n[tool output truncated: showing first ~10 tokens and last ~10 tokens; omitted ~25 tokens. Use a narrower command.]\n\ntail"}
	got := stripChatANSI(strings.Join(stepRows(entry, 80, true), "\n"))
	if strings.Contains(got, "truncated") || !strings.Contains(got, "head") || !strings.Contains(got, "tail") {
		t.Fatal(got)
	}
}

func TestWaitingIsAStep(t *testing.T) {
	m := chatModel{layout: newLayout(80, 30), state: State{Preferences: Preferences{WordWrap: true, HideThinking: true}}, turn: testTurn(t)}
	m.state.Loaded = true
	live := &m.transcript.live
	emit := func(p agent.EventPayload) { m.Update(agent.Event{Payload: p}) }
	see := func(when, want string) {
		t.Helper()
		view, _, _ := strings.Cut(ansi.Strip(m.shows()), ">") // above the prompt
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
	before := strings.Count(m.shows(), "\n")
	request := api.ChatRequest{Messages: []api.Message{{Role: "user", Content: strings.Repeat("a", 50000)}}}
	m.Update(request)
	see("once asked", "Reading 12K tokens.")
	wait(time.Second)
	see("after a second", "Reading 12K tokens...   1s")
	if after := strings.Count(m.shows(), "\n"); after != before {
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
	see("many steps", "Ran go test ./a\nRan go test ./b\nRan go test ./c\nRan go test ./d\nRan go test ./e\nRan go test ./f\n\nThinking.")
	wait(2 * time.Second)
	see("a long read", "Ran go test ./a\nRan go test ./b\nRan go test ./c\nRan go test ./d\nRan go test ./e\nRan go test ./f\n\nReading 12K tokens...   2s")
	m.transcript.size = m.layout
	rows := func() int {
		n := strings.Count(m.shows(), "\n")
		for _, b := range m.transcript.blocks {
			n += b.height(80)
		}
		return n
	}
	working := rows()
	emit(&agent.MessageDelta{Content: "Hello"})
	see("words", "Hello")
	if replying := rows(); replying != working {
		t.Fatalf("the reply moved the prompt from row %d to %d", working, replying)
	}
	wait(2 * time.Second)
	see("a pause", "Hello\n\nWorking...   2s")
}

func TestThinkingGoesUnderTheSteps(t *testing.T) {
	m := chatModel{layout: newLayout(80, 30), turn: testTurn(t)}
	m.Update(agent.Event{Payload: &agent.ToolFinished{ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: map[string]any{"command": "ls"}}})
	m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "Hm."}})
	if view := ansi.Strip(m.shows()); !strings.Contains(view, "  Ran ls\n\n  Hm.\n") {
		t.Fatal(view)
	}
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

func TestApprovalShowsLineJoinsAndSplits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "notes.txt")
	for _, tt := range []struct{ before, old, new, want string }{
		{"Monday\nJune\n", "Monday\n", "Monday", "+  MondayJune"},
		{"MondayJune\n", "Monday", "Monday\n", "+  June"},
		{"Monday\n", "Monday\n", "Monday", "Removes trailing newline"},
		{"Monday", "Monday", "Monday\n", "Adds trailing newline"},
		{"", "Monday\n", "Monday", "Removes trailing newline"},
		{"", "Monday", "Monday\n", "Adds trailing newline"},
	} {
		if err := os.WriteFile(path, []byte(tt.before), 0o600); err != nil {
			t.Fatal(err)
		}
		req := agent.ApprovalRequest{WorkingDir: dir}
		req.AddToolCall("1", "edit", "file", map[string]any{"path": "notes.txt", "old_text": tt.old, "new_text": tt.new})
		shown := stripChatANSI(strings.Join(approvalBody(req, 80), "\n"))
		if !strings.Contains(shown, tt.want) {
			t.Errorf("preparing %q to %q in %q: want %q in\n%s", tt.old, tt.new, tt.before, tt.want, shown)
		}
	}
}

func TestApprovalNotesNewlinesOnlyInChangedFiles(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "notes.txt")
	for _, tt := range []struct {
		before, after string
		noted         bool
	}{
		{"", "Monday\n", false},
		{"Monday\n", "", false},
		{"Monday", "Monday\n", true},
	} {
		if err := os.WriteFile(path, []byte(tt.before), 0o600); err != nil {
			t.Fatal(err)
		}
		req := agent.ApprovalRequest{WorkingDir: dir}
		req.AddToolCall("1", "write", "file", map[string]any{"path": "notes.txt", "content": tt.after})
		shown := stripChatANSI(strings.Join(approvalBody(req, 80), "\n"))
		if strings.Contains(shown, "trailing newline") != tt.noted {
			t.Errorf("%q to %q:\n%s", tt.before, tt.after, shown)
		}
	}
}

func TestExpandedShellShowsExactArguments(t *testing.T) {
	for _, command := range []string{"echo first\necho second", "printf 'a  b'", "cd . && pwd"} {
		entry := chatEntry{
			role: "tool", detail: "bash", status: agent.ToolStatusDone,
			args: map[string]any{"command": command, "timeout": 15}, content: "done",
		}
		shown := stripChatANSI(strings.Join(stepRows(entry, 80, true), "\n"))
		want := strings.ReplaceAll("$ "+command, "\n", "\n  ")
		if !strings.Contains(shown, want) || !strings.Contains(shown, "timeout 15") || !strings.Contains(shown, "done") {
			t.Errorf("command %q in expanded output:\n%s", command, shown)
		}
	}
}

func TestExpandedEditIncludesApprovalWithDiff(t *testing.T) {
	for _, tt := range []struct {
		approval toolApproval
		want     string
	}{
		{toolApproval{manual: "Approved by you · once"}, "Approved by you · once"},
		{toolApproval{review: &agent.ReviewDecision{Model: "grader", Risk: "low", Outcome: "allow", Rationale: "Safe edit."}}, "Safe edit."},
	} {
		entry := chatEntry{
			role: "tool", detail: "edit", status: agent.ToolStatusDone, approval: tt.approval, args: map[string]any{"path": "notes.txt"},
			content: "Updated notes.txt\n--- a/notes.txt\n+++ b/notes.txt\n@@ -1 +1 @@\n-Monday\n+Tuesday\n",
		}
		for _, open := range []bool{false, true} {
			shown := stripChatANSI(strings.Join(stepRows(entry, 80, open), "\n"))
			if !strings.Contains(shown, "−  Monday") || !strings.Contains(shown, "+  Tuesday") || strings.Contains(shown, tt.want) != open {
				t.Errorf("open=%v, approval=%q:\n%s", open, tt.want, shown)
			}
		}
	}
}
