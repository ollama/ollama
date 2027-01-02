package chat

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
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
	if m.transcript.print(); strings.Contains(m.transcript.shown(), "Requested test.") {
		t.Fatal("quiet chat showed the review")
	}
	before, after, ok := strings.Cut(stripChatANSI(strings.Join(m.transcript.all(m.layout), "\n")), "go test")
	if !ok || strings.Contains(before, "Requested test.") || strings.Count(after, "Requested test.") != 1 ||
		!strings.Contains(after, "Auto review allowed (low risk)   grader:cloud") || strings.Contains(after, "\x1b[2J") {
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
	view := stripChatANSI(strings.Join(m.transcript.all(m.layout), "\n"))
	for _, want := range []string{"Auto review denied (medium risk)   grader", review.Rationale, "Approved by you (this session)", "new config"} {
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
	if first := view(); !strings.Contains(first, "printf") || !strings.Contains(first, "PgUp/PgDn") {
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

func TestApprovalShowsExternalReadPath(t *testing.T) {
	const path = "/Downloads/hand  off.md"
	var req agent.ApprovalRequest
	req.AddToolCall("1", "read", "file", map[string]any{"path": path}).RequireUser = true
	p := newApprovalPrompt(approvalMsg{req: req})
	shown := stripChatANSI(strings.Join(p.lines(80, 20), "\n"))
	for _, want := range []string{"Read this file?", path, "don’t ask again for this file", "No"} {
		if !strings.Contains(shown, want) {
			t.Errorf("missing %q in prompt:\n%s", want, shown)
		}
	}
}

func TestApprovalPreviewsParentOfSymlinkedWorkingDir(t *testing.T) {
	base := t.TempDir()
	project := filepath.Join(base, "project")
	if err := os.Mkdir(project, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(base, "notes.txt"), []byte("Monday\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	req := agent.ApprovalRequest{WorkingDir: filepath.Join(t.TempDir(), "alias")}
	if err := os.Symlink(project, req.WorkingDir); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	req.AddToolCall("1", "write", "file", map[string]any{"path": "../notes.txt", "content": "Tuesday\n"})
	p := newApprovalPrompt(approvalMsg{req: req})
	shown := stripChatANSI(strings.Join(p.lines(80, 20), "\n"))
	if !strings.Contains(shown, "Replace ../notes.txt?") || !strings.Contains(shown, "- Monday") {
		t.Fatal(shown)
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
	if last := stripChatANSI(strings.Join(p.lines(width-1, 12), "\n")); !strings.Contains(strings.Join(strings.Fields(last), ""), "notes.txt") || !strings.Contains(last, "green") {
		t.Fatalf("missing filename or change on the last page:\n%s", last)
	}
}

func TestExpandedFailedWriteShowsError(t *testing.T) {
	e := chatEntry{
		role: "tool", detail: "write", status: agent.ToolStatusFailed,
		content: "Error: directory is read-only", args: map[string]any{"path": "text.txt", "content": "proposed data"},
	}
	got := stripChatANSI(strings.Join(fullStep(e, 80), "\n"))
	if !strings.Contains(got, "read-only") || strings.Contains(got, "proposed data") {
		t.Errorf("expected the write error in expanded output\n%s", got)
	}
}

func TestStepsInOneRow(t *testing.T) {
	bash := func(command string, status agent.ToolStatus, output string) chatEntry {
		return newChatEntry(chatEntry{role: "tool", detail: "bash", status: status, args: map[string]any{"command": command}, content: output, dir: "/home/me/project"})
	}
	other := func(tool string, args map[string]any, output string) chatEntry {
		return newChatEntry(chatEntry{role: "tool", detail: tool, status: agent.ToolStatusDone, args: args, content: output})
	}
	slow := bash("make", agent.ToolStatusDone, "")
	slow.took = 72 * time.Second
	diff := "Updated a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,2 +1,3 @@\n one\n-two\n+2\n+3\n@@ -9 +10 @@\n-nine\n+9\n"
	for want, e := range map[string]chatEntry{
		"  Read src/config.ts":                  other("read", map[string]any{"path": "src/config.ts"}, "text"),
		"  Search llamas":                       other("web_search", map[string]any{"query": "llamas"}, "text"),
		"  Write b.txt +2":                      other("write", map[string]any{"path": "b.txt", "content": "one\ntwo\n"}, "Wrote it"),
		"  $ ls":                                bash("ls", agent.ToolStatusDone, "a.txt"),
		"  $ go test":                           bash("cd /home/me/project && go test", agent.ToolStatusDone, ""),
		"  $ cat <<EOF …":                       bash("cat <<EOF\nhi\nEOF", agent.ToolStatusDone, ""),
		"  $ make   1m 12s":                     slow,
		"  $ rm -rf build\n    Not allowed.":    bash("rm -rf build", agent.ToolStatusDenied, "The user declined this action."),
		"  $ ls\n    Skipped.":                  bash("ls", agent.ToolStatusSkipped, ""),
		"  $ ls b\n    exit status 1\n    no b": bash("ls b", agent.ToolStatusFailed, "Error: exit status 1\n\nno b\n"),
		"  $ make\n    exit status 2\n    100%\n    error: no rule":                                          bash("make", agent.ToolStatusFailed, "Error: exit status 2\n\n10%\r50%\r100%\r\n\x1b[31merror:\x1b[0m no rule\n"),
		"  $ make\n    exit status 2\n    1\n    2\n    3\n    4\n    5\n    6\n    7":                       bash("make", agent.ToolStatusFailed, "Error: exit status 2\n\n1\n2\n\n3\n4\n5\n6\n7"),
		"  $ make\n    exit status 2\n    … 2 more lines (Ctrl+O)\n    3\n    4\n    5\n    6\n    7\n    8": bash("make", agent.ToolStatusFailed, "Error: exit status 2\n\n1\n2\n\n3\n4\n5\n6\n7\n8"),
		"  Edit a.txt +3 -2\n      one\n    - two\n    + 2\n    + 3\n      …\n    - nine\n    + 9":           other("edit", map[string]any{"path": "a.txt"}, diff),
	} {
		if got := stripChatANSI(strings.Join(stepRows(e, 80), "\n")); got != want {
			t.Errorf("got:\n%s\nwant:\n%s", got, want)
		}
	}
	long := other("edit", map[string]any{"path": "a.txt"}, "Updated a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -0,0 +1,40 @@\n"+strings.Repeat("+line\n", 40))
	if got := stripChatANSI(strings.Join(stepRows(long, 80), "\n")); strings.Count(got, "+ line") != changesShown || !strings.HasSuffix(got, "\n    … 24 more lines (Ctrl+O)") {
		t.Errorf("a long change:\n%s", got)
	}
	if got := stripChatANSI(strings.Join(fullStep(long, 80), "\n")); strings.Count(got, "+ line") != 40 {
		t.Errorf("in the reader:\n%s", got)
	}
}

// A change can be nothing but an empty line.
func TestDiffOfAnEmptyLine(t *testing.T) {
	inColor(t)
	for _, line := range []string{"-", "+", " ", "-"} {
		if rows := hunkRows("a.go", []string{line}, 80); len(rows) != 1 || rows[0].mark != line[0] {
			t.Errorf("%q: %v", line, rows)
		}
	}
}

// Old and new lines sit on a band each, all as wide as the longest of them.
func TestDiffBands(t *testing.T) {
	inColor(t)
	const diff = "Updated a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1,3 +1,4 @@\n a line that stays, and is by far the longest\n-two\n+2\n+\n+a longer one\n@@ -9 +10 @@\n-nine\n"
	e := newChatEntry(chatEntry{role: "tool", detail: "edit", status: agent.ToolStatusDone, args: map[string]any{"path": "a.txt"}, content: diff})
	bands := map[byte]string{}
	for mark, bg := range map[byte]lipgloss.TerminalColor{'+': addedBand, '-': removedBand} {
		bands[mark], _, _ = strings.Cut(lipgloss.NewStyle().Background(bg).Render("x"), "x")
	}
	for _, row := range stepRows(e, 80)[1:] {
		plain := ansi.Strip(row)
		want, changed := bands[plain[4]]
		if got := strings.Contains(row, "48;2;"); got != changed || !strings.Contains(row, want) {
			t.Errorf("band = %v, want %q: %q", got, want, row)
		}
		if changed && plain != fmt.Sprintf("    %c %-12s", plain[4], strings.TrimSpace(plain[5:])) {
			t.Errorf("not as wide as the others: %q", plain)
		}
	}
}

// What a command is for stands apart from what it printed.
func TestFullCommand(t *testing.T) {
	args := map[string]any{"command": "make", "description": "Build it", "timeout": 5}
	for output, want := range map[string]string{
		"done":                             "  $ make\n    Build it\n    timeout 5\n\n    done",
		"\x1b[32mok\x1b[0m\r\n10%\r100%\n": "  $ make\n    Build it\n    timeout 5\n\n    ok\n    100%",
		"":                                 "  $ make\n    Build it\n    timeout 5",
	} {
		e := newChatEntry(chatEntry{role: "tool", detail: "bash", status: agent.ToolStatusDone, args: args, content: output})
		if got := stripChatANSI(strings.Join(fullStep(e, 80), "\n")); got != want {
			t.Errorf("got:\n%s\nwant:\n%s", got, want)
		}
	}
}

func TestLiveOutputOfCommand(t *testing.T) {
	m := openWindow(t, "", 80, 24)
	m.event(&agent.ToolStarted{ToolName: "bash", Args: map[string]any{"command": "make"}})
	for _, output := range []string{"r\x9bd\n10%\r50%", "\r100%\r", "\n\x1b[3", "2mdone\x1b[0m\n"} {
		m.event(&agent.ToolOutput{ToolName: "bash", Content: output})
	}
	const want = "  $ make\n    r�d\n    100%\n    done"
	if got := stripChatANSI(strings.Join(m.transcript.now(80), "\n")); got != want {
		t.Errorf("got:\n%s\nwant:\n%s", got, want)
	}
}

func TestStepOutputHidesTruncationMarker(t *testing.T) {
	entry := chatEntry{role: "tool", detail: "bash", status: agent.ToolStatusDone, content: "head\n\n[tool output truncated: showing first ~10 tokens and last ~10 tokens; omitted ~25 tokens. Use a narrower command.]\n\ntail"}
	got := stripChatANSI(strings.Join(fullStep(entry, 80), "\n"))
	if strings.Contains(got, "truncated") || !strings.Contains(got, "head") || !strings.Contains(got, "tail") {
		t.Fatal(got)
	}
}

// The row above the prompt says what Ollama does while no words come.
func TestWaiting(t *testing.T) {
	m := chatModel{layout: newLayout(80, 30), state: State{Preferences: Preferences{WordWrap: true, HideThinking: true}}, turn: testTurn(t)}
	m.state.Loaded, m.state.Model, m.state.Context = true, "qwen4:cloud", 1000
	m.state.Permissions = &agent.ApprovalState{}
	m.transcript.size = m.layout
	live := &m.transcript.live
	emit := func(p agent.EventPayload) { m.Update(agent.Event{Payload: p}) }
	see := func(when, want string) {
		t.Helper()
		if got := m.waiting(); got != want {
			t.Fatalf("%s: got %q, want %q", when, got, want)
		}
	}
	wait := func(d time.Duration) {
		m.waiting()
		live.since, live.doingSince = live.since.Add(-d), live.doingSince.Add(-d)
	}
	step := func(d time.Duration) {
		emit(&agent.ToolCallDetected{})
		m.waiting()
		emit(&agent.ToolStarted{ToolName: "bash", Args: map[string]any{"command": "make"}})
		wait(d)
	}
	next := func() {
		emit(&agent.ToolFinished{ToolName: "bash", Args: map[string]any{"command": "make"}})
		m.waiting()
		m.Update(api.ChatRequest{Messages: []api.Message{{Role: "user", Content: strings.Repeat("a", 50000)}}})
		m.waiting()
		emit(&agent.ThinkingDelta{Thinking: "Hm."})
	}
	live.word, live.since = "Thinking", time.Now()
	m.Update(api.ChatRequest{Messages: []api.Message{{Role: "user", Content: strings.Repeat("a", 50000)}}})
	see("once asked", "Thinking…")
	wait(time.Second)
	see("after a second", "Thinking… 1s")
	wait(time.Second)
	see("after two", "Reading 12K tokens… 2s")
	emit(&agent.ThinkingDelta{Thinking: "Hm."})
	see("it answers", "Thinking…")
	wait(3 * time.Second)
	m.transcript.tally.shown = 40
	step(time.Second)
	see("in a quick step", "Thinking… 4s   40 tokens")
	next()
	see("after a quick step", "Thinking… 4s   40 tokens")
	step(2 * time.Second)
	see("in a slow one", "Running… 2s   40 tokens")
	next()
	see("after a slow one", "Thinking…   40 tokens")
	m.transcript.thinking = true
	emit(&agent.ThinkingDelta{Thinking: "Well."})
	see("thinking that shows", "")
	wait(time.Second)
	see("no more of it", "Thinking… 1s   40 tokens")
	m.transcript.thinking = false
	emit(&agent.MessageDelta{Content: "\n"})
	see("an empty line", "Thinking… 1s   40 tokens")
	emit(&agent.MessageDelta{Content: "Hello"})
	see("words", "")
	wait(time.Second)
	see("no more words", "Thinking… 1s   40 tokens")
	emit(&agent.MessageDelta{Content: " there"})
	see("words again", "")
	write := func(text string) { emit(&agent.MessageDelta{Content: text}); m.frame() }
	write("\n```\none()\ntwo")
	wait(2 * time.Second)
	see("a line of code", "")
	write(" is")
	wait(time.Second)
	see("a long one", "Writing… 3s   40 tokens")
	write(" long\nthree()\nfour")
	see("the next ones", "Writing… 3s   40 tokens")
	write("()\n```\n")
	write("Done.")
	see("after the code", "")
	write("\n\n> | a |\n> |---|\n" + strings.Repeat("> | b |\n", 20))
	wait(2 * time.Second)
	see("a table in a quote, taller than the window", "")
	write("> | c |\n")
	wait(time.Second)
	see("more of it", "Writing… 3s   40 tokens")
	m.turn.cancel()
	see("stopped", "Stopping…")

	line := func(want string) {
		t.Helper()
		if got := ansi.Strip(m.footer(m.layout.width)); got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	}
	line("ask   qwen4 cloud")
	m.notice = "Copied"
	line("ask   Copied")
	m.notice, m.transcript.tokens, m.state.ThinkingEffort = "", 120, "high"
	line("ask   qwen4 cloud high   12%")
	for width, want := range map[int]string{24: "ask   qwen4 cloud high", 16: "ask   qwen4 clo…", 5: "ask"} {
		if got := ansi.Strip(m.footer(width)); got != want {
			t.Errorf("%d columns: got %q, want %q", width, got, want)
		}
	}
}

// From when something is sent, the prompt moves down as rows come in above it, and never
// back up, not even at the end.
func TestPromptOnlyMovesDown(t *testing.T) {
	for _, shown := range []bool{false, true} {
		m := chatModel{ctx: t.Context(), layout: newLayout(80, 200), state: State{Preferences: Preferences{WordWrap: true}}}
		m.state.Loaded, m.transcript.size, m.transcript.thinking = true, m.layout, shown
		live, last := &m.transcript.live, 0
		see := func(when string) {
			t.Helper()
			rows := m.frame()
			at := slices.IndexFunc(rows, func(row string) bool { return strings.HasPrefix(ansi.Strip(row), prompt) })
			if at += m.transcript.height; at < last {
				t.Fatalf("thinking shown %v, %s: the prompt went from row %d to %d:\n%s", shown, when, last, at, ansi.Strip(strings.Join(rows, "\n")))
			}
			last = at
		}
		emit := func(p agent.EventPayload) {
			t.Helper()
			for range 3 { // at once, and after a while
				m.Update(agent.Event{Payload: p})
				see(fmt.Sprintf("%T", p))
				if p != nil {
					live.since, live.doingSince = live.since.Add(-time.Second), live.doingSince.Add(-time.Second)
					see(fmt.Sprintf("a second after %T", p))
				}
				switch p.(type) {
				case *agent.MessageDelta, *agent.ThinkingDelta:
				default:
					return
				}
			}
		}
		see("at the start")
		for _, text := range []string{"Fix it.", "Again."} {
			m.composer.insertInputRunes([]rune(text))
			typed := last
			m.exec = func(ctx context.Context, _ Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
				<-ctx.Done()
				return Reply{}, nil
			}
			m.key(tea.KeyMsg{Type: tea.KeyEnter})
			see("sent")
			if rows := strings.Split(m.transcript.shown(), "\n"); rows[len(rows)-1] != prompt+text || len(rows)-1 > typed {
				t.Fatalf("typed in row %d, and sent it's:\n%s", typed, strings.Join(rows, "\n"))
			}
			m.Update(api.ChatRequest{})
			see("asked")
			emit(&agent.ThinkingDelta{Thinking: "Hm. "})
			emit(&agent.MessageDelta{Content: "\n"})
			emit(&agent.MessageDelta{Content: "I'll **look** at `it`. "})
			for _, name := range []string{"read", "bash", "bash"} {
				emit(&agent.ToolCallDetected{})
				emit(&agent.ToolStarted{ToolName: name, Args: map[string]any{"command": "make", "path": "a.go"}})
				emit(&agent.ToolFinished{ToolName: name, Args: map[string]any{"command": "make", "path": "a.go"}, Content: "a\nb", ToolStatus: agent.ToolStatusDone})
			}
			emit(&agent.ThinkingDelta{Thinking: "Ah. "})
			emit(&agent.MessageDelta{Content: "Done."})
			m.Update(doneMsg{})
			see("done")
		}
	}
}

// Ctrl+T shows the thinking that's on screen, and hides it again. The reader always has it.
func TestToggleThinking(t *testing.T) {
	m := openWindow(t, "", 60, 30)
	m.state.HideThinking = true
	m.loadTranscript([]api.Message{{Role: "user", Content: "hi"}, {Role: "assistant", Content: "hello", Thinking: "a first idea"}})
	m.turn = testTurn(t)
	m.event(&agent.ThinkingDelta{Thinking: "a second one"})
	for i := range 5 {
		m.frame()
		text, want := strings.Join(m.term.text(), "\n"), i%2
		if strings.Count(text, "a first idea") != want || strings.Count(text, "a second one") != want || strings.Count(text, "hello") != 1 || strings.Count(text, ">>>") != 2 {
			t.Fatalf("pressed %d times:\n%s", i, text)
		}
		if m.state.HideThinking != (want == 0) {
			t.Fatalf("pressed %d times: hidden = %v", i, m.state.HideThinking)
		}
		m.key(tea.KeyMsg{Type: tea.KeyCtrlT})
	}
	m.state.SuppressThinking = true
	if m.key(tea.KeyMsg{Type: tea.KeyCtrlT}); !strings.Contains(m.notice, "--hidethinking") {
		t.Fatalf("notice = %q", m.notice)
	}
}

// Each line of thinking is printed once it's complete, so the person can scroll up to it. In the
// end it's all there once, the same as if it came in one go, whatever happened meanwhile.
func TestThinkingLineByLine(t *testing.T) {
	inColor(t)
	var thinking strings.Builder
	for i := range 26 {
		fmt.Fprintf(&thinking, "%sq%03d %s\n%s", strings.Repeat(" ", i%3), i, strings.Repeat("word ", i%25), strings.Repeat("\n", i%4/2))
	}
	messages := []api.Message{{Role: "user", Content: "hi"}, {Role: "assistant", Content: "The answer.", Thinking: thinking.String()}}
	key := func(k tea.KeyType) func(*window) { return func(w *window) { w.key(tea.KeyMsg{Type: k}); w.settle() } }
	for name, meanwhile := range map[string]func(*window){
		"nothing": func(*window) {}, "Ctrl+T": key(tea.KeyCtrlT), "Ctrl+O": key(tea.KeyCtrlO),
		"a wider window": func(w *window) {
			if w.told.Width == 50 {
				w.resize(60, 16)
				w.settle()
			}
		},
	} {
		for _, app := range []string{"kitty", "tmux", ""} {
			loaded := openWindow(t, app, 60, 16)
			loaded.turn, loaded.transcript.thinking = nil, true
			loaded.loadTranscript(messages)
			loaded.settle()
			w := openWindow(t, app, 50, 16)
			w.transcript.thinking = true
			if name != "a wider window" {
				w.resize(60, 16)
			}
			w.loadTranscript(messages[:1])
			text := thinking.String()
			for i := 0; i < len(text); i += 33 {
				w.event(&agent.ThinkingDelta{Thinking: text[i:min(i+33, len(text))]})
				w.settle()
				if i > 0 && i%330 == 0 { // Twice, so what it opens is closed again.
					meanwhile(w)
					if w.term.main == nil && w.transcript.thinking && (len(w.transcript.live.lines) > 3 || !strings.Contains(strings.Join(w.term.text(), "\n"), "q000")) {
						t.Fatalf("%q, %s: not printed yet:\n%s", app, name, strings.Join(w.term.text(), "\n"))
					}
					meanwhile(w)
				}
			}
			w.event(&agent.MessageDelta{Content: "The answer."})
			w.transcript.finish("", nil, w.state)
			w.turn = nil
			w.settle()
			got, _, _ := strings.Cut(strings.Join(w.term.text(), "\n"), "The answer.")
			want, _, _ := strings.Cut(strings.Join(loaded.term.text(), "\n"), "The answer.")
			if name == "a wider window" { // What scrolled away before that is as wide as it was.
				got, want = strings.Join(numbered.FindAllString(got, -1), " "), strings.Join(numbered.FindAllString(want, -1), " ")
			}
			if got != want {
				t.Fatalf("%q, %s:\n%s\n\nin one go:\n%s", app, name, got, want)
			}
		}
	}
}

// The lines of a thought stay together, in the reader too, unless something comes between them.
func TestThoughtInPieces(t *testing.T) {
	inColor(t)
	w := openWindow(t, "tmux", 60, 24)
	w.transcript.thinking = true
	w.loadTranscript([]api.Message{{Role: "user", Content: "hi"}})
	w.settle()
	if text := strings.Join(w.term.text(), "\n"); !strings.Contains(text, ">>> hi\n\nLoading writer…\n\n>>>\n") {
		t.Fatalf("before any of it:\n%s", text)
	}
	for _, step := range []struct{ text, want string }{
		{" one\ntwo", ">>> hi\n\none\ntwo\n"},
		{"\n\n  three", ">>> hi\n\none\ntwo\n\n  three\n"},
		{" four\nfive", ">>> hi\n\none\ntwo\n\nreply\n\n  three four\nfive\n"},
	} {
		if step.text == " four\nfive" {
			w.do("reply")
		}
		w.event(&agent.ThinkingDelta{Thinking: step.text})
		for range 2 {
			w.settle()
			if text := strings.Join(w.term.text(), "\n"); !strings.Contains(text, step.want) {
				t.Fatalf("after %q, reader %v:\n%s", step.text, w.transcript.reader != nil, text)
			}
			w.key(tea.KeyMsg{Type: tea.KeyCtrlO})
		}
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
	m.transcript.live.word = "Thinking" // as at the start of every turn
	m.Update(api.ChatRequest{})
	check("Loading qwen4")
	if got := m.waiting(); got != "Loading qwen4…" { // It doesn't say anything else first.
		t.Fatalf("got %q", got)
	}
	m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "Hm."}})
	check("Thinking")
	history := []api.Message{{Role: "user", Content: strings.Repeat("a", 50000)}, {Role: "assistant", Content: "Hi."}}
	ask := func(text string) {
		m.Update(api.ChatRequest{Messages: append(history, api.Message{Role: "user", Content: text})})
	}
	ask("Fix it.")
	check("Thinking") // It has seen the rest.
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
		{"Monday\nJune\n", "Monday\n", "Monday", "+ MondayJune"},
		{"MondayJune\n", "Monday", "Monday\n", "+ June"},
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
		shown := stripChatANSI(strings.Join(fullStep(entry, 80), "\n"))
		want := strings.ReplaceAll("  $ "+command, "\n", "\n  ")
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
		{toolApproval{manual: "Approved by you (once)"}, "Approved by you (once)"},
		{toolApproval{review: &agent.ReviewDecision{Model: "grader", Risk: "low", Outcome: "allow", Rationale: "Safe edit."}}, "Safe edit."},
	} {
		entry := chatEntry{
			role: "tool", detail: "edit", status: agent.ToolStatusDone, approval: tt.approval, args: map[string]any{"path": "notes.txt"},
			content: "Updated notes.txt\n--- a/notes.txt\n+++ b/notes.txt\n@@ -1 +1 @@\n-Monday\n+Tuesday\n",
		}
		for _, open := range []bool{false, true} {
			rows := stepRows(entry, 80)
			if open {
				rows = fullStep(entry, 80)
			}
			shown := stripChatANSI(strings.Join(rows, "\n"))
			if !strings.Contains(shown, "- Monday") || !strings.Contains(shown, "+ Tuesday") || strings.Contains(shown, tt.want) != open {
				t.Errorf("open=%v, approval=%q:\n%s", open, tt.want, shown)
			}
		}
	}
}
