package chat

import (
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

var chatANSISequencePattern = regexp.MustCompile(`\x1b\[[0-9;:]*[A-Za-z]`)

func stripChatANSI(s string) string {
	return chatANSISequencePattern.ReplaceAllString(s, "")
}

// shown is the whole conversation, as printed.
// shows is what's live on the screen.
func (m *chatModel) shows() string {
	m.transcript.size = m.layout
	return strings.Join(m.frame(), "\n")
}

func (m *chatModel) shown() string {
	m.transcript.size = m.layout
	return stripChatANSI(strings.Join(m.transcript.all(m.layout), "\n"))
}

func TestErrorsWrapAtWords(t *testing.T) {
	m := openWindow(t, "", 40, 12)
	m.transcript.finish("", errors.New("the server refused the connection"), m.state)
	m.frame()
	if text := strings.Join(m.term.text(), "\n"); !strings.Contains(text, "Error: the server refused the\nconnection") {
		t.Fatal(text)
	}
}

func TestWrapChatTextSplitsLongLines(t *testing.T) {
	lines := wrapChatText("alpha beta gamma delta", 12)
	if len(lines) < 2 {
		t.Fatalf("lines = %#v, want split text", lines)
	}
	if strings.Contains(lines[0], "delta") {
		t.Fatalf("first line was not wrapped: %#v", lines)
	}
}

func TestWrapChatTextUsesDisplayWidth(t *testing.T) {
	lines := wrapChatText(strings.Repeat("界", 20), 20)
	if len(lines) < 2 {
		t.Fatalf("lines = %#v, want full-width text split", lines)
	}
	for _, line := range lines {
		if got := lipgloss.Width(line); got > 20 {
			t.Fatalf("line %q width = %d, want <= 20", line, got)
		}
	}
}

func TestScrollbackKeepsCodeAndCopyWhole(t *testing.T) {
	const prose = "This paragraph extends past the terminal edge."
	const command = "go test -count=1 -run TestScrollbackKeepsCodeAndCopyWhole ./cmd/tui/chat"
	const answer = "**" + prose + "**\n\n```\n" + command + "\n```"
	m := transcript{size: newLayout(32, 12)}
	state := State{Preferences: Preferences{WordWrap: true}}
	for cut := range len(answer) {
		m.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[cut : cut+1]}}, state)
		m.commit(true)
		m.reflow()
		if live := stripChatANSI(strings.Join(m.live.lines, "\n")); strings.Contains(live, prose) || strings.Contains(live, command) {
			t.Fatalf("live rows run past the edge: %q", live)
		}
	}
	m.flush(state)
	m.print()
	var rows []string
	for _, step := range m.take() {
		rows = append(rows, step.rows...)
	}
	printed := stripChatANSI(strings.Join(rows, "\n"))
	if strings.Contains(printed, prose) || !strings.Contains(printed, command) || m.lastAnswer != answer {
		t.Fatalf("scrollback = %q, copied answer = %q", printed, m.lastAnswer)
	}
	for _, row := range m.all(m.size) {
		if ansi.StringWidth(row) > m.size.width {
			t.Fatalf("the reader can't show all of %q", row)
		}
	}
}

// An answer looks the same as it's written, in the scrollback and when loaded.
func TestSectionsStandApart(t *testing.T) {
	const answer = "Two bugs:\n\n## `push` panics\n\nIt stops a spinner:\n\n```go\nspinner.Stop()\n\nreturn\n```\n\n---\n\n## Lost settings\n### Cause\n\nNo lock.\n\n---\n\nThat's all.\n\n---\n"
	const want = "Two bugs:\n\n\npush panics\n\nIt stops a spinner:\n\n    spinner.Stop()\n\n    return\n\n\nLost settings\n\nCause\n\nNo lock.\n\n\nThat's all."
	state := State{Preferences: Preferences{WordWrap: true}}
	rows := func(m *transcript) string {
		all := m.all(m.size)
		if len(m.live.lines) > 0 {
			all = append(append(all, m.aboveLive()...), m.live.lines...)
		}
		return strings.TrimSpace(stripChatANSI(strings.Join(all, "\n")))
	}
	m := transcript{size: newLayout(60, 40)}
	for i := range answer {
		m.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[i : i+1]}}, state)
		m.commit(true)
		m.reflow()
		// Marks can still be missing from the end, but every row is where it will be.
		if got := rows(&m); !strings.HasPrefix(want, got) {
			t.Fatalf("after %q: %q", answer[:i+1], got)
		}
	}
	m.flush(state)
	if got := rows(&m); got != want {
		t.Fatalf("scrollback = %q, want %q", got, want)
	}
	m.load([]api.Message{{Role: "assistant", Content: answer}}, true)
	if got := rows(&m); got != want {
		t.Fatalf("loaded = %q, want %q", got, want)
	}
}

func TestChatWordBoundariesAcrossStreamAndResize(t *testing.T) {
	state := State{Preferences: Preferences{WordWrap: true}}
	m := transcript{size: newLayout(24, 18)}
	for _, text := range []string{"Use  this **project-le", "vel** plan"} {
		m.event(agent.Event{Payload: &agent.MessageDelta{Content: text}}, state)
	}
	m.commit(true)
	m.reflow()
	// A space before the midpoint is still a better break than cutting a word.
	const wrapped = "Use  this\nproject-level plan"
	if got := stripChatANSI(strings.Join(m.live.lines, "\n")); got != wrapped {
		t.Fatalf("stream = %q, want %q", got, wrapped)
	}
	m.size = newLayout(44, 18)
	m.reflow()
	if got := stripChatANSI(strings.Join(m.live.lines, "\n")); got != "Use  this project-level plan" {
		t.Fatalf("resized stream = %q", got)
	}
}

func TestActiveSlashToken(t *testing.T) {
	for _, tc := range []struct {
		input     string
		cursor    int
		wantToken string
		wantStart int
		wantOK    bool
	}{
		{"please /rel", 11, "/rel", 7, true},
		{"/rel", 4, "/rel", 0, true},
		{"please x", 8, "", 0, false},
		{"please /rel now", 11, "/rel", 7, true},
		{"a/b", 3, "", 0, false},
		{"/", 1, "/", 0, true},
	} {
		t.Run(tc.input, func(t *testing.T) {
			runes := []rune(tc.input)
			start, token, ok := activeSlashToken(runes, tc.cursor)
			if ok != tc.wantOK || token != tc.wantToken || start != tc.wantStart {
				t.Fatalf("got (%d, %q, %v)", start, token, ok)
			}
		})
	}
}

func TestMidLineSlashCompletionShowsOnMatchOnly(t *testing.T) {
	s := State{SessionState: SessionState{Commands: Catalog{{Name: "/release-notes"}}}}
	m := composer{draft: draft{input: []rune("draft notes with /rel")}}
	lines := m.completions(s)
	if len(lines) == 0 {
		t.Fatal("matched mid-line /rel should show the completion dropdown")
	}
	if got := fmt.Sprint(lines); !strings.Contains(got, "/release-notes") {
		t.Fatalf("dropdown missing /release-notes: %q", got)
	}

	m.input = []rune("draft notes with /zzz")
	if lines := m.completions(s); len(lines) != 0 {
		t.Fatalf("unmatched mid-line token must not show a dropdown, got %v", lines)
	}
}

func TestMidLineTabCompletionReplacesTokenKeepingRest(t *testing.T) {
	s := State{SessionState: SessionState{Commands: Catalog{{Name: "/release-notes"}}}}
	m := composer{draft: draft{input: []rune("please /rel today"), inputCursor: len("please /rel"), inputCursorSet: true}}
	if !m.completeInput(s) {
		t.Fatal("Tab should complete the matched token")
	}
	if got := string(m.input); got != "please /release-notes today" {
		t.Fatalf("input = %q", got)
	}
	if m.normalizedInputCursor() != len("please /release-notes") {
		t.Fatalf("cursor = %d", m.normalizedInputCursor())
	}

	m.input = []rune("please /zzz today")
	m.inputCursor = len("please /zzz")
	if m.completeInput(s) {
		t.Fatal("unmatched token must not complete")
	}
	if got := string(m.input); got != "please /zzz today" {
		t.Fatalf("input changed: %q", got)
	}
}

func TestEnterSendsMessageThatEndsInPath(t *testing.T) {
	command := func(_, _ string) Invocation { return Local{} }
	skill := func(name, prompt string) Invocation { return Skill{Name: name, Prompt: prompt} }
	for _, tc := range []struct{ typed, left, sent string }{
		{"how much space is left on /", "", "how much space is left on /"},
		{"what does Linux keep in /sys", "", "what does Linux keep in /sys"},
		{"write /rel", "write /release-notes", ""},
		{"/", "/help", ""},
		{" /sys", " /system", ""},
	} {
		m := chatModel{ctx: t.Context(), turn: testTurn(t), layout: newLayout(60, 14)}
		m.state.Commands = Catalog{{Name: "/help", Resolve: command}, {Name: "/system", Resolve: command}, {Name: "/release-notes", Resolve: skill}}
		m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(tc.typed)})
		m.key(tea.KeyMsg{Type: tea.KeyEnter})
		sent := ""
		if len(m.queued) > 0 {
			sent = m.queued[0].input.Text
		}
		if left := string(m.composer.input); left != tc.left || sent != tc.sent {
			t.Errorf("%q: left %q and sent %q, want %q and %q", tc.typed, left, sent, tc.left, tc.sent)
		}
	}
}

// The reader has what the conversation leaves out, also when the screen was cleared.
func TestReaderHasEverything(t *testing.T) {
	m := openWindow(t, "", 80, 24)
	m.do("think A thought.")
	m.event(&agent.ToolStarted{ToolName: "bash", Args: map[string]any{"command": "ls"}})
	m.event(&agent.ToolFinished{ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: map[string]any{"command": "ls"}, Content: "notes.txt"})
	m.write("An answer.\n\nAnd more")
	m.do("think Another thought.")
	m.event(&agent.ToolStarted{ToolName: "bash", Args: map[string]any{"command": "make"}})
	m.event(&agent.ToolOutput{Content: "half of the output"})
	m.frame()
	m.do("place")
	has := func(where string, rows []string, wanted ...string) {
		t.Helper()
		text := strings.Join(rows, "\n")
		for _, want := range []string{"A thought.", "$ ls", "notes.txt", "An answer.", "And more", "Another thought.", "$ make", "half of the output"} {
			if strings.Contains(text, want) != slices.Contains(wanted, want) {
				t.Fatalf("%s: %q is there or not:\n%s", where, want, text)
			}
		}
	}
	has("in the conversation", m.term.text(), "$ ls", "An answer.", "And more", "$ make")
	m.key(tea.KeyMsg{Type: tea.KeyCtrlL})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	m.frame()
	has("in the reader", m.term.text(), "A thought.", "$ ls", "notes.txt", "An answer.", "And more", "Another thought.", "$ make", "half of the output")
	m.event(&agent.ToolFinished{ToolName: "bash", ToolStatus: agent.ToolStatusDone, Args: map[string]any{"command": "make"}, Content: "all of the output"})
	m.frame()
	if rows := m.term.text(); !strings.Contains(strings.Join(rows, "\n"), "all of the output") {
		t.Fatalf("it didn't follow:\n%s", strings.Join(rows, "\n"))
	}
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("q")})
	if m.transcript.reader != nil {
		t.Fatal("it's still open")
	}
}

func TestLoadedAnswerUsesLiveWordWrap(t *testing.T) {
	const answer = "Run `go test` here.\n```sh\ngo test ./...\n```"
	for _, wrap := range []bool{false, true} {
		m := chatModel{layout: newLayout(80, 24)}
		m.state.WordWrap = wrap
		m.transcript.size = m.layout
		m.transcript.event(agent.Event{Payload: &agent.MessageDelta{Content: answer}}, m.state)
		m.transcript.flush(m.state)
		live := m.shown()
		m.loadTranscript([]api.Message{{Role: "assistant", Content: answer}})
		if got := m.shown(); got != live || strings.Contains(got, "```sh") == wrap || strings.Contains(got, "`go test`") == wrap {
			t.Fatalf("wordWrap=%v: live %q, loaded %q", wrap, live, got)
		}
	}
}
