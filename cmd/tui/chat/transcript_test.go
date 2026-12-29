package chat

import (
	"fmt"
	"regexp"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

var chatANSISequencePattern = regexp.MustCompile(`\x1b\[[0-9;:]*[A-Za-z]`)

func stripChatANSI(s string) string {
	return chatANSISequencePattern.ReplaceAllString(s, "")
}

// shown is the whole conversation, as printed.
func (m *chatModel) shown() string {
	m.transcript.size = m.layout
	return stripChatANSI(strings.Join(m.transcript.all(m.layout.width), "\n"))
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

func TestChatCompletedCodeBlockSurvivesLaterStreamingRender(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)

	var m transcript
	l := newLayout(80, 24)
	state := State{Preferences: Preferences{WordWrap: true}}
	m.live.answer = "```go\npackage main\n"
	m.reflow(state, l)
	if got := strings.Join(m.live.lines, "\n"); stripChatANSI(got) != "  package main" || got == "  package main" {
		t.Fatalf("expected colored code while streaming, got %q", got)
	}
	m.live.answer += "```\n"
	m.reflow(state, l)
	if len(m.live.code.blocks) != 1 {
		t.Fatalf("completed block cache entries = %d, want 1", len(m.live.code.blocks))
	}
	for key := range m.live.code.blocks {
		m.live.code.blocks[key] = "\x1b[31mcached code\x1b[0m"
	}
	m.live.answer += "continued response"
	m.reflow(state, l)
	if got := stripChatANSI(strings.Join(m.live.lines, "\n")); !strings.Contains(got, "cached code") {
		t.Fatalf("later streamed content should reuse completed block highlighting: %q", got)
	}
}

func TestScrollbackKeepsCodeAndCopyWhole(t *testing.T) {
	const prose = "This paragraph extends past the terminal edge."
	const command = "go test -count=1 -run TestScrollbackKeepsCodeAndCopyWhole ./cmd/tui/chat"
	const answer = "**" + prose + "**\n\n```\n" + command + "\n```"
	m := transcript{size: newLayout(32, 12)}
	m.live.answer = answer
	state := State{Preferences: Preferences{WordWrap: true}}
	m.reflow(state, m.size)
	if live := stripChatANSI(strings.Join(m.live.lines, "\n")); strings.Contains(live, prose) || strings.Contains(live, command) {
		t.Fatalf("live rows run past the edge: %q", live)
	}
	m.flush(state, m.size)
	printed := stripChatANSI(strings.Join(m.blocks[0].printed, "\n"))
	if strings.Contains(printed, prose) || !strings.Contains(printed, command) || m.lastAnswer != answer {
		t.Fatalf("scrollback = %q, copied answer = %q", printed, m.lastAnswer)
	}
	for _, row := range m.all(m.size.width) {
		if ansi.StringWidth(row) > m.size.width {
			t.Fatalf("the reader can't show all of %q", row)
		}
	}
}

func TestFinishedParagraphs(t *testing.T) {
	for _, tc := range []struct{ text, want string }{
		{"First.\n\nSecond", "First.\n\n"},
		{"First.\n\nSec", ""},
		{"First.\n\n```go\na\n\nb", "First.\n\n"},
		{"- one\n\n- two\n\n- three", ""},
		{"- one\n\nAfter the list.\n\nMore", "- one\n\nAfter the list.\n\n"},
		{"First.\n\n---\n\n## Next\n\nMore", "First.\n\n"},
	} {
		if got := tc.text[:finishedParagraphs(tc.text)]; got != tc.want {
			t.Errorf("%q is finished up to %q, want %q", tc.text, got, tc.want)
		}
	}
}

// An answer looks the same as it's written, in the scrollback and when loaded.
func TestSectionsStandApart(t *testing.T) {
	const answer = "Two bugs:\n\n## `push` panics\n\nIt stops a spinner:\n\n```go\nspinner.Stop()\n\nreturn\n```\n\n---\n\n## Lost settings\n### Cause\n\nNo lock.\n\n---\n\nThat's all.\n\n---\n"
	const want = "Two bugs:\n\n\npush panics\n\nIt stops a spinner:\n\n  spinner.Stop()\n\n  return\n\n\nLost settings\n\nCause\n\nNo lock.\n\n\nThat's all."
	state := State{Preferences: Preferences{WordWrap: true}}
	rows := func(m *transcript) string {
		all := m.all(m.size.width)
		if len(m.live.lines) > 0 {
			all = append(append(all, ""), hang(m.live.lines)...)
		}
		return strings.TrimSpace(strings.ReplaceAll("\n"+stripChatANSI(strings.Join(all, "\n")), "\n  ", "\n"))
	}
	m := transcript{size: newLayout(60, 40)}
	for i := range answer {
		m.event(agent.Event{Payload: &agent.MessageDelta{Content: answer[i : i+1]}}, state, m.size)
		// Marks can still be missing from the end, but every row is where it will be.
		if got := rows(&m); !strings.HasPrefix(want, got) {
			t.Fatalf("after %q: %q", answer[:i+1], got)
		}
	}
	m.flush(state, m.size)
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
		m.event(agent.Event{Payload: &agent.MessageDelta{Content: text}}, state, m.size)
	}
	// A space before the midpoint is still a better break than cutting a word.
	const wrapped = "Use  this\nproject-level plan"
	if got := stripChatANSI(strings.Join(m.live.lines, "\n")); got != wrapped {
		t.Fatalf("stream = %q, want %q", got, wrapped)
	}
	m.reflow(state, newLayout(44, 18))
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

func TestSlashCompletionByWord(t *testing.T) {
	s := State{SessionState: SessionState{Commands: Catalog{
		{Name: "/notes"}, {Name: "/setup-acp"}, {Name: "/release-notes"}, {Name: "/backup"},
	}}}
	m := composer{draft: draft{input: []rune("/acp")}}
	if !m.completeInput(s) || string(m.input) != "/setup-acp" {
		t.Fatalf("completed /acp as %q", m.input)
	}
	if got := s.slashNameCompletions("/ac"); len(got) != 1 || got[0].value != "/setup-acp" {
		t.Fatalf("expected word prefixes only, got %+v", got)
	}
	m = composer{draft: draft{input: []rune("/notes")}}
	got := m.completions(s)
	if len(got) != 2 || got[0].value != "/notes" || got[1].value != "/release-notes" || m.completeInput(s) {
		t.Fatalf("exact command must win: %+v", got)
	}
	m.moveCompletion(s, 1)
	if !m.completeInput(s) || string(m.input) != "/release-notes" {
		t.Fatalf("selected skill was ignored: %q", m.input)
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

func TestThinkingToggleLeavesPartiallyVisibleOutputAlone(t *testing.T) {
	chat := transcript{size: newLayout(96, 24), show: showing{output: true}}
	chat.add(block{steps: []chatEntry{{role: "tool", detail: "read", status: agent.ToolStatusDone, content: strings.Repeat("numbered line\n", 64)}}})
	chat.add(plain("all done"))
	chat.drawn("prompt")
	for range 2 {
		chat.show.thinking = !chat.show.thinking
		chat.stale = true
		if cmd := chat.print(); cmd != nil {
			t.Fatal("toggling thinking reprinted unchanged tool output into scrollback")
		}
	}
}

func TestTogglesAfterClearOpenReader(t *testing.T) {
	for _, tt := range []struct {
		entry chatEntry
		key   tea.KeyType
	}{
		{chatEntry{role: "thinking", content: "Saved thought"}, tea.KeyCtrlT},
		{chatEntry{role: "tool", detail: "read", content: "Saved output", status: agent.ToolStatusDone}, tea.KeyCtrlO},
	} {
		m := chatModel{layout: newLayout(80, 24)}
		m.transcript.size = m.layout
		m.transcript.add(block{steps: []chatEntry{tt.entry}})
		m.transcript.add(plain("Answer"))
		m.key(tea.KeyMsg{Type: tea.KeyCtrlL})
		m.key(tea.KeyMsg{Type: tt.key})
		if h := m.transcript.history; h == nil || !strings.Contains(stripChatANSI(strings.Join(h.lines, "\n")), tt.entry.content) {
			t.Fatalf("missing %q after clear: %+v", tt.entry.content, h)
		}
	}
}

func TestLoadedAnswerUsesLiveWordWrap(t *testing.T) {
	const answer = "Run `go test` here.\n```sh\ngo test ./...\n```"
	for _, wrap := range []bool{false, true} {
		m := chatModel{layout: newLayout(80, 24)}
		m.state.WordWrap = wrap
		m.transcript.size = m.layout
		m.transcript.addAnswer(answer, m.state)
		live := m.shown()
		m.loadTranscript([]api.Message{{Role: "assistant", Content: answer}})
		if got := m.shown(); got != live || strings.Contains(got, "```sh") == wrap || strings.Contains(got, "`go test`") == wrap {
			t.Fatalf("wordWrap=%v: live %q, loaded %q", wrap, live, got)
		}
	}
}
