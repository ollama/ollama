package chat

import (
	"strings"
	"testing"

	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/agent"
)

func TestChatMixedToolGroupUsesMixedPrefix(t *testing.T) {
	entry := newChatEntry(chatEntry{
		role:   "tool_group",
		label:  "Tool calls (2)",
		status: agent.ToolStatusFailed,
		tools: []chatEntry{
			newChatEntry(chatEntry{role: "tool", status: agent.ToolStatusDone}),
			newChatEntry(chatEntry{role: "tool", status: agent.ToolStatusFailed}),
		},
	})

	prefix, body := renderEntry(entry)

	if prefix != "  "+chatToolMixedStyle.Render("•")+" " {
		t.Fatalf("prefix = %q, want mixed-styled bullet", prefix)
	}
	body = stripChatANSI(body)
	if strings.Contains(body, "failed") || strings.Contains(body, "succeeded") || strings.Contains(body, "done") {
		t.Fatalf("body = %q, should not show status words for mixed group", body)
	}
}

func TestChatToolStatusLineDoesNotUseDisclosureGlyph(t *testing.T) {
	entry := newChatEntry(chatEntry{
		role:    "tool",
		detail:  "web_search",
		args:    map[string]any{"query": "who is parth sareen"},
		status:  agent.ToolStatusDone,
		content: "hidden result",
	})

	line := stripChatANSI(toolStatusLine(entry))
	if strings.Contains(line, "▸") || strings.Contains(line, "▾") {
		t.Fatalf("tool status line should not include disclosure glyph: %q", line)
	}
	if line != `Web Search("who is parth sareen")` {
		t.Fatalf("tool status line = %q, want label only", line)
	}
	for _, word := range []string{"done", "in 812ms", "812ms"} {
		if strings.Contains(line, word) {
			t.Fatalf("tool status line should not include %q: %q", word, line)
		}
	}
}

func TestChatCompletedToolStatusLineUsesResultStyle(t *testing.T) {
	entry := newChatEntry(chatEntry{
		role:   "tool",
		detail: "bash",
		args:   map[string]any{"command": "pwd"},
		status: agent.ToolStatusDone,
	})

	if line := stripChatANSI(toolStatusLine(entry)); line != `Bash("pwd")` {
		t.Fatalf("tool status line = %q, want command label", line)
	}
	prefix, _ := renderEntry(entry)
	if prefix != "  "+chatToolDoneStyle.Render("•")+" " {
		t.Fatalf("tool prefix = %q, want done-styled marker", prefix)
	}
}

func TestToolPreviewKeepsOnlyLatestOutputInChat(t *testing.T) {
	entry := chatEntry{
		role: "tool", detail: "bash", args: map[string]any{"command": "echo " + strings.Repeat("界", 60)},
		content: "first line\n" + strings.Repeat("logging\n", 50) + "finished\n",
	}
	for _, status := range []agent.ToolStatus{agent.ToolStatusRunning, agent.ToolStatusDone} {
		entry.status = status
		for _, width := range []int{12, 28, 47, 100} {
			lines := toolPreview(entry, width)
			if len(lines) != 2 || lipgloss.Width(lines[0]) > width || stripChatANSI(lines[1]) != "    finished" {
				t.Fatalf("%s preview at %d columns: %q", status, width, lines)
			}
			if width >= 28 && !strings.Contains(lines[0], "ctrl+o") {
				t.Fatalf("missing expansion hint: %q", lines)
			}
		}
	}
}

func TestToolPreviewDistinguishesFailureFromArguments(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)

	entry := chatEntry{
		role: "tool", detail: "read", args: map[string]any{"path": "main.go"},
		status: agent.ToolStatusFailed, content: "Error: path escapes working directory",
	}
	preview := strings.Join(toolPreview(entry, 80), "\n")
	if !strings.Contains(preview, chatToolOutputStyle.Render(`Read("main.go")`)+" "+chatErrorStyle.Bold(true).Render("failed")) {
		t.Fatalf("expected muted tool and prominent failure: %q", preview)
	}
	if got := stripChatANSI(preview); got != "  • Read(\"main.go\") failed\n    Error: path escapes working directory" {
		t.Fatalf("unexpected tool spacing: %q", got)
	}
}

func TestChatToolStatusMarkerUsesStateColors(t *testing.T) {
	if got, want := chatToolRunningStyle.GetForeground(), lipgloss.Color(chatAnsiYellow); got != want {
		t.Fatalf("running tool foreground = %v, want %v", got, want)
	}
	if got, want := chatToolDoneStyle.GetForeground(), lipgloss.Color(chatAnsiGreen); got != want {
		t.Fatalf("done tool foreground = %v, want %v", got, want)
	}

	running := newChatEntry(chatEntry{
		role:   "tool",
		detail: "bash",
		args:   map[string]any{"command": "pwd"},
		status: agent.ToolStatusRunning,
	})
	if line := stripChatANSI(toolStatusLine(running)); line != `Bash("pwd")` {
		t.Fatalf("running tool status line = %q, want command label", line)
	}
	prefix, _ := renderEntry(running)
	if prefix != "  "+chatToolRunningStyle.Render("•")+" " {
		t.Fatalf("running tool prefix = %q, want running-styled marker", prefix)
	}
}

func TestChatToolGroupStatusOmitsResultCounts(t *testing.T) {
	entry := newChatEntry(chatEntry{
		role:   "tool_group",
		label:  "Tool calls (3)",
		status: agent.ToolStatusFailed,
		tools: []chatEntry{
			newChatEntry(chatEntry{role: "tool", status: agent.ToolStatusDone}),
			newChatEntry(chatEntry{role: "tool", status: agent.ToolStatusDone}),
			newChatEntry(chatEntry{role: "tool", status: agent.ToolStatusFailed}),
		},
	})

	line := stripChatANSI(toolGroupStatusLine(entry))
	for _, word := range []string{"succeeded", "failed", "done", "in 3s", "3s"} {
		if strings.Contains(line, word) {
			t.Fatalf("group status = %q, should not show status word or elapsed %q", line, word)
		}
	}
	if line != "Used 3 tools" {
		t.Fatalf("group status = %q, want action summary", line)
	}
}

func TestChatToolGroupStatusShowsAllSuccessCount(t *testing.T) {
	entry := newChatEntry(chatEntry{
		role:   "tool_group",
		label:  "Tool calls (2)",
		status: agent.ToolStatusDone,
		tools: []chatEntry{
			newChatEntry(chatEntry{role: "tool", status: agent.ToolStatusDone}),
			newChatEntry(chatEntry{role: "tool", status: agent.ToolStatusDone}),
		},
	})

	line := stripChatANSI(toolGroupStatusLine(entry))
	if strings.Contains(line, "succeeded") || strings.Contains(line, "done") {
		t.Fatalf("group status = %q, should not show success count or done", line)
	}
	if line != "Used 2 tools" {
		t.Fatalf("group status = %q, want action summary", line)
	}
}

func TestChatToolGroupStatusRecomputesCachedLabel(t *testing.T) {
	entries := groupCompletedToolEntries([]chatEntry{
		newChatEntry(chatEntry{
			role:   "tool_group",
			label:  "Ran 1 command",
			status: agent.ToolStatusDone,
			tools: []chatEntry{
				newChatEntry(chatEntry{role: "tool", detail: "bash", status: agent.ToolStatusDone}),
			},
		}),
		newChatEntry(chatEntry{
			role:   "tool",
			detail: "bash",
			status: agent.ToolStatusDone,
		}),
	})

	if len(entries) != 1 || entries[0].role != "tool_group" {
		t.Fatalf("entries = %#v, want regrouped tool group", entries)
	}
	if line := stripChatANSI(toolGroupStatusLine(entries[0])); line != "Ran 2 commands" {
		t.Fatalf("group status = %q, want recomputed action summary", line)
	}
}

func TestChatToolOutputRendersUnifiedDiff(t *testing.T) {
	diff := strings.Join([]string{
		"diff --git a/file.go b/file.go",
		"index 1111111..2222222 100644",
		"--- a/file.go",
		"+++ b/file.go",
		"@@ -1,3 +1,3 @@",
		" package main",
		"-var old = true",
		"+var newer = true",
	}, "\n")
	m := transcript{
		wordWrap: true,
		entries: []chatEntry{{
			role:    "tool",
			detail:  "bash",
			args:    map[string]any{"command": "git diff"},
			status:  agent.ToolStatusDone,
			content: diff,
		}},
	}

	chat := chatModel{transcript: m, layout: newLayout(101, 24)}
	preview := stripChatANSI(strings.Join(toolPreview(m.entries[0], 100), "\n"))
	if !strings.Contains(preview, "-var old = true") || !strings.Contains(preview, "+var newer = true") {
		t.Fatalf("diff reduced to a single output row: %q", preview)
	}
	chat.openToolView()
	rendered := chat.View()
	body := stripChatANSI(rendered)
	if !strings.Contains(body, "diff --git a/file.go b/file.go") ||
		!strings.Contains(body, "-var old = true") ||
		!strings.Contains(body, "+var newer = true") {
		t.Fatalf("rendered diff missing expected lines: %q", body)
	}
	if !looksLikeUnifiedDiff(diff) {
		t.Fatal("diff output should be detected as a unified diff")
	}
}

func TestChatToolOutputHidesInternalTruncationMarker(t *testing.T) {
	entry := chatEntry{
		role:    "tool",
		detail:  "bash",
		status:  agent.ToolStatusDone,
		content: "head\n\n[tool output truncated: showing first ~10 tokens and last ~10 tokens; omitted ~25 tokens. Use a narrower command, line range, or search query if more detail is needed.]\n\ntail",
	}

	rendered := stripChatANSI(strings.Join(toolPreview(entry, 80), "\n"))
	if strings.Contains(rendered, "tool output truncated") || strings.Contains(rendered, "omitted ~25 tokens") {
		t.Fatalf("internal truncation marker should be hidden from tool output: %q", rendered)
	}
	if !strings.Contains(rendered, "ctrl+o") || !strings.Contains(rendered, "tail") {
		t.Fatalf("tool output should show the tail and how to see more: %q", rendered)
	}
}

func TestChatRenderTranscriptCachesImmutableEntries(t *testing.T) {
	m := transcript{
		wordWrap: true,
		entries: []chatEntry{
			newChatEntry(chatEntry{role: "assistant", content: "**hello**"}),
		},
	}

	_ = m.renderTranscript(80)
	if len(m.entries[0].renderLines) == 0 {
		t.Fatal("rendered entry lines should be cached")
	}

	m.entries[0].renderLines = []string{"cached line"}
	if got := stripChatANSI(m.renderTranscript(80)); !strings.Contains(got, "cached line") {
		t.Fatalf("render should reuse cached lines for unchanged entry: %q", got)
	}
}

func TestHistoryWrapChangeInvalidatesCachedLines(t *testing.T) {
	tr := transcript{entries: []chatEntry{newChatEntry(chatEntry{role: "assistant", content: "**hello**"})}}
	l := newLayout(80, 20)
	m := chatModel{transcript: tr, layout: l}
	m.state.WordWrap = true
	m.openHistory("pgup")
	if strings.Contains(strings.Join(m.transcript.history.lines, "\n"), "**hello**") {
		t.Fatal("expected rendered Markdown")
	}
	m.state.WordWrap = false
	m.openHistory("pgup")
	if !strings.Contains(strings.Join(m.transcript.history.lines, "\n"), "**hello**") {
		t.Fatal("history reused Markdown after disabling wrap")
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

func TestChatCompletedCodeBlockSurvivesLaterStreamingRender(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)

	var m transcript
	l := newLayout(80, 24)
	state := State{Preferences: Preferences{WordWrap: true}}
	m.live.answer = "```go\npackage main\n"
	m.reflow(state, l)
	if got := strings.Join(m.live.lines, "\n"); strings.TrimSpace(got) != "package main" || len(m.live.codeBlocks) != 0 {
		t.Fatalf("open fence should stream plain code without caching, got %q", got)
	}
	m.live.answer += "```\n"
	m.reflow(state, l)
	if len(m.live.codeBlocks) != 1 {
		t.Fatalf("completed block cache entries = %d, want 1", len(m.live.codeBlocks))
	}
	for key := range m.live.codeBlocks {
		m.live.codeBlocks[key] = "\x1b[31mcached code\x1b[0m"
	}
	m.live.answer += "continued response"
	m.reflow(state, l)
	if got := stripChatANSI(strings.Join(m.live.lines, "\n")); !strings.Contains(got, "cached code") {
		t.Fatalf("later streamed content should reuse completed block highlighting: %q", got)
	}
}

func TestChatScrollbackPreservesLogicalLines(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)

	const prose = "This paragraph extends past the terminal edge."
	const code = "func example() {\n    println(\"a long line of code that must stay intact\")\n}"
	const command = "go test -count=1 -run TestChatScrollbackPreservesLogicalLines ./cmd/tui/chat"
	const answer = "**" + prose + "**\n\n```go\n" + code + "\n```\n\n```\n" + command + "\n```"
	const rendered = prose + "\n\n" + code + "\n\n" + command

	for _, tc := range []struct {
		name  string
		state State
		want  string
	}{
		{"markdown", State{Preferences: Preferences{WordWrap: true, HideThinking: true}}, rendered},
		{"plain", State{SessionState: SessionState{SuppressThinking: true}}, answer},
		{"thinking", State{Preferences: Preferences{WordWrap: true}}, prose + "\n" + rendered},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// The tool viewer holds the exact output queued for terminal scrollback.
			m := transcript{toolView: &toolViewer{}}
			m.live.answer, m.live.thinking = answer, prose
			l := newLayout(32, 12)
			m.reflow(tc.state, l)
			if strings.Contains(stripChatANSI(strings.Join(m.live.lines, "\n")), command) {
				t.Fatal("live preview did not wrap the command")
			}
			m.flush(tc.state, l)
			if len(m.committed) != 1 || stripChatANSI(m.committed[0]) != tc.want+"\n" {
				t.Fatalf("scrollback = %q, want %q", m.committed, tc.want+"\n")
			}
			if m.lastAnswer != answer {
				t.Fatalf("/copy source changed to %q", m.lastAnswer)
			}
		})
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
	lines := m.completionLines(s, newLayout(81, 24))
	if len(lines) == 0 {
		t.Fatal("matched mid-line /rel should show the completion dropdown")
	}
	if got := strings.Join(lines, " "); !strings.Contains(got, "/release-notes") {
		t.Fatalf("dropdown missing /release-notes: %q", got)
	}

	m.input = []rune("draft notes with /zzz")
	if lines := m.completionLines(s, newLayout(81, 24)); len(lines) != 0 {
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
