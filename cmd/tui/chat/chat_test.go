package chat

import (
	"context"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

func testTurn(t *testing.T) *turn {
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	return &turn{ctx: ctx, parent: t.Context(), cancel: cancel}
}

func TestLateAllocationAfterAnotherTurn(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(100, 20)}
	m.exec = func(_ context.Context, in Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		return Reply{
			State: SessionState{Model: "writer"},
			RefreshAllocation: func(context.Context) func() SessionState {
				return func() SessionState {
					if in.Text == "first" {
						t.Fatal("applied a stale allocation for the same model")
					}
					return SessionState{Model: "writer", Context: 64 << 10}
				}
			},
		}, nil
	}
	_, first := m.Update(m.start(Input{Text: "first"})())
	late := first()
	_, second := m.Update(m.start(Input{Text: "second"})())
	m.Update(late)
	m.Update(second())
	if m.state.Context != 64<<10 {
		t.Fatalf("context = %d, want the second turn's 64K", m.state.Context)
	}
}

func TestApprovalStopsOrDeniesWithoutRunning(t *testing.T) {
	for _, key := range []string{"esc", "n", "y"} {
		ctx, cancel := context.WithCancel(context.Background())
		msg := approvalMsg{answer: make(chan agent.Approval, 1)}
		msg.req.AddToolCall("1", "bash", "", map[string]any{"command": "echo \x1b[2J text"})
		m := chatModel{overlay: overlay{approval: newApprovalPrompt(msg)}, turn: &turn{ctx: ctx, parent: t.Context(), cancel: cancel}, layout: newLayout(65, 15)}
		if text := stripChatANSI(m.View()); strings.Contains(text, "\x1b") || !strings.Contains(text, "Allow this action?") {
			t.Fatalf("approval = %q", text)
		}
		if key == "esc" {
			m.key(tea.KeyMsg{Type: tea.KeyEsc})
			if ctx.Err() == nil || len(msg.answer) != 0 {
				t.Fatal("escape did not cancel")
			}
		} else {
			m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(key)})
			select {
			case a := <-msg.answer:
				if a.Allowed() != (key == "y") || (a.Decision == agent.DenyAndContinue) != (key == "n") {
					t.Errorf("%s yielded %+v", key, a)
				}
			default:
				t.Fatal("approval did not return a decision")
			}
		}
		cancel()
	}
}

func TestFolderTrustPrompt(t *testing.T) {
	p := newApprovalPrompt(approvalMsg{trustDir: `C:\new\project`})
	if view := strings.Join(p.lines(80, 24), "\n"); !strings.Contains(view, `C:\new\project`) {
		t.Fatalf("unexpected prompt:\n%s", view)
	}
	for key, want := range map[string]bool{"1": false, "2": true, "n": false, "y": true} {
		if got := p.choose(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(key)}); got == nil || got.Allowed() != want {
			t.Errorf("%q = %+v, want trusted %t", key, got, want)
		}
	}
	if got := p.choose(tea.KeyMsg{Type: tea.KeyEnter}); got == nil || got.Allowed() {
		t.Errorf("enter = %+v, want untrusted", got)
	}
}

func TestApprovalSelector(t *testing.T) {
	const scope = "bash\x00/project\x00go test"
	for _, tc := range []struct {
		name     string
		keys     []tea.KeyType
		want     string
		decision agent.ApprovalDecision
	}{
		{"once", nil, "› 1. Approve once", agent.ApproveOnce},
		{"remember", []tea.KeyType{tea.KeyDown}, "› 2. Always allow this command", agent.ApproveScopes{scope}},
		{"deny", []tea.KeyType{tea.KeyUp}, "› 3. Deny", agent.DenyAndContinue},
		{"wrap", []tea.KeyType{tea.KeyLeft, tea.KeyTab}, "› 1. Approve once", agent.ApproveOnce},
	} {
		t.Run(tc.name, func(t *testing.T) {
			msg := approvalMsg{answer: make(chan agent.Approval, 1)}
			msg.req.AddToolCall("a", "bash", scope, map[string]any{"command": "go test"})
			m := chatModel{layout: newLayout(60, 16), turn: testTurn(t), composer: composer{draft: draft{input: []rune("draft")}}}
			m.Update(msg)
			m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("2"), Paste: true})
			for _, k := range tc.keys {
				m.key(tea.KeyMsg{Type: k})
			}
			view := stripChatANSI(m.View())
			if !strings.Contains(view, tc.want) || !strings.Contains(view, "go test") || !strings.Contains(view, "│ draft") || len(msg.answer) != 0 {
				t.Fatalf("unexpected prompt:\n%s", view)
			}
			m.key(tea.KeyMsg{Type: tea.KeyEnter})
			select {
			case result := <-msg.answer:
				if !reflect.DeepEqual(result.Decision, tc.decision) {
					t.Fatalf("decision = %#v, want %#v", result.Decision, tc.decision)
				}
			default:
				t.Fatal("Enter did not resolve the request")
			}
		})
	}
}

func TestComposerHistoryPasteAndCompletion(t *testing.T) {
	m := chatModel{state: State{SessionState: SessionState{Commands: Catalog{{Name: "/help"}, {Name: "/model"}, {Name: "/reviewer"}}}}, layout: newLayout(40, 12)}
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("/rev")})
	m.key(tea.KeyMsg{Type: tea.KeyTab})
	if string(m.composer.input) != "/reviewer" {
		t.Fatal("command completion failed")
	}
	m.composer.reset()
	text := strings.Repeat("first\n", 20)
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(text), Paste: true})
	if len(m.composer.inputPastedTexts) != 1 || strings.TrimSpace(m.composer.expandPastedTextPlaceholders(string(m.composer.input))) != strings.TrimSpace(text) {
		t.Fatal("paste did not round trip")
	}
	m.composer.reset()
	m.composer.addPromptHistory("prior")
	m.composer.insertInputRunes([]rune("draft"))
	m.key(tea.KeyMsg{Type: tea.KeyUp})
	if string(m.composer.input) != "prior" {
		t.Error("history did not restore prior prompt")
	}
	m.key(tea.KeyMsg{Type: tea.KeyDown})
	if string(m.composer.input) != "draft" {
		t.Error("history lost the draft")
	}
}

func TestComposerShiftEnter(t *testing.T) {
	// Exercise the terminal decoder. Bubble Tea v1 has no KeyShiftEnter.
	const kitty, xterm = "\x1b[13;2u", "\x1b[27;2;13~"
	for _, tc := range []struct {
		name, input, want string
	}{
		{"idle", "first" + kitty + "second" + xterm + "third", "first\nsecond\nthird"},
		{"kitty", "a\x1b[106;5ub\x1b[13;3uc\x1b[13;66ud", "a\nb\nc\nd"},
		{"running", "a" + xterm + "b" + kitty + "c\nd\x1b\re", "a\nb\nc\nd\ne"},
		{"paste", "\x1b[200~" + kitty + "\x1b[201~", kitty},
		{"approval", kitty + xterm + "\x1b[13;3u", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			m := &chatModel{ctx: ctx, layout: newLayout(60, 14)}
			if tc.name == "running" || tc.name == "approval" {
				m.turn = testTurn(t)
			}
			if tc.name == "approval" {
				m.overlay.approval = newApprovalPrompt(approvalMsg{answer: make(chan agent.Approval, 1)})
			}
			worker := m.turn
			reader, writer, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer reader.Close()
			defer writer.Close()
			if _, err := writer.WriteString(tc.input + "\x18"); err != nil {
				t.Fatal(err)
			}
			program := tea.NewProgram(m, tea.WithContext(ctx), tea.WithoutRenderer(), tea.WithoutSignalHandler(),
				tea.WithInput(&keyInput{File: reader, kitty: true}), tea.WithFilter(func(_ tea.Model, msg tea.Msg) tea.Msg {
					if k, ok := msg.(tea.KeyMsg); ok && k.Type == tea.KeyCtrlX {
						return tea.Quit()
					}
					return msg
				}))
			if _, err := program.Run(); err != nil {
				t.Fatal(err)
			}
			if got := string(m.composer.input); got != tc.want || m.turn != worker {
				t.Fatalf("draft = %q, want %q with the original turn", got, tc.want)
			}
			if tc.name == "approval" && m.overlay.approval == nil {
				t.Fatal("Shift+Enter approved a tool")
			}
		})
	}
}

func TestPickerShowsOneSetOfShortcuts(t *testing.T) {
	picker := tui.NewModelSelectorModel("Select a model", []tui.SelectItem{{Name: "writer:cloud"}}, "", "")
	m := chatModel{layout: newLayout(80, 24), overlay: overlay{picker: &picker}}
	if got := strings.Count(m.View(), "esc cancel"); got != 1 {
		t.Errorf("picker repeated the shortcut guide %d times", got)
	}
}

func TestContextInFooter(t *testing.T) {
	for _, tc := range []struct {
		tokens int
		want   string
	}{
		{512, "512"},
		{8192, "8K"},
		{131072, "128K"},
		{1048576, "1M"},
		{1572864, "1.5M"},
		{2097152, "2M"},
	} {
		m := chatModel{
			state:      State{SessionState: SessionState{Model: "writer:cloud", Permissions: &agent.ApprovalState{}, Reviewer: "reviewer:cloud", Context: tc.tokens}},
			transcript: transcript{tokens: tc.tokens / 4}, layout: newLayout(110, 24),
		}
		m.state.Permissions.SetMode(agent.ApprovalModeAuto)
		view := stripChatANSI(m.View())
		footer := view[strings.LastIndex(view, "\n")+1:]
		if !strings.Contains(footer, "25% of "+tc.want+" ") {
			t.Errorf("context %d, got footer %q", tc.tokens, footer)
		}
	}
}

func TestAutoFooterFollowsReviewerAvailability(t *testing.T) {
	for _, tc := range []struct {
		name              string
		mode              agent.ApprovalMode
		pending, approval bool
		reviewer, want    string
	}{
		{name: "cold Auto", mode: agent.ApprovalModeAuto, pending: true, want: "auto"},
		{name: "loaded without eligible reviewer", mode: agent.ApprovalModeAuto, want: "ask"},
		{name: "approval during warmup", mode: agent.ApprovalModeAuto, pending: true, approval: true, want: "ask"},
		{name: "available", mode: agent.ApprovalModeAuto, reviewer: "writer", want: "auto (writer)"},
		{name: "explicit Ask", mode: agent.ApprovalModeReview, pending: true, want: "ask"},
		{name: "explicit Full", mode: agent.ApprovalModeFull, pending: true, want: "full"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := newLayout(100, 20)
			state := State{SessionState: SessionState{
				Model: "writer", Context: 8192, Permissions: &agent.ApprovalState{},
				ReviewerPending: tc.pending, Reviewer: tc.reviewer,
			}}
			state.Permissions.SetMode(tc.mode)
			want := "writer  ·  " + tc.want + "  ·  0% of 8K"
			if got := stripChatANSI(l.footer(state, &transcript{}, false, tc.approval)); !strings.HasPrefix(got, want) {
				t.Fatalf("footer = %q, want prefix %q", got, want)
			}
		})
	}
}

func TestPermissionFooterStyle(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.ANSI)
	defer lipgloss.SetColorProfile(profile)

	s := State{SessionState: SessionState{Model: "writer", Permissions: &agent.ApprovalState{}, Reviewer: "reviewer"}}
	for _, mode := range []agent.ApprovalMode{agent.ApprovalModeReview, agent.ApprovalModeAuto, agent.ApprovalModeFull} {
		s.Permissions.SetMode(mode)
		footer := newLayout(80, 24).footer(s, &transcript{}, false, false)
		if !strings.HasPrefix(footer, "\x1b[2mwriter  ·  "+mode.String()) {
			t.Errorf("expected a dim footer for %s, got %q", mode, footer)
		}
	}
}

func TestLoadEmptyModelResetsTranscript(t *testing.T) {
	m := chatModel{layout: newLayout(100, 20), turn: testTurn(t)}
	m.loadTranscript([]api.Message{{Role: "assistant", Content: "last answer"}})
	m.Update(doneMsg{reply: Reply{Result: Result{Action: Load(nil)}}})
	if m.transcript.lastAnswer != "" || len(m.transcript.entries) != 0 {
		t.Fatal("loading an empty model kept the previous transcript")
	}
}

func TestRunningComposerPreservesDraft(t *testing.T) {
	m := chatModel{layout: newLayout(55, 12), turn: testTurn(t), transcript: transcript{live: liveResponse{status: "Working…"}}}
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("my next prompt")})
	m.key(tea.KeyMsg{Type: tea.KeyLeft})
	paste := strings.Repeat("more\n", 20)
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(paste), Paste: true})
	if cmd := m.key(tea.KeyMsg{Type: tea.KeyEnter}); cmd != nil {
		t.Fatal("started a second turn while streaming")
	}
	for _, event := range []agent.Event{
		{Payload: &agent.ThinkingDelta{Thinking: "Thinking about this"}},
		{Payload: &agent.MessageDelta{Content: "A response"}},
		{Payload: &agent.ToolCallDetected{}},
		{Payload: &agent.ToolStarted{ToolName: "bash"}},
		{Payload: &agent.ToolOutput{Content: strings.Repeat("line\n", 80)}},
		{Payload: &agent.CompactionStarted{}},
	} {
		m.Update(event)
		if view := stripChatANSI(m.View()); !strings.Contains(view, "│ my next promp[") {
			t.Fatalf("%s lost the draft:\n%s", event.Type(), view)
		}
	}
	m.Update(doneMsg{})
	if got := m.composer.expandPastedTextPlaceholders(string(m.composer.input)); got != "my next promp"+paste+"t" {
		t.Fatalf("lost paste or cursor position: %q", got)
	}
}

func TestThinkingRowsAreStyledIndependently(t *testing.T) {
	profile := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(termenv.TrueColor)
	defer lipgloss.SetColorProfile(profile)

	m := chatModel{turn: testTurn(t), layout: newLayout(24, 12)}
	m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: strings.Repeat("abc", 21)}})
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "Normal answer"}})
	for _, width := range []int{24, 35} {
		m.Update(tea.WindowSizeMsg{Width: width, Height: 12})
		lines := m.transcript.live.lines
		if len(lines) < 3 || lines[len(lines)-2] != "" {
			t.Fatalf("missing blank line before the answer: %q", lines)
		}
		for _, line := range lines[:len(lines)-2] {
			if line != chatThinkingStyle.Render(ansi.Strip(line)) {
				t.Fatalf("thinking row depends on surrounding terminal style: %q", line)
			}
		}
		if got := lines[len(lines)-1]; got != "Normal answer" {
			t.Fatalf("answer picked up thinking style: %q", got)
		}
	}
}

func TestThinkingSettingsDuringTurn(t *testing.T) {
	worker := testTurn(t)
	state := State{Preferences: Preferences{HideThinking: true}, SessionState: SessionState{Model: "writer", Commands: Catalog{
		{Name: "/think", Resolve: func(name, arg string) Invocation {
			return ThinkingSettings(name, arg, []string{"show", "hide", "auto", "low", "high"})
		}},
	}}}
	m := chatModel{ctx: t.Context(), turn: worker, state: state, layout: newLayout(90, 24)}
	m.Update(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "already buffered"}})
	submit := func(cmd string) {
		m.composer.insertInputRunes([]rune(cmd))
		m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	}
	submit("/think")
	if view := stripChatANSI(m.View()); !strings.Contains(view, "Show thinking · off") || !strings.Contains(view, "Model effort · high") {
		t.Fatalf("thinking settings = %s", view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !strings.Contains(m.View(), "already buffered") || m.state.HideThinking {
		t.Fatal("picker did not update the current frame")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	submit("/think show")
	if !strings.Contains(m.View(), "already buffered") {
		t.Fatal("explicit show did not display the buffered reasoning")
	}
	submit("/think hide")
	submit("/think high")
	if strings.Contains(m.View(), "already buffered") || m.turn != worker || m.pendingEffort != "high" {
		t.Fatal("setting effort disturbed the display or current worker")
	}
	submit("/think")
	m.Update(approvalMsg{answer: make(chan agent.Approval, 1)})
	if m.overlay.picker != nil || m.overlay.approval == nil {
		t.Fatal("thinking picker concealed an approval")
	}
	m.Update(doneMsg{reply: Reply{State: state.SessionState}})
	got := make(chan Input, 1)
	m.exec = func(_ context.Context, in Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		got <- in
		return Reply{State: state.SessionState}, nil
	}
	m.Update(m.start(Input{Text: "next"})())
	if in := <-got; in.Text != "next" || in.ThinkingEffort != "high" || !m.state.HideThinking {
		t.Fatalf("next input = %+v, hide = %v", in, m.state.HideThinking)
	}
	m.state.SuppressThinking = true
	submit("/think show")
	if !m.state.HideThinking || !strings.Contains(m.notice, "--hidethinking") {
		t.Fatal("hard hide was overridden")
	}
}

func TestRunningSlashCompletionKeepsTheTurnAndDraft(t *testing.T) {
	worker := testTurn(t)
	m := chatModel{turn: worker, layout: newLayout(60, 11), state: State{SessionState: SessionState{
		Commands: Catalog{{Name: "/model"}, {Name: "/clear", Resolve: func(_, _ string) Invocation { return Work{} }}, {Name: "/copy", Resolve: func(_, _ string) Invocation {
			return Local{Run: func(Snapshot) Result { return Result{Action: CopyAnswer{}} }}
		}}},
	}}}
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "Still streaming"}})
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("/")})
	m.key(tea.KeyMsg{Type: tea.KeyDown})
	if view := stripChatANSI(m.View()); !strings.Contains(view, "› /clear") || !strings.Contains(view, "Still streaming") {
		t.Fatalf("missing completion or active reply:\n%s", view)
	}
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if m.turn != worker || worker.ctx.Err() != nil || string(m.composer.input) != "/clear" || m.notice == "" {
		t.Fatal("a blocked command must leave the draft and turn intact and explain why")
	}
	m.key(tea.KeyMsg{Type: tea.KeyCtrlU})
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("/copy")})
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if len(m.composer.input) != 0 || m.notice != "No response to copy" || m.turn != worker {
		t.Fatal("copy should use the previous completed answer without replacing the turn")
	}
}

func TestStreamingMarkdownAndComposerFitAfterResize(t *testing.T) {
	m := chatModel{state: State{Preferences: Preferences{WordWrap: true}}, layout: newLayout(88, 24), turn: testTurn(t)}
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: strings.Repeat("body\n", 50) + "```go\npackage"}})
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: " main\n```\n\n**Live tail**"}})
	for _, size := range []tea.WindowSizeMsg{{Width: 88, Height: 24}, {Width: 32, Height: 9}} {
		m.Update(size)
		view := stripChatANSI(m.View())
		if !strings.Contains(view, "```go\npackage main\n```") || !strings.Contains(view, "Live tail") ||
			!strings.Contains(view, "╭─") || !strings.Contains(view, "╰─") {
			t.Fatalf("missing live output or composer:\n%s", view)
		}
		lines := strings.Split(view, "\n")
		if len(lines) > size.Height {
			t.Fatalf("overflow at %+v:\n%s", size, view)
		}
		for _, line := range lines {
			if ansi.StringWidth(line) > size.Width {
				t.Fatalf("wrapped outside terminal: %q", line)
			}
		}
	}
}

func TestShortResponseKeepsInlineScrollbackOutsideTmux(t *testing.T) {
	var tr transcript
	l := newLayout(80, 20)
	if cmd := tr.event(agent.Event{Payload: &agent.MessageDelta{Content: "Reply"}}, State{}, l); cmd != nil {
		t.Fatal("a short answer switched terminal modes")
	}
	if cmd := tr.commandText("Command result", l); cmd == nil {
		t.Fatal("inline output was deferred until the end of the turn")
	}
}

func TestTmuxPreviewReturnsFromToolViewer(t *testing.T) {
	m := chatModel{turn: testTurn(t), layout: newLayout(80, 16), transcript: transcript{tmux: true}}
	m.transcript.user("Run the tests", m.layout)
	m.Update(agent.Event{Payload: &agent.ToolFinished{ToolName: "bash", Content: "passed", ToolStatus: agent.ToolStatusDone}})
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "Tests finished"}})
	m.composer.insertInputRunes([]rune("keep this draft"))
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	if view := stripChatANSI(m.View()); !strings.Contains(view, "Tool output") || strings.Contains(view, "Tests finished") {
		t.Fatal(view)
	}
	m.Update(tea.WindowSizeMsg{Width: 42, Height: 14})
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if cmd := m.transcript.commandText("Command result", m.layout); cmd != nil {
		t.Fatal("printed into native scrollback before leaving the preview")
	}
	view := stripChatANSI(m.View())
	for _, text := range []string{"Run the tests", "passed", "Command result", "Tests finished", "keep this draft"} {
		if strings.Count(view, text) != 1 {
			t.Fatalf("missing or duplicate %q after returning to the preview:\n%s", text, view)
		}
	}
	m.Update(doneMsg{})
	if len(m.transcript.committed) != 0 || strings.Contains(m.View(), "Tests finished") || !strings.Contains(m.View(), "keep this draft") {
		t.Fatal("completion left pending output or changed the draft")
	}
}

func TestStreamingScrollStaysAnchored(t *testing.T) {
	m := chatModel{layout: newLayout(80, 10), turn: testTurn(t)}
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\nten"}})
	m.key(tea.KeyMsg{Type: tea.KeyPgUp})
	if view := stripChatANSI(m.View()); !strings.HasPrefix(view, "one\n") {
		t.Fatal(view)
	}
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: "\nnew tail"}})
	if view := stripChatANSI(m.View()); !strings.HasPrefix(view, "one\n") || strings.Contains(view, "new tail") {
		t.Fatalf("scrolled text moved while reading:\n%s", view)
	}
	m.key(tea.KeyMsg{Type: tea.KeyPgDown})
	if view := stripChatANSI(m.View()); !strings.Contains(view, "new tail") {
		t.Fatalf("couldn't return to live text:\n%s", view)
	}
}

func TestFastStreamRetainsTextThroughToolBoundary(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	m := chatModel{ctx: ctx, layout: newLayout(74, 15)}
	m.exec = func(ctx context.Context, _ Input, sink agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		for _, event := range []agent.Event{
			{Payload: &agent.MessageDelta{Content: "Before the tool"}},
			{Payload: &agent.ToolCallDetected{}},
			{Payload: &agent.ToolStarted{ToolName: "read"}},
			{Payload: &agent.ToolFinished{ToolName: "read", Content: "file text", ToolStatus: agent.ToolStatusDone}},
		} {
			if err := sink.Emit(event); err != nil {
				return Reply{}, err
			}
		}
		for range 4096 {
			if err := sink.Emit(agent.Event{Payload: &agent.MessageDelta{Content: "ab"}}); err != nil {
				return Reply{}, err
			}
		}
		return Reply{}, nil
	}
	var program *tea.Program
	program = tea.NewProgram(&m, tea.WithContext(ctx), tea.WithoutRenderer(), tea.WithInput(strings.NewReader("")),
		tea.WithFilter(func(_ tea.Model, msg tea.Msg) tea.Msg {
			if _, ok := msg.(doneMsg); ok {
				go program.Quit()
			}
			return msg
		}))
	m.composer.input = []rune("start")
	go program.Send(tea.KeyMsg{Type: tea.KeyEnter})
	if _, err := program.Run(); err != nil {
		t.Fatal(err)
	}
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	if !strings.Contains(m.View(), "file text") || m.transcript.lastAnswer != strings.Repeat("ab", 4096) || m.turn != nil {
		t.Fatalf("entries %d, %d response bytes, running %v", len(m.transcript.entries), len(m.transcript.lastAnswer), m.turn != nil)
	}
}

func TestApprovalPagingAndBatchScopes(t *testing.T) {
	var msg approvalMsg
	msg.req.DeniedReview = &agent.ReviewDecision{Model: "reviewer", Rationale: "check this first"}
	msg.req.AddToolCall("a", "bash", "cmd", map[string]any{"command": strings.Repeat("line\n", 20) + "last line"})
	msg.req.AddToolCall("b", "write", "file", map[string]any{"path": "example.md"})
	msg.req.AddToolCall("c", "write", "file", map[string]any{"path": "example.md"})
	p := newApprovalPrompt(msg)
	view := func() string {
		lines := p.lines(40, 8)
		if len(lines) > 8 {
			t.Fatalf("overflows short terminal: %v", lines)
		}
		return stripChatANSI(strings.Join(lines, "\n"))
	}
	if before := view(); !strings.Contains(before, "check this first") || !strings.Contains(before, "pgup/pgdn") {
		t.Fatal(before)
	}
	for range 20 {
		p.choose(tea.KeyMsg{Type: tea.KeyPgDown})
	}
	if after := view(); !strings.Contains(after, "example.md") || !strings.Contains(after, "› 1. Approve once") {
		t.Fatal(after)
	}
	for range 20 {
		p.choose(tea.KeyMsg{Type: tea.KeyPgUp})
	}
	if !strings.Contains(view(), "check this first") {
		t.Fatal(view())
	}
	result := p.choose(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("2")})
	if result == nil {
		t.Fatal("missing decision")
	}
	scopes, _ := result.Decision.(agent.ApproveScopes)
	if strings.Join(scopes, ",") != "cmd,file" {
		t.Fatalf("%+v", result)
	}
	msg.req.AddToolCall("d", "home", "", nil)
	m := chatModel{state: State{SessionState: SessionState{Permissions: &agent.ApprovalState{}}}, overlay: overlay{approval: newApprovalPrompt(msg)}}
	m.key(tea.KeyMsg{Type: tea.KeyShiftTab})
	if m.overlay.approval == nil || len(m.overlay.approval.choices) != 2 || m.state.Permissions.AllGranted() {
		t.Fatal("unscoped confirmation was bypassed")
	}
}

func TestHiddenThinkingStaysPrivateWhenExpanded(t *testing.T) {
	state := State{SessionState: SessionState{SuppressThinking: true}}
	msgs := []api.Message{{Role: "assistant", Thinking: "private", Content: "previous answer"}}
	m := chatModel{layout: newLayout(80, 15), state: state, turn: testTurn(t)}
	m.loadTranscript(msgs)
	if m.transcript.lastAnswer != "previous answer" || len(m.transcript.entries) != 1 {
		t.Fatal("loaded transcript was not restored")
	}
	m.transcript.event(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "private"}}, m.state, m.layout)
	m.Update(doneMsg{reply: Reply{State: state.SessionState, Result: Result{Action: Preview{Request: api.ChatRequest{Messages: msgs}}}}})
	if strings.Contains(strings.Join(m.transcript.page.lines(80), "\n"), "private") || msgs[0].Thinking != "private" {
		t.Fatal("request display exposed thinking or mutated the model's messages")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	if strings.Contains(m.View(), "private") {
		t.Fatal("expanded transcript exposed thinking")
	}
}

func TestToolAndPreviewEscapeControlSequences(t *testing.T) {
	const payload = "abc\x1b[2J\a"
	m := chatModel{layout: newLayout(80, 15)}
	m.transcript.event(agent.Event{Payload: &agent.ToolFinished{ToolName: payload, Args: map[string]any{payload: payload}, Content: payload}}, m.state, m.layout)
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	lines := append(m.transcript.toolView.lines, promptDebugMessageLines(1, api.Message{Role: "tool", Content: payload, ToolName: payload, ToolCallID: payload}, 80)...)
	if strings.Contains(strings.Join(lines, "\n"), "\x1b[2J") || strings.Contains(strings.Join(lines, "\n"), "\a") {
		t.Fatal("untrusted terminal controls in transcript")
	}
}

func TestApprovalDetails(t *testing.T) {
	req := agent.ApprovalRequest{DeniedReview: &agent.ReviewDecision{Outcome: "deny", Risk: "high", Model: "reviewer", Rationale: "would replace files"}}
	req.AddToolCall("", "edit", "edit", map[string]any{"path": "example.go", "edits": []any{map[string]any{"oldText": "a", "newText": "ab"}}})
	req.AddToolCall("", "bash", "bash", map[string]any{"command": "pwd"})
	req.AddToolCall("", "skill", "skill", map[string]any{"name": "release-notes"})
	view := stripChatANSI(strings.Join(approvalLines(req, 80), "\n"))
	for _, want := range []string{"Auto review denied (high risk)", "would replace files", "path: example.go", "edits: 1 (old: 1 chars, new: 2 chars)", "$ pwd", "name: release-notes"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q in %s", want, view)
		}
	}
}

func TestReaderScrollAndQuitGuards(t *testing.T) {
	m := chatModel{layout: newLayout(64, 16), state: State{Preferences: Preferences{History: true}}}
	m.loadTranscript([]api.Message{{Role: "user", Content: "earlier prompt"}, {Role: "assistant", Content: strings.Repeat("paragraph\n", 100)}})
	m.key(tea.KeyMsg{Type: tea.KeyPgUp})
	initial := m.transcript.history.scroll
	m.scrollWheel(tea.MouseMsg{Type: tea.MouseWheelUp})
	if m.transcript.history.scroll != initial+3 {
		t.Fatalf("scroll = %d", m.transcript.history.scroll)
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	m.key(tea.KeyMsg{Type: tea.KeyUp})
	if string(m.composer.input) != "earlier prompt" {
		t.Fatal("could not recall loaded prompt")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if len(m.composer.input) == 0 {
		t.Fatal("draft cleared on first escape")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if len(m.composer.input) != 0 {
		t.Fatal("draft survived second escape")
	}
	if m.key(tea.KeyMsg{Type: tea.KeyCtrlD}) != nil || m.key(tea.KeyMsg{Type: tea.KeyCtrlD}) == nil {
		t.Fatal("quit guard failed")
	}
}

func TestHistoryRestoresPastedDraft(t *testing.T) {
	m := chatModel{layout: newLayout(60, 14)}
	m.composer.addPromptHistory("earlier prompt")
	paste := strings.Repeat("draft line\n", 12)
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(paste), Paste: true})
	m.key(tea.KeyMsg{Type: tea.KeyUp})
	m.key(tea.KeyMsg{Type: tea.KeyDown})
	in := m.composer.submission(string(m.composer.input))
	if got := in.Text; got != paste {
		t.Fatalf("recalling history lost pasted text: %q", got)
	}
}

func TestHistoryRestoresAttachmentAndCursor(t *testing.T) {
	var c composer
	c.addPromptHistory("prior")
	c.insertInputRunes([]rune("a[Image #1]b"))
	c.inputAttachments = []chatInputAttachment{{placeholder: "[Image #1]", kind: "image", data: api.ImageData("pixels")}}
	c.moveInputCursorHorizontal(-1)
	c.movePromptHistory(-1)
	if len(c.inputAttachments) != 0 {
		t.Fatal("recalled prompt inherited the draft's attachment")
	}
	c.movePromptHistory(1)
	c.insertInputRunes([]rune("x"))
	in := c.submission(string(c.input))
	if in.Text != "axb" || len(in.Images) != 1 || string(in.Images[0]) != "pixels" {
		t.Fatalf("restored input = %+v", in)
	}
}

func TestCancelBeforeApprovalIsDisplayed(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	m := chatModel{ctx: ctx, layout: newLayout(80, 20)}
	m.exec = func(ctx context.Context, _ Input, _ agent.EventSink, prompt agent.ApprovalPrompter) (Reply, error) {
		_, err := prompt.PromptApproval(ctx, agent.ApprovalRequest{})
		return Reply{}, err
	}
	queued := m.start(Input{Text: "test"})()
	if _, ok := queued.(approvalMsg); !ok {
		t.Fatalf("expected approval, got %T", queued)
	}
	// Bubble Tea can deliver Esc between reading the channel and Update.
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	_, wait := m.Update(queued)
	if m.overlay.approval != nil {
		t.Fatal("cancelled turn reopened its approval")
	}
	done, ok := wait().(doneMsg)
	if !ok || done.err != context.Canceled {
		t.Fatalf("missing cancellation: %+v", done)
	}
	m.Update(done)
	if m.turn != nil || !strings.Contains(m.transcript.renderTranscript(80), "Interrupted") {
		t.Fatal("interrupted turn did not return to idle")
	}
}

func TestLiveScrollCannotHideApproval(t *testing.T) {
	m := chatModel{layout: newLayout(80, 16), turn: testTurn(t)}
	m.loadTranscript([]api.Message{{Role: "user", Content: "previous prompt"}})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlHome})
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.AddToolCall("id", "bash", "scope", map[string]any{"command": "pwd"})
	m.Update(msg)
	if got := stripChatANSI(m.View()); !strings.Contains(got, "Allow this action?") {
		t.Fatalf("approval hidden behind history:\n%s", got)
	}
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	select {
	case a := <-msg.answer:
		if !a.Allowed() {
			t.Fatal("approval did not reach the turn")
		}
	default:
		t.Fatal("Enter did not reach the pending approval")
	}
}

func TestModelPickerRefreshKeepsFocus(t *testing.T) {
	m := chatModel{layout: newLayout(80, 24)}
	picker := Picker{
		Command: "/model", Title: "Select a model", Current: "local-a", Items: []tui.SelectItem{{Name: "local-a"}, {Name: "local-b"}},
		RefreshItems: func() ([]tui.SelectItem, error) {
			return []tui.SelectItem{{Name: "local-b"}, {Name: "local-a"}, {Name: "local-c"}}, nil
		},
	}
	refresh := picker.apply(&m)
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("local")})
	m.key(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(refresh())
	if item, ok := m.overlay.picker.SelectedItem(); !ok || item.Name != "local-b" || m.overlay.picker.Filter() != "local" || !strings.Contains(m.View(), "local-c") {
		t.Fatalf("refresh moved selection or reset the filter: %s", m.View())
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	late := picker.apply(&m)
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	Picker{Command: "/think", Title: "Thinking mode", Items: []tui.SelectItem{{Name: "auto"}}}.apply(&m)
	m.Update(late())
	if item, ok := m.overlay.picker.SelectedItem(); !ok || item.Name != "auto" {
		t.Fatalf("late model refresh replaced thinking options: %s", m.View())
	}
}

func TestCommandPresentation(t *testing.T) {
	s := State{SessionState: SessionState{Commands: Catalog{
		{Name: "/grade", Description: "Choose reviewer", Arguments: []string{"model", "default"}, Resolve: func(_, arg string) Invocation { return Work{Picker: arg == "model"} }},
		{Name: "/close", Resolve: func(_, _ string) Invocation {
			return Local{Run: func(Snapshot) Result { return Result{Action: Exit{}} }}
		}},
	}}}
	m := chatModel{state: s}
	m.composer.insertInputRunes([]rune("/grade mo"))
	if !m.composer.completeInput(s) || string(m.composer.input) != "/grade model" {
		t.Fatal("missing argument completion")
	}
	if !s.Commands.Resolve("/grade  model").(Work).Picker || s.Commands.Resolve("/grade model name").(Work).Picker {
		t.Fatal("only picker invocation should suppress progress")
	}
	m.composer.reset()
	m.composer.insertInputRunes([]rune("/close"))
	if _, ok := m.submit()().(tea.QuitMsg); !ok {
		t.Fatal("local quit alias was dispatched to the worker")
	}
}

func TestToolOutcomesSurviveHistoryGrouping(t *testing.T) {
	var tr transcript
	l := newLayout(96, 24)
	for _, e := range []agent.Event{
		{Payload: &agent.ToolFinished{ToolName: "bash", ToolStatus: agent.ToolStatusSkipped, Error: "Tool execution skipped because the run was canceled."}},
		{Payload: &agent.ToolFinished{ToolName: "bash", ToolStatus: agent.ToolStatusDenied, Error: "The user declined this action."}},
		{Payload: &agent.ToolFinished{ToolName: "read", ToolStatus: agent.ToolStatusDone, Content: "tool execution denied"}},
	} {
		tr.event(e, State{}, l)
	}
	if got := toolStatusLine(tr.entries[0]); !strings.Contains(got, "skipped") {
		t.Errorf("canceled call: %q", got)
	}
	m := chatModel{transcript: tr, layout: l}
	m.openHistory("pgup")
	got := stripChatANSI(m.View())
	if !strings.Contains(got, "Skipped a command, denied a command, and read a file") || strings.Contains(got, "Ran 1 command") {
		t.Errorf("incorrect tool summary: %s", got)
	}
}

func TestStreamFrameKeepsToolCallIdentity(t *testing.T) {
	worker := testTurn(t)
	worker.events = make(chan tea.Msg, 3)
	output := func(id, content string) agent.Event {
		return agent.Event{
			EventMetadata: agent.EventMetadata{RunID: "turn"},
			Payload:       &agent.ToolOutput{ToolCallID: id, ToolName: "bash", Content: content},
		}
	}
	first := output("a", "first ")
	second := output("a", "call")
	boundary := output("b", "second call")
	for _, event := range []agent.Event{first, second, boundary} {
		if err := worker.Emit(event); err != nil {
			t.Fatal(err)
		}
	}

	frame := worker.wait()().(streamFrame)
	got := frame.delta.Payload.(*agent.ToolOutput)
	if got.Content != "first call" || got.ToolCallID != "a" || frame.next != boundary {
		t.Fatalf("frame = %+v, boundary = %+v", got, frame.next)
	}
	if first.Payload.(*agent.ToolOutput).Content != "first " {
		t.Fatal("display batching mutated the event seen by other sinks")
	}
}

func TestCatalogAdditionDuringTurn(t *testing.T) {
	reads := 0
	command := Command{Name: "/inspect", Aliases: []string{"/i"}, Description: "Inspect this model", Resolve: func(name, arg string) Invocation {
		return Local{Run: func(s Snapshot) Result {
			reads++
			return Result{Text: name + " " + arg + " on " + s.Model}
		}}
	}}
	m := chatModel{state: State{SessionState: SessionState{Model: "writer", Commands: Catalog{command}}}, layout: newLayout(60, 12)}
	if bare, alias := m.state.slashNameCompletions("/"), m.state.slashNameCompletions("/i"); len(bare) != 1 || len(alias) != 2 || !strings.Contains(m.state.Snapshot().Help, "/inspect /i") {
		t.Fatal("catalog addition missing from help or completion")
	}
	m.composer.insertInputRunes([]rune("/i idle"))
	m.submit()
	worker := testTurn(t)
	m.turn = worker
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: strings.Repeat("answer\n", 30)}})
	m.composer.insertInputRunes([]rune("/i live"))
	m.submit()
	if m.turn != worker || worker.ctx.Err() != nil || reads != 2 || !strings.Contains(m.View(), "/inspect live on writer") {
		t.Fatal("alias did not show the snapshot result while overflowed")
	}
	m.Update(approvalMsg{answer: make(chan agent.Approval, 1)})
	if m.transcript.page != nil || m.overlay.approval == nil || !strings.Contains(m.View(), "Allow this action?") {
		t.Fatal("command output concealed a new approval")
	}
	m.Update(doneMsg{reply: Reply{State: m.state.SessionState}})
	var text []string
	for _, entry := range m.transcript.entries {
		if entry.role == "slash" {
			text = append(text, entry.content)
		}
	}
	if !slices.Equal(text, []string{"/inspect idle on writer", "/inspect live on writer"}) {
		t.Fatalf("command results in history = %q", text)
	}
}

func TestReviewerSelectionRespectsLatestPermissions(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*chatModel)
		want   agent.ApprovalMode
	}{
		{"default to auto", func(*chatModel) {}, agent.ApprovalModeAuto},
		{"explicit ask again", func(m *chatModel) { PermissionMode(agent.ApprovalModeReview).apply(m) }, agent.ApprovalModeReview},
		{"shift tab", func(m *chatModel) { m.key(tea.KeyMsg{Type: tea.KeyShiftTab}) }, agent.ApprovalModeFull},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := chatModel{state: State{SessionState: SessionState{Permissions: &agent.ApprovalState{}}}, layout: newLayout(80, 16), turn: testTurn(t)}
			tc.change(&m)
			next := m.state.SessionState
			next.Reviewer = "other"
			m.Update(doneMsg{reply: Reply{State: next, Result: Result{Action: ReviewerSelected{}}}})
			if m.state.Permissions.Mode() != tc.want || m.state.Reviewer != next.Reviewer {
				t.Fatalf("selected reviewer = %s, mode = %s", m.state.Reviewer, m.state.Permissions.Mode())
			}
		})
	}
}

func TestHistoryWithMultilineDraft(t *testing.T) {
	m := chatModel{layout: newLayout(88, 19)}
	m.loadTranscript([]api.Message{{Role: "user", Content: "first prompt"}, {Role: "assistant", Content: strings.Repeat("line in the answer\n", 60)}})
	const draft = "first draft line\nsecond draft line\nlast draft line"
	m.composer.insertInputRunes([]rune(draft))
	atStart := func(want bool) {
		t.Helper()
		view := stripChatANSI(m.View())
		if strings.Contains(view, "first prompt") != want || !strings.Contains(view, "last draft line") || strings.Count(view, "\n") >= m.layout.height {
			t.Fatalf("first row visible = %t expected:\n%s", want, view)
		}
	}
	m.key(tea.KeyMsg{Type: tea.KeyCtrlHome})
	atStart(true)
	m.Update(tea.WindowSizeMsg{Width: 38, Height: 13})
	atStart(true)
	m.Update(tea.MouseMsg{Type: tea.MouseWheelDown})
	atStart(false)
	m.Update(tea.MouseMsg{Type: tea.MouseWheelUp})
	atStart(true)
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 27})
	atStart(true)
	m.key(tea.KeyMsg{Type: tea.KeyPgDown})
	atStart(false)
	m.key(tea.KeyMsg{Type: tea.KeyPgUp})
	atStart(true)
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if m.transcript.history != nil || string(m.composer.input) != draft {
		t.Fatal("draft lost when returning from history")
	}
}

func TestShellOutcomesPreserveOutput(t *testing.T) {
	m := chatModel{layout: newLayout(100, 18)}
	for _, status := range []agent.ToolStatus{agent.ToolStatusFailed, agent.ToolStatusSkipped} {
		entry := &agent.ToolFinished{ToolName: "bash", ToolStatus: status, Args: map[string]any{"command": "echo partial"}, Content: "Error: " + string(status) + "\npartial output"}
		print := m.transcript.event(agent.Event{Payload: entry}, m.state, m.layout)
		if print == nil || !strings.Contains(toolStatusLine(m.transcript.entries[len(m.transcript.entries)-1]), string(status)) {
			t.Fatalf("missing %v shell outcome", status)
		}
	}
	m.openHistory("ctrl+home")
	if got := stripChatANSI(m.View()); !strings.Contains(got, "Ran a command with errors and skipped a command") {
		t.Fatal(got)
	}
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	if got := stripChatANSI(m.View()); strings.Count(got, "partial output") != 2 || !strings.Contains(got, "· failed") || !strings.Contains(got, "· skipped") {
		t.Fatal(got)
	}
}
