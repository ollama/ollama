package chat

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cmd/tui"
)

func testTurn(t *testing.T) *turn {
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	return &turn{ctx: ctx, parent: t.Context(), cancel: cancel}
}

// work runs the worker's half of a batch, not the clock.
func work(cmd tea.Cmd) tea.Msg {
	msg := cmd()
	if batch, ok := msg.(tea.BatchMsg); ok {
		return work(batch[len(batch)-1])
	}
	return msg
}

func (m *chatModel) askNow(msg approvalMsg) {
	m.typed = time.Time{}
	m.Update(msg)
	m.overlay.approval.shown.Store(1)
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
	_, first := m.Update(work(m.start(Input{Text: "first"})))
	late := first()
	_, second := m.Update(work(m.start(Input{Text: "second"})))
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
		m.overlay.approval.shown.Store(1)
		if text := stripChatANSI(m.shows()); strings.Contains(text, "\x1b") || !strings.Contains(text, "Run this command?") {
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
		{"once", nil, "▸ 1. Yes", agent.ApproveOnce},
		{"remember", []tea.KeyType{tea.KeyDown}, "▸ 2. Yes, and don’t ask again for this command", agent.ApproveScopes{scope}},
		{"deny", []tea.KeyType{tea.KeyUp}, "▸ 3. No", agent.DenyAndContinue},
		{"wrap", []tea.KeyType{tea.KeyLeft, tea.KeyTab}, "▸ 1. Yes", agent.ApproveOnce},
	} {
		t.Run(tc.name, func(t *testing.T) {
			msg := approvalMsg{answer: make(chan agent.Approval, 1)}
			msg.req.AddToolCall("a", "bash", scope, map[string]any{"command": "go test"})
			m := chatModel{layout: newLayout(60, 16), turn: testTurn(t), composer: composer{draft: draft{input: []rune("draft")}}}
			m.askNow(msg)
			m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("2"), Paste: true})
			for _, k := range tc.keys {
				m.key(tea.KeyMsg{Type: k})
			}
			view := stripChatANSI(m.shows())
			if !strings.Contains(view, tc.want) || !strings.Contains(view, "go test") || string(m.composer.input) != "draft" || len(msg.answer) != 0 {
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

func TestComposerCursorOnIndentedWrappedLine(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(80, 24)}
	text := "    " + strings.Repeat("a", 151)
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(text), Paste: true})
	m.shows() // Establish the editor width.
	m.key(tea.KeyMsg{Type: tea.KeyUp})
	if got, want := m.composer.inputCursor, len(text)-m.composer.width; got != want {
		t.Fatalf("up moved to %d, want %d", got, want)
	}
	m.key(tea.KeyMsg{Type: tea.KeyDown})
	if got := m.composer.inputCursor; got != len(text) {
		t.Fatalf("down moved to %d, want %d", got, len(text))
	}
}

func TestComposerVerticalCursorUsesDisplayColumns(t *testing.T) {
	for _, tc := range []struct {
		input string
		want  int
	}{
		{"abc   xyz", 3},   // Only one of the three spaces is dropped at the wrap.
		{"\tab\n1234", 1},  // A tab takes four columns.
		{"e\u0301x\n界", 3}, // The accent belongs to the first letter.
	} {
		c := composer{width: 6}
		c.insertInputRunes([]rune(tc.input))
		if !c.moveInputCursorVertical(-1) || c.inputCursor != tc.want {
			t.Errorf("up in %q moved to rune %d, want %d", tc.input, c.inputCursor, tc.want)
		}
	}
}

func TestComposerTerminalKeys(t *testing.T) {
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
		{"double escape", "\x1b\x1b", "original"},
		{"clear draft", "discard\x1b\x1b", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			m := &chatModel{ctx: ctx, layout: newLayout(60, 14)}
			if tc.name == "double escape" {
				m.loadTranscript([]api.Message{{Role: "user", Content: "original"}, {Role: "assistant", Content: "reply"}})
			}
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
	if got := strings.Count(m.shows(), "to close"); got != 1 {
		t.Errorf("picker repeated the shortcut guide %d times", got)
	}
}

func TestLoadEmptyModelResetsTranscript(t *testing.T) {
	m := chatModel{layout: newLayout(100, 20), turn: testTurn(t)}
	m.loadTranscript([]api.Message{{Role: "assistant", Content: "last answer"}})
	m.Update(doneMsg{reply: Reply{Result: Result{Action: Load(nil)}}})
	if m.transcript.lastAnswer != "" || len(m.transcript.blocks) != 0 {
		t.Fatal("loading an empty model kept the previous transcript")
	}
}

func TestRunningComposerPreservesDraft(t *testing.T) {
	m := chatModel{layout: newLayout(55, 12), turn: testTurn(t), transcript: transcript{live: liveResponse{status: "Working…"}}}
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("my next prompt")})
	m.key(tea.KeyMsg{Type: tea.KeyLeft})
	paste := strings.Repeat("more\n", 20)
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(paste), Paste: true})
	for _, event := range []agent.Event{
		{Payload: &agent.ThinkingDelta{Thinking: "Thinking about this"}},
		{Payload: &agent.MessageDelta{Content: "A response"}},
		{Payload: &agent.ToolCallDetected{}},
		{Payload: &agent.ToolStarted{ToolName: "bash"}},
		{Payload: &agent.ToolOutput{Content: strings.Repeat("line\n", 80)}},
		{Payload: &agent.CompactionStarted{}},
	} {
		m.Update(event)
		if view := stripChatANSI(m.shows()); !strings.Contains(view, "my next promp[") {
			t.Fatalf("%s lost the draft:\n%s", event.Type(), view)
		}
	}
	m.Update(doneMsg{})
	if got := m.composer.expandPastedTextPlaceholders(string(m.composer.input)); got != "my next promp"+paste+"t" {
		t.Fatalf("lost paste or cursor position: %q", got)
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
	if view := stripChatANSI(m.shows()); !strings.Contains(view, "Show thinking · off") || !strings.Contains(view, "Model effort · high") {
		t.Fatalf("thinking settings = %s", view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !strings.Contains(m.shows(), "already buffered") || m.state.HideThinking {
		t.Fatal("picker did not update the current frame")
	}
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlO})
	submit("/think show")
	if !strings.Contains(m.shows(), "already buffered") {
		t.Fatal("explicit show did not display the buffered reasoning")
	}
	submit("/think hide")
	submit("/think high")
	if strings.Contains(m.shows(), "already buffered") || m.turn != worker || m.pendingEffort != "high" {
		t.Fatal("setting effort disturbed the display or current worker")
	}
	submit("/think")
	m.Update(approvalMsg{answer: make(chan agent.Approval, 1)})
	if m.overlay.picker == nil || m.asking == nil {
		t.Fatal("a question took the keys meant for the picker")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	m.typed = time.Time{}
	if m.Update(askMsg{}); m.overlay.approval == nil {
		t.Fatal("closing the picker did not bring up the question")
	}
	m.Update(doneMsg{reply: Reply{State: state.SessionState}})
	got := make(chan Input, 1)
	m.exec = func(_ context.Context, in Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		got <- in
		return Reply{State: state.SessionState}, nil
	}
	m.Update(work(m.start(Input{Text: "next"})))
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
	if view := stripChatANSI(m.shows()); !strings.Contains(view, "▸ /clear") || !strings.Contains(view, "Still streaming") {
		t.Fatalf("missing completion or active reply:\n%s", view)
	}
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if m.turn != worker || worker.ctx.Err() != nil || len(m.composer.input) != 0 || len(m.queued) != 1 {
		t.Fatal("a command that has to wait must leave the turn alone and run after it")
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
		view := stripChatANSI(m.shows())
		if !strings.Contains(view, "Live tail") || !strings.Contains(view, "> ") {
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
	if !strings.Contains(m.shows(), "file text") || m.transcript.lastAnswer != strings.Repeat("ab", 4096) || m.turn != nil {
		t.Fatalf("%d response bytes, running %v", len(m.transcript.lastAnswer), m.turn != nil)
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
		lines := p.lines(40, 12)
		if len(lines) > 12 {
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
	if after := view(); !strings.Contains(after, "example.md") || !strings.Contains(after, "▸ 1. Yes") {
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

func TestLoadedConversationTakesContext(t *testing.T) {
	m := chatModel{state: State{SessionState: SessionState{Model: "qwen4", Context: 10000}}, layout: newLayout(80, 24)}
	long := strings.Repeat("word ", 2000)
	m.loadTranscript([]api.Message{{Role: "user", Content: long}, {Role: "assistant", Content: long}, {Role: "user", Content: "next"}})
	if m.sent[0].tokens != 0 || m.sent[1].tokens == 0 || m.transcript.tokens <= m.sent[1].tokens {
		t.Fatalf("before each message: %d, %d, in all %d", m.sent[0].tokens, m.sent[1].tokens, m.transcript.tokens)
	}
	if got := m.footer(60); strings.Contains(got, " 0%") {
		t.Fatalf("loaded conversation takes no room: %q", got)
	}
	m.loadTranscript(nil)
	if got := m.footer(60); !strings.Contains(got, " 0%") {
		t.Fatalf("empty conversation takes room: %q", got)
	}
}

func TestToggleThinkingAfterLoad(t *testing.T) {
	m := chatModel{layout: newLayout(80, 24)}
	m.transcript.size = m.layout
	m.state.HideThinking = true
	m.loadTranscript([]api.Message{{Role: "user", Content: "hi"}, {Role: "assistant", Content: "hello", Thinking: "considering reply"}})
	m.transcript.print()
	for i, want := range []int{0, 1, 0} {
		if i > 0 {
			m.key(tea.KeyMsg{Type: tea.KeyCtrlT})
		}
		if got := m.shown(); strings.Count(got, "considering reply") != want || strings.Count(got, "hello") != 1 {
			t.Fatalf("after %d toggles: %s", i, got)
		}
	}
}

func TestConfirmationsGoAway(t *testing.T) {
	m := chatModel{layout: newLayout(80, 24)}
	press := func(key tea.KeyType) noticeOver {
		if _, cmd := m.Update(tea.KeyMsg{Type: key}); cmd == nil || m.notice == "" {
			t.Fatalf("no timer for %q", m.notice)
		}
		return noticeOver{m.passed, m.notice}
	}
	first := press(tea.KeyCtrlT)
	press(tea.KeyCtrlT)
	last := press(tea.KeyCtrlT)
	if m.Update(first); m.notice != first.text {
		t.Fatal("an earlier timer cleared a newer notice")
	}
	if m.Update(last); m.notice != "" {
		t.Fatalf("%q stayed", m.notice)
	}
	last = press(tea.KeyCtrlO)
	m.notice = "Stopping…"
	if m.Update(last); m.notice != "Stopping…" {
		t.Fatal("a timer cleared a notice that has to stay")
	}
}

func TestHiddenThinkingStaysPrivateWhenExpanded(t *testing.T) {
	state := State{SessionState: SessionState{SuppressThinking: true}}
	msgs := []api.Message{{Role: "assistant", Thinking: "private", Content: "previous answer"}}
	m := chatModel{layout: newLayout(80, 15), state: state, turn: testTurn(t)}
	m.loadTranscript(msgs)
	if m.transcript.lastAnswer != "previous answer" || len(m.transcript.blocks) != 1 {
		t.Fatal("loaded transcript was not restored")
	}
	m.transcript.event(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "private"}}, m.state)
	m.Update(doneMsg{reply: Reply{State: state.SessionState, Result: Result{Action: Preview{Request: api.ChatRequest{Messages: msgs}}}}})
	if strings.Contains(strings.Join(m.transcript.page.lines(80), "\n"), "private") || msgs[0].Thinking != "private" {
		t.Fatal("request display exposed thinking or mutated the model's messages")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	if strings.Contains(m.shows(), "private") {
		t.Fatal("expanded transcript exposed thinking")
	}
}

func TestToolAndPreviewEscapeControlSequences(t *testing.T) {
	const payload = "abc\x1b[2J\a"
	m := chatModel{layout: newLayout(80, 15)}
	m.transcript.event(agent.Event{Payload: &agent.ToolFinished{ToolName: payload, Args: map[string]any{payload: payload}, Content: payload}}, m.state)
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	loaded := chatModel{layout: newLayout(80, 15), state: State{Preferences: Preferences{WordWrap: true}}}
	loaded.loadTranscript([]api.Message{{Role: "user", Content: payload}, {Role: "assistant", Content: payload}, {Role: "tool", ToolName: payload, Content: payload}})
	lines := append(m.transcript.all(80), loaded.transcript.all(80)...)
	lines = append(lines, promptDebugMessageLines(1, api.Message{Role: "tool", Content: payload, ToolName: payload, ToolCallID: payload}, 80)...)
	if strings.Contains(strings.Join(lines, "\n"), "\x1b[2J") || strings.Contains(strings.Join(lines, "\n"), "\a") {
		t.Fatal("untrusted terminal controls in transcript")
	}
}

func TestApprovalDetails(t *testing.T) {
	req := agent.ApprovalRequest{DeniedReview: &agent.ReviewDecision{Outcome: "deny", Risk: "high", Model: "reviewer", Rationale: "would replace files"}}
	req.AddToolCall("", "edit", "edit", map[string]any{"path": "example.go", "edits": []any{map[string]any{"old_text": "before", "new_text": "after"}}})
	req.AddToolCall("", "bash", "bash", map[string]any{"command": "pwd"})
	req.AddToolCall("", "skill", "skill", map[string]any{"name": "release-notes"})
	view := stripChatANSI(strings.Join(approvalBody(req, 80), "\n"))
	for _, want := range []string{"Auto review denied (high risk)", "would replace files", "example.go", "before", "after", "pwd", "release-notes"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q in %s", want, view)
		}
	}

	path := filepath.Join(t.TempDir(), "notes.txt")
	if err := os.WriteFile(path, []byte("before"), 0o644); err != nil {
		t.Fatal(err)
	}
	req = agent.ApprovalRequest{WorkingDir: "/elsewhere"}
	req.AddToolCall("", "write", "write", map[string]any{"path": path, "content": "after"})
	if title := approvalTitle(req); !strings.HasPrefix(title, "Replace ") {
		t.Errorf("an existing file by its full path: %q", title)
	}
}

func TestRecallAndQuitGuards(t *testing.T) {
	m := chatModel{layout: newLayout(64, 16), state: State{Preferences: Preferences{History: true}}}
	m.loadTranscript([]api.Message{{Role: "user", Content: "earlier prompt"}, {Role: "assistant", Content: strings.Repeat("paragraph\n", 100)}})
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

func TestImagePasteBeforeSubmit(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(80, 24)}
	m.state.MultiModal = true
	received := make(chan Input, 1)
	m.exec = func(_ context.Context, i Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		received <- i
		return Reply{}, nil
	}
	m.composer.insertInputRunes([]rune("describe"))
	// Deliver the results out of order without reading the host clipboard.
	m.key(tea.KeyMsg{Type: tea.KeyCtrlV})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlV})
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if m.turn != nil || len(m.queued) != 0 || m.notice != pastingImage {
		t.Fatal("submitted before the images arrived")
	}
	m.Update(imageMsg{placeholder: "[Image #2]", data: []byte("second")})
	if m.notice != pastingImage {
		t.Fatal("reported ready before the first image arrived")
	}
	m.Update(imageMsg{placeholder: "[Image #1]", data: []byte("first")})
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	select {
	case in := <-received:
		if in.Text != "describe" || len(in.Images) != 2 || string(in.Images[0]) != "first" || string(in.Images[1]) != "second" {
			t.Fatalf("sent %+v", in)
		}
	case <-time.After(time.Second):
		t.Fatal("prompt still blocked after both images arrived")
	}
}

func TestImagePasteStaysWithDraft(t *testing.T) {
	m := chatModel{ctx: t.Context(), turn: testTurn(t)}
	m.state.MultiModal = true
	m.composer.addPromptHistory("earlier")
	m.key(tea.KeyMsg{Type: tea.KeyCtrlV})
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if len(m.queued) != 0 {
		t.Fatal("queued an incomplete image")
	}
	m.key(tea.KeyMsg{Type: tea.KeyUp})
	m.Update(imageMsg{placeholder: "[Image #1]", data: []byte("pixels")})
	if string(m.composer.input) != "earlier" || len(m.composer.inputAttachments) != 0 {
		t.Fatal("image followed the cursor into history")
	}
	m.key(tea.KeyMsg{Type: tea.KeyDown})
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if in, _ := m.takeQueued(); len(in.Images) != 1 || string(in.Images[0]) != "pixels" {
		t.Fatalf("restored input = %+v", in)
	}
}

func TestDeletedAndFailedImagePastes(t *testing.T) {
	m := chatModel{ctx: t.Context()}
	m.state.MultiModal = true
	m.key(tea.KeyMsg{Type: tea.KeyCtrlV})
	m.key(tea.KeyMsg{Type: tea.KeyBackspace})
	m.composer.insertInputRunes([]rune("new draft"))
	m.Update(imageMsg{placeholder: "[Image #1]", data: []byte("deleted")})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlV})
	m.composer.insertInputRunes([]rune("!"))
	m.Update(imageMsg{placeholder: "[Image #2]", err: errNoClipboardImage})
	if got := string(m.composer.input); got != "new draft!" || m.composer.inputCursor != len(got) || len(m.composer.inputAttachments) != 0 {
		t.Fatalf("deleted or failed paste changed the draft: %+v", m.composer.draft)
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
	queued := work(m.start(Input{Text: "test"}))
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
	if m.turn != nil || !strings.Contains(m.shown(), "Stopped") {
		t.Fatal("interrupted turn did not return to idle")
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
	if item, ok := m.overlay.picker.SelectedItem(); !ok || item.Name != "local-b" || m.overlay.picker.Filter() != "local" || !strings.Contains(m.shows(), "local-c") {
		t.Fatalf("refresh moved selection or reset the filter: %s", m.shows())
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	late := picker.apply(&m)
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	Picker{Command: "/think", Title: "Thinking mode", Items: []tui.SelectItem{{Name: "auto"}}}.apply(&m)
	m.Update(late())
	if item, ok := m.overlay.picker.SelectedItem(); !ok || item.Name != "auto" {
		t.Fatalf("late model refresh replaced thinking options: %s", m.shows())
	}
}

func TestCommandPresentation(t *testing.T) {
	s := State{SessionState: SessionState{Commands: Catalog{
		{Name: "/grade", Description: "Choose reviewer", Arguments: []string{"model", "default"}, Resolve: func(_, arg string) Invocation { return Work{Opens: arg == "model"} }},
		{Name: "/close", Resolve: func(_, _ string) Invocation {
			return Local{Run: func(Snapshot) Result { return Result{Action: Exit{}} }}
		}},
	}}}
	m := chatModel{state: s}
	m.composer.insertInputRunes([]rune("/grade mo"))
	if !m.composer.completeInput(s) || string(m.composer.input) != "/grade model" {
		t.Fatal("missing argument completion")
	}
	if !s.Commands.Resolve("/grade  model").(Work).Opens || s.Commands.Resolve("/grade model name").(Work).Opens {
		t.Fatal("only picker invocation should suppress progress")
	}
	m.composer.reset()
	m.composer.insertInputRunes([]rune("/close"))
	if _, ok := m.submit()().(tea.QuitMsg); !ok {
		t.Fatal("local quit alias was dispatched to the worker")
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
	if bare, alias := m.state.slashNameCompletions("/"), m.state.slashNameCompletions("/i"); len(bare) != 1 || len(alias) != 2 {
		t.Fatal("catalog addition missing from completion")
	}
	m.composer.insertInputRunes([]rune("/i idle"))
	m.submit()
	worker := testTurn(t)
	m.turn = worker
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: strings.Repeat("answer\n", 30)}})
	m.composer.insertInputRunes([]rune("/i live"))
	m.submit()
	if m.turn != worker || worker.ctx.Err() != nil || reads != 2 || !strings.Contains(m.shown(), "/inspect live on writer") {
		t.Fatal("alias did not show the snapshot result while streaming")
	}
	m.askNow(approvalMsg{answer: make(chan agent.Approval, 1)})
	if m.transcript.page != nil || m.overlay.approval == nil {
		t.Fatal("command output concealed a new approval")
	}
	m.Update(doneMsg{reply: Reply{State: m.state.SessionState}})
	if got := m.shown(); strings.Count(got, "/inspect idle on writer") != 1 || strings.Count(got, "/inspect live on writer") != 1 {
		t.Fatalf("command results = %s", got)
	}
}

func TestAccountCommitWaitsForWorker(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(90, 18), turn: testTurn(t)}
	applied := false
	m.Update(accountMsg(func() SessionState {
		applied = true
		return SessionState{Model: "current", Reviewer: "available"}
	}))
	if applied {
		t.Fatal("account discovery touched the active worker's session")
	}
	m.Update(doneMsg{reply: Reply{State: SessionState{Model: "current"}}})
	if !applied || m.state.Reviewer != "available" {
		t.Fatal("account state was lost at turn completion")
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

func TestFooter(t *testing.T) {
	for _, tc := range []struct {
		state       SessionState
		mode        agent.ApprovalMode
		tokens      int
		notice      string
		left, right string
	}{
		{SessionState{Model: "qwen4"}, agent.ApprovalModeReview, 0, "", "", "⏸ ask   qwen4"},
		{SessionState{Model: "kimi:cloud", DefaultEffort: "max", Reviewer: "r"}, agent.ApprovalModeAuto, 0, "", "", "▶ auto   kimi cloud max"},
		{SessionState{Model: "kimi:cloud", DefaultEffort: "max", ThinkingEffort: "low", Reviewer: "r"}, agent.ApprovalModeAuto, 0, "Stopping…", "Stopping…", "▶ auto   kimi cloud low"},
		{SessionState{Model: "qwen4", ReviewerPending: true}, agent.ApprovalModeAuto, 0, "", "", "▶ auto   qwen4"},
		{SessionState{Model: "qwen4"}, agent.ApprovalModeAuto, 0, "", "", "⏸ ask   qwen4"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeFull, 750, "", "", "▶▶ full   qwen4  75%"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 0, "", "", "⏸ ask   qwen4   0%"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 4000, "", "", "⏸ ask   qwen4 100%"},
		{SessionState{Model: strings.Repeat("q", 60), Context: 1000}, agent.ApprovalModeReview, 0, "", "", "⏸ ask   " + strings.Repeat("q", 44) + "…   0%"},
		// A notice covers the mode, then the model, and the rest doesn't move.
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 30, strings.Repeat("n", 37), strings.Repeat("n", 37), "⏸ ask   qwen4   3%"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 30, strings.Repeat("n", 38), strings.Repeat("n", 38), "qwen4   3%"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 30, strings.Repeat("n", 48), strings.Repeat("n", 48), "3%"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 30, strings.Repeat("n", 70), strings.Repeat("n", 57) + "…", ""},
	} {
		tc.state.Permissions = &agent.ApprovalState{}
		tc.state.Permissions.SetMode(tc.mode)
		m := chatModel{state: State{SessionState: tc.state}, transcript: transcript{tokens: tc.tokens}, notice: tc.notice}
		got := stripChatANSI(m.footer(60))
		if want := "  " + tc.left + strings.Repeat(" ", 58-ansi.StringWidth(tc.left+tc.right)) + tc.right; got != want {
			t.Errorf("footer = %q, want %q", got, want)
		}
		for width := range 60 {
			if got := m.footer(width); ansi.StringWidth(got) > max(width, 8) {
				t.Errorf("wider than %d: %q", width, got)
			}
		}
	}
}

func TestFirstScreen(t *testing.T) {
	const hint = "Send a message (/? for help)"
	m := chatModel{ctx: t.Context(), layout: newLayout(60, 20), state: State{SessionState: SessionState{Dir: "/a/long/way/down/to/the/project"}}}
	m.loadTranscript(nil, m.header())
	if got := m.shown(); got != "  Ollama  /a/long/way/down/to/the/project" || !strings.Contains(stripChatANSI(m.shows()), hint) {
		t.Fatalf("header = %q\n%s", got, stripChatANSI(m.shows()))
	}
	m.layout = newLayout(30, 20)
	if got := m.shown(); ansi.StringWidth(got) > 30 || !strings.HasSuffix(got, "/project") {
		t.Fatalf("narrow header = %q", got)
	}
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("hi")})
	if strings.Contains(stripChatANSI(m.shows()), "Send") {
		t.Fatal("the hint stayed under what was typed")
	}
	m.composer.reset()
	m.sent = []sent{{}}
	if strings.Contains(stripChatANSI(m.shows()), "Send") {
		t.Fatal("the hint came back during a conversation")
	}
	Clear{}.apply(&m)
	if !strings.Contains(m.shown(), "Ollama") || !strings.Contains(stripChatANSI(m.shows()), "Send a message") {
		t.Fatal("a cleared conversation should start like a new one")
	}
}

// A question can wait behind a terminal that's slow to take what we write. A key
// must not answer it before the person could see it.
func TestApprovalWaitsUntilItIsOnScreen(t *testing.T) {
	out := &slowTerminal{open: make(chan struct{})}
	m := &chatModel{ctx: t.Context(), layout: newLayout(80, 24), turn: testTurn(t)}
	m.screen = newScreen(out, 80, 24, func() {})
	m.screen.open, m.measure = true, func() tea.Msg { return nil }
	answer := make(chan agent.Approval, 1)
	enter := func() bool {
		m.Update(tea.KeyMsg{Type: tea.KeyEnter})
		return len(answer) > 0
	}
	m.Update(frameMsg{})
	m.Update(approvalMsg{answer: answer})
	if m.overlay.approval == nil {
		t.Fatal("no question")
	}
	time.Sleep(answerAfter + 50*time.Millisecond)
	if enter() {
		t.Fatal("answered before a byte of it was written")
	}
	close(out.open)
	m.screen.drain()
	time.Sleep(2 * frameEvery)
	m.Update(frameMsg{})
	m.screen.drain()
	if enter() {
		t.Fatal("answered the moment it appeared")
	}
	time.Sleep(answerAfter + 50*time.Millisecond)
	if !enter() {
		t.Fatal("it can't be answered")
	}
}
