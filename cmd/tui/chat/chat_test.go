package chat

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"
	"unicode/utf8"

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
	m.overlay.approval.fits = true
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

// One character on the screen can be several runes.
func TestComposerKeysTakeWholeCharacters(t *testing.T) {
	for _, tc := range []struct{ character, backspace string }{
		{"👍🏽", ""},
		{"👨‍👩‍👧", ""},
		{"🇮🇳", ""},
		{"❤️", ""},
		{"e\u0301", "e"}, // Backspace takes an accent or a vowel sign first.
		{"कि", "क"},
		{"ทำ", "ท"}, // Unicode has the Thai and Lao vowel "am" as a letter.
		{"น้ำ", "น้"},
		{"ກຳ", "ກ"},
		{"ｶﾞ", "ｶ"},
		{"ی\u200c", "ی"}, // Persian writers type this joiner.
	} {
		m := chatModel{ctx: t.Context()}
		m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("a" + tc.character + "b")})
		var at []int
		for _, key := range []tea.KeyType{tea.KeyLeft, tea.KeyLeft, tea.KeyRight, tea.KeyLeft, tea.KeyDelete} {
			m.key(tea.KeyMsg{Type: key})
			at = append(at, m.composer.inputCursor)
		}
		after := 1 + utf8.RuneCountInString(tc.character)
		if want := []int{after, 1, after, 1, 1}; !slices.Equal(at, want) || string(m.composer.input) != "ab" {
			t.Errorf("%q: the cursor went to %d, want %d, and delete left %q", tc.character, at, want, string(m.composer.input))
		}

		m.composer.reset()
		m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("a" + tc.character)})
		m.key(tea.KeyMsg{Type: tea.KeyBackspace})
		if got, want := string(m.composer.input), "a"+tc.backspace; got != want {
			t.Errorf("%q: backspace left %q, want %q", tc.character, got, want)
		}
	}
}

// The two halves of a flag become one character when the space between them goes.
func TestComposerDeleteJoinsCharacters(t *testing.T) {
	for _, keys := range [][]tea.KeyType{
		{tea.KeyLeft, tea.KeyBackspace},
		{tea.KeyLeft, tea.KeyLeft, tea.KeyDelete},
	} {
		m := chatModel{ctx: t.Context()}
		m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("a\U0001F1EE \U0001F1F3b")})
		m.key(tea.KeyMsg{Type: tea.KeyLeft})
		for _, key := range keys {
			m.key(tea.KeyMsg{Type: key})
		}
		if got := string(m.composer.input); got != "a🇮🇳b" || m.composer.inputCursor != 3 {
			t.Errorf("%v left %q with the cursor at %d, want it after the flag, at 3", keys, got, m.composer.inputCursor)
		}
		m.key(tea.KeyMsg{Type: tea.KeyBackspace})
		if got := string(m.composer.input); got != "ab" {
			t.Errorf("%v and then backspace left %q, want %q", keys, got, "ab")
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

func TestThinkingLevelDuringTurn(t *testing.T) {
	worker := testTurn(t)
	state := State{SessionState: SessionState{Model: "writer", Commands: Catalog{
		{Name: "/think", Resolve: func(name, arg string) Invocation {
			return ThinkingLevel(name, arg, []string{"off", "low", "high"}, "low")
		}},
	}}}
	m := chatModel{ctx: t.Context(), turn: worker, state: state, layout: newLayout(90, 24)}
	submit := func(cmd string) {
		m.composer.insertInputRunes([]rune(cmd))
		m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	}
	submit("/think")
	if view := stripChatANSI(m.shows()); !strings.Contains(view, "\n    off\n  ▸ low (default)\n    high\n") {
		t.Fatalf("levels:\n%s", view)
	}
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.turn != worker || m.pendingEffort != "high" {
		t.Fatalf("picked %q", m.pendingEffort)
	}
	if submit("/think show"); m.pendingEffort != "high" || !strings.Contains(m.notice, "off, low, high") {
		t.Fatalf("effort = %q, notice = %q", m.pendingEffort, m.notice)
	}
	submit("/think")
	if view := stripChatANSI(m.shows()); !strings.Contains(view, "▸ high") {
		t.Fatalf("it doesn't start from what was picked:\n%s", view)
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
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
	if in := <-got; in.Text != "next" || in.ThinkingEffort != "high" {
		t.Fatalf("next input = %+v", in)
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
	if len(m.composer.input) != 0 || m.notice != "No response to copy." || m.turn != worker {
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
	if !strings.Contains(m.shown(), "file text") || m.transcript.lastAnswer != strings.Repeat("ab", 4096) || m.turn != nil {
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
	if before := view(); !strings.Contains(before, "check this first") || !strings.Contains(before, "PgUp/PgDn") {
		t.Fatal(before)
	}
	p.shown.Store(1) // The first page was written.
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
	if got := m.footer(60); !strings.Contains(got, "%") {
		t.Fatalf("loaded conversation takes no room: %q", got)
	}
	m.loadTranscript(nil)
	if got := m.footer(60); strings.Contains(got, "%") {
		t.Fatalf("empty conversation takes room: %q", got)
	}
}

func TestConfirmationsGoAway(t *testing.T) {
	m := chatModel{layout: newLayout(80, 24)}
	press := func() noticeOver {
		if _, cmd := m.Update(chatClipboardCopiedMsg{}); cmd == nil || m.notice != "Copied" {
			t.Fatalf("notice = %q, or no timer for it", m.notice)
		}
		return noticeOver{m.passed, m.notice}
	}
	first, last := press(), press()
	if m.Update(first); m.notice != first.text {
		t.Fatal("an earlier timer cleared a newer notice")
	}
	if m.Update(last); m.notice != "" {
		t.Fatalf("%q stayed", m.notice)
	}
	last = press()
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
	lines := append(m.transcript.all(newLayout(80, 24)), loaded.transcript.all(newLayout(80, 24))...)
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
	view := stripChatANSI(strings.Join(newApprovalPrompt(approvalMsg{req: req}).lines(80, 24), "\n"))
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
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if !m.back.on || string(m.composer.input) != "earlier prompt" {
		t.Fatal("double escape didn't edit the previous message")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	if m.back.on || len(m.composer.input) != 0 {
		t.Fatal("escape didn't cancel the edit")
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
	if m.Update(imageMsg{placeholder: "[Image #1]", data: []byte("first")}); m.notice != "Image ready" {
		t.Fatalf("notice = %q", m.notice)
	}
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
	if m.submit(); m.turn != nil || m.depart() == nil {
		t.Fatal("local quit alias was dispatched to the worker")
	}
}

// However fast an answer comes, it shows bit by bit.
func TestFastAnswerComesInFrames(t *testing.T) {
	worker := testTurn(t)
	worker.events = make(chan tea.Msg, 2000)
	for range cap(worker.events) {
		worker.events <- agent.Event{Payload: &agent.MessageDelta{Content: strings.Repeat("word ", 20)}}
	}
	if worker.wait()(); len(worker.events) == 0 {
		t.Fatal("the first frame waited for all of it")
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
		state  SessionState
		mode   agent.ApprovalMode
		tokens int
		notice string
		want   string
	}{
		{SessionState{Model: "qwen4"}, agent.ApprovalModeReview, 0, "", "ask   qwen4"},
		{SessionState{Model: "kimi:cloud", DefaultEffort: "max", Reviewer: "r"}, agent.ApprovalModeAuto, 0, "", "auto   kimi cloud max"},
		{SessionState{Model: "kimi:cloud", DefaultEffort: "max", ThinkingEffort: "low", Reviewer: "r"}, agent.ApprovalModeAuto, 0, "", "auto   kimi cloud low"},
		{SessionState{Model: "qwen4", ThinkingEffort: "false"}, agent.ApprovalModeReview, 0, "", "ask   qwen4 thinking off"},
		{SessionState{Model: "qwen4", ReviewerPending: true}, agent.ApprovalModeAuto, 0, "", "auto   qwen4"},
		{SessionState{Model: "qwen4"}, agent.ApprovalModeAuto, 0, "", "ask   qwen4"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeFull, 750, "", "full   qwen4   75%"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 0, "", "ask   qwen4"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 4000, "", "ask   qwen4   100%"},
		{SessionState{Model: strings.Repeat("q", 60), Context: 1000}, agent.ApprovalModeReview, 30, "", "ask   " + strings.Repeat("q", 53) + "…"},
		{SessionState{Model: "qwen4", Context: 1000}, agent.ApprovalModeReview, 30, "Copied", "ask   Copied"},
	} {
		tc.state.Permissions = &agent.ApprovalState{}
		tc.state.Permissions.SetMode(tc.mode)
		m := chatModel{state: State{SessionState: tc.state}, transcript: transcript{tokens: tc.tokens}, notice: tc.notice}
		if got := stripChatANSI(m.footer(60)); got != tc.want {
			t.Errorf("footer = %q, want %q", got, tc.want)
		}
		for width := range 60 {
			if got := m.footer(width); ansi.StringWidth(got) > max(width, 5) {
				t.Errorf("wider than %d: %q", width, got)
			}
		}
	}
	m := chatModel{state: State{SessionState: SessionState{Model: "qwen4"}}} // Without tools.
	if got := stripChatANSI(m.footer(60)); got != "qwen4" {
		t.Errorf("footer = %q", got)
	}
}

// The cursor is a whole cell, on a letter and after the last one, and also without colors.
func TestCursor(t *testing.T) {
	c := composer{draft: draft{input: []rune("hi"), inputCursorSet: true}}
	for at, want := range []string{">>> \x1b[7mh\x1b[0mi", ">>> h\x1b[7mi\x1b[0m", ">>> hi\x1b[7m \x1b[0m"} {
		c.inputCursor = at
		if got := c.box(newLayout(40, 20)); len(got) != 1 || got[0] != want {
			t.Errorf("at %d: %q, want %q", at, got, want)
		}
	}
	c = composer{draft: draft{input: []rune("👍🏽!"), inputCursorSet: true}}
	if got := c.box(newLayout(40, 20)); len(got) != 1 || got[0] != ">>> \x1b[7m👍🏽\x1b[0m!" {
		t.Errorf("on an emoji: %q", got)
	}
}

func TestFirstScreen(t *testing.T) {
	const hint = "Send a message (/? for help)"
	m := chatModel{ctx: t.Context(), layout: newLayout(60, 20), state: State{SessionState: SessionState{Dir: "/a/long/way/down/to/the/project"}}}
	m.loadTranscript(nil)
	if got := stripChatANSI(m.shows()); got != ">>> "+hint+"\n\n" {
		t.Fatalf("got %q", got)
	}
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("hi")})
	if strings.Contains(stripChatANSI(m.shows()), "Send") {
		t.Fatal("the hint stayed under what was typed")
	}
	m.composer.reset()
	m.turn = testTurn(t)
	if strings.Contains(stripChatANSI(m.shows()), "Send") {
		t.Fatal("the hint shows while Ollama works")
	}
	m.turn = nil
	m.send(draft{input: []rune("hi")})
	if strings.Contains(stripChatANSI(m.shows()), "Send") {
		t.Fatal("the hint came back after a message")
	}
	Clear{}.apply(&m)
	if m.shown() != "" || !strings.Contains(stripChatANSI(m.shows()), "Send a message") {
		t.Fatal("a cleared conversation should start like a new one")
	}
}

func TestApprovalWaitsForPicker(t *testing.T) {
	w := session{app: "tmux", width: 80, height: 24}.open(t)
	picker := Picker{Title: "Model", Items: []tui.SelectItem{{Name: "writer"}}}
	picker.apply(w.chatModel)
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.AddToolCall("1", "bash", "command", map[string]any{"command": "make"})
	w.update(msg)
	w.settle()
	if w.asking == nil || w.overlay.approval != nil {
		t.Fatal("approval interrupted the picker")
	}
	w.key(tea.KeyMsg{Type: tea.KeyEsc})
	w.update(askMsg{})
	picker.apply(w.chatModel)
	SystemPrompt("Be kind.").apply(w.chatModel)
	w.settle()
	if w.overlay.picker != nil || w.term.main != nil || !strings.Contains(strings.Join(w.term.text(), "\n"), "Run this command?") {
		t.Fatal("another overlay hid the approval")
	}
}

// A frame that has to ask the terminal something first doesn't have the question yet.
func TestApprovalWaitsForItsRows(t *testing.T) {
	w := session{app: "kitty", width: 80, height: 24}.open(t)
	w.state.HideThinking = true
	w.key(tea.KeyMsg{Type: tea.KeyCtrlT}) // Now what's on screen is drawn again.
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.AddToolCall("1", "bash", "command", map[string]any{"command": "make"})
	w.update(msg)
	question := w.overlay.approval
	for range 2 { // half of the frame, and then the rest
		w.do("frame")
		on := strings.Contains(strings.Join(w.term.text(), "\n"), "Run this command?")
		if shown := question.shown.Load() != 0; shown != on {
			t.Fatalf("on screen: %v, and an answer counts: %v", on, shown)
		}
		w.do("place")
	}
	if question.shown.Load() == 0 {
		t.Fatal("the question never came")
	}
}

// However short the window is, a question can't be answered unless it's there.
func TestApprovalInAShortWindow(t *testing.T) {
	for rows := 1; rows < 14; rows++ {
		w := openWindow(t, "tmux", 60, rows)
		msg := approvalMsg{answer: make(chan agent.Approval, 1)}
		msg.req.AddToolCall("1", "bash", "command", map[string]any{"command": "make one\nmake two\nmake three"})
		w.update(msg)
		for range 2 {
			w.do("frame")
			w.do("place")
		}
		text := strings.Join(w.term.text(), "\n")
		there := strings.Contains(text, "Run this command?") && strings.Contains(text, "make one") && strings.Contains(text, "▸ 1. Yes")
		if answers := w.overlay.approval.shown.Load() != 0; answers != there || rows >= 4 && !there {
			t.Fatalf("%d rows: it's there: %v, and an answer counts: %v\n%s", rows, there, answers, text)
		}
		if there && !strings.Contains(text, "make three") && !strings.Contains(text, "PgUp/PgDn") {
			t.Fatalf("%d rows: nothing says there's more\n%s", rows, text)
		}
	}
}

func TestApprovalAfterReview(t *testing.T) {
	w := openWindow(t, "tmux", 80, 10)
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.DeniedReview = &agent.ReviewDecision{Outcome: "deny", Risk: "high", Rationale: "Check this first."}
	msg.req.AddToolCall("1", "bash", "command", map[string]any{"command": "go test"})
	w.update(msg)
	w.settle()
	if page := strings.Join(w.term.text(), "\n"); !strings.Contains(page, "Auto review denied") || !strings.Contains(page, "go test") {
		t.Fatal(page)
	}
	w.resize(80, 6)
	w.settle()
	p := w.overlay.approval
	if p.shown.Load() != 0 {
		t.Fatal("the review alone started the approval timer")
	}
	w.key(tea.KeyMsg{Type: tea.KeyEnd})
	w.settle()
	if p.shown.Load() == 0 || !strings.Contains(strings.Join(w.term.text(), "\n"), "go test") {
		t.Fatal("couldn't page to the command")
	}
}

func TestApprovalAfterWriteError(t *testing.T) {
	w := session{app: "tmux", width: 80, height: 24}.open(t)
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.AddToolCall("1", "bash", "command", map[string]any{"command": "go test"})
	w.update(msg)
	r, out := io.Pipe()
	r.Close()
	w.screen.out = out
	w.frame()
	w.frame() // No changes since the failed write.
	if w.overlay.approval.shown.Load() != 0 {
		t.Fatal("counted a failed write as shown")
	}
	w.screen.out = w.term
	w.frame()
	if w.overlay.approval.shown.Load() == 0 || !strings.Contains(strings.Join(w.term.text(), "\n"), "go test") {
		t.Fatal("never retried the prompt")
	}
}

// A question that was seen can be pushed out by a new size. Then it has to show again first.
func TestApprovalInAWindowThatShrinks(t *testing.T) {
	w := openWindow(t, "tmux", 60, 14)
	msg := approvalMsg{answer: make(chan agent.Approval, 1)}
	msg.req.AddToolCall("1", "bash", "command", map[string]any{"command": "make"})
	w.update(msg)
	enter := func() bool {
		if p := w.overlay.approval; p.shown.Load() != 0 {
			p.shown.Store(1) // a while ago
		}
		w.key(tea.KeyMsg{Type: tea.KeyEnter})
		return len(msg.answer) > 0
	}
	w.settle()
	shown := w.overlay.approval.shown
	w.term.resize(60, 3)
	w.told.Height = 3
	if enter() { // There's no message about the new size yet.
		t.Fatal("answered before it showed in the new window")
	}
	shown.Store(1) // A frame for the old one can take a while.
	if enter() {
		t.Fatal("answered because it showed in the old window")
	}
	w.settle()
	if enter() {
		t.Fatalf("answered this:\n%s", strings.Join(w.term.text(), "\n"))
	}
	w.resize(60, 14)
	w.settle()
	if !enter() {
		t.Fatal("it can't be answered anymore")
	}
}

// What's found out about the session while a command runs is applied after it.
func TestAllocationDuringACommand(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(100, 20)}
	m.exec = func(context.Context, Input, agent.EventSink, agent.ApprovalPrompter) (Reply, error) {
		return Reply{State: SessionState{Model: "writer", Context: 64 << 10}}, nil
	}
	loaded := m.refreshAllocation(func(context.Context) func() SessionState {
		return func() SessionState { return SessionState{Model: "writer", Context: 8 << 10} }
	})
	done := work(m.start(Input{Text: "/system", Command: Work{Opens: true}}))
	m.Update(loaded())
	m.Update(done)
	if m.state.Context != 8<<10 {
		t.Fatalf("context = %d", m.state.Context)
	}
}

// A command can open a page after the person opened the full conversation.
func TestPageOverTheReader(t *testing.T) {
	w := session{app: "tmux", width: 60, height: 14}.open(t)
	w.turn = nil
	w.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	w.frame()
	SystemPrompt("Be kind.").apply(w.chatModel)
	w.frame()
	if text := strings.Join(w.term.text(), "\n"); w.term.main == nil || w.term.main.main != nil || !strings.Contains(text, "Be kind.") {
		t.Fatalf("not on one full screen:\n%s", text)
	}
	w.key(tea.KeyMsg{Type: tea.KeyEsc})
	w.settle()
	if text := strings.Join(w.term.text(), "\n"); w.term.main != nil || strings.Contains(text, "Full conversation") || strings.Count(text, ">>> the question") != 1 {
		t.Fatalf("after Esc:\n%s", text)
	}
}

// Some editors use the full screen, and others just print lines. Those stay.
func TestEditorThatPrints(t *testing.T) {
	for _, app := range []string{"kitty", "tmux", "VS Code", ""} {
		for _, prints := range []string{"", "1 line read\r\n2 written\r\nbye\r\n", "1 line read\r\n2 written\r\nbye"} {
			for _, before := range []int{1, 12} { // paragraphs, so the window has room below them or not
				w := session{app: app, width: 60, height: 16}.open(t)
				w.write(strings.ReplaceAll(numbers(0, before*3), " q", "\n\nq"))
				w.transcript.finish("", nil, w.state)
				w.turn = nil
				w.settle()
				w.transcript.recolor() // So there's something to draw again just then.
				w.lend(prints)
				w.settle()
				w.resize(40, 16)
				w.settle()
				w.settle()
				text := strings.Join(w.term.text(), "\n")
				for _, line := range []string{"1 line read\n", "2 written\n", "bye\n"} {
					if n := strings.Count(text, line); n != min(1, len(prints)) {
						t.Fatalf("%q, %d paragraphs: %q is there %d times\n%s", app, before, line, n, text)
					}
				}
				if strings.Count(text, "q000") != 1 || strings.Count(text, ">>>") != 2 { // The question has one too.
					t.Fatalf("%q, %d paragraphs, printed %q:\n%s", app, before, prints, text)
				}
			}
		}
	}
}

// Over ssh an answer can take longer than a frame, and each frame with new words asks something.
func TestLeavingWhileWordsCome(t *testing.T) {
	w := session{app: "tmux", width: 80, height: 24}.open(t)
	w.write("some words")
	w.settle()
	w.write(" and more")
	w.frame()
	w.leave(func() tea.Msg { return nil })
	for range 3 {
		late := w.term.answers
		w.term.answers = ""
		time.Sleep(frameEvery)
		w.Update(streamFrame{delta: agent.Event{Payload: &agent.MessageDelta{Content: " and more"}}})
		w.screen.drain()
		w.input.translate([]byte(late))
	}
	if !w.gone {
		t.Fatal("still waiting for an answer")
	}
}

// The terminal can be given away at any time. What was only half drawn is finished first, and
// nothing is asked anymore: the other program would get the answer.
func TestLeaveInTheMiddle(t *testing.T) {
	inColor(t)
	for _, app := range []string{"kitty", "tmux", "VS Code", ""} {
		for _, now := range []string{"", "frame", "frame place", "frame place frame"} {
			for _, reading := range []bool{false, true} {
				w := session{app: app, width: 60, height: 16}.open(t)
				w.write("one\n\ntwo\n\nthree\n\n")
				w.settle()
				w.transcript.recolor()
				for _, step := range strings.Fields(now) {
					w.do(step)
				}
				if reading {
					w.transcript.openReader()
				}
				w.write("four\n\n")
				w.transcript.finish("", nil, w.state)
				w.update(w.told)
				asked := len(w.input.open)
				w.letGo()
				text := strings.Join(w.term.text(), "\n")
				if len(w.input.open) != asked || w.term.main != nil {
					t.Fatalf("%q, %q, reading %v: asked %d times, full screen %v", app, now, reading, len(w.input.open)-asked, w.term.main != nil)
				}
				for _, part := range []string{">>> the question", "one", "two", "three", "four"} {
					if n := strings.Count(text, part); n != 1 {
						t.Fatalf("%q, %q, reading %v: %q is there %d times\n%s", app, now, reading, part, n, text)
					}
				}
			}
		}
	}
}

// An edited message takes the place of the old one, whatever is going on just then.
func TestReplaceAMessage(t *testing.T) {
	inColor(t)
	for _, app := range []string{"kitty", "Ghostty", "VS Code", "tmux", "iTerm2", ""} {
		for name, meanwhile := range map[string]func(*window){
			"nothing":             func(w *window) { w.settle() },
			"old one turns gray":  func(*window) {},
			"halfway drawn again": func(w *window) { w.do("frame") },
			"another size": func(w *window) {
				w.settle()
				w.resize(70, 20)
			},
			"another size, halfway drawn": func(w *window) {
				w.settle()
				w.resize(50, 24)
				w.do("still")
				w.do("frame")
				w.do("place")
				w.do("frame")
			},
			"reading": func(w *window) {
				w.settle()
				w.key(tea.KeyMsg{Type: tea.KeyCtrlO})
				w.do("frame")
			},
		} {
			w := openWindow(t, app, 80, 24)
			w.turn = nil
			w.loadTranscript([]api.Message{
				{Role: "user", Content: "first message"},
				{Role: "assistant", Content: "answer one"},
				{Role: "user", Content: "second message"},
				{Role: "assistant", Content: "answer two"},
			})
			w.settle()
			w.goBack(1)
			meanwhile(w)
			w.turn, w.back = testTurn(t), goingBack{}
			w.turn.replacing = &replacement{at: 1, draft: draft{input: []rune("third message")}}
			w.composer.reset()
			w.update(api.ChatRequest{})
			if w.transcript.reader != nil {
				w.transcript.printBlock("and a step") // Now there are as many blocks as before.
				w.do("frame")
				if text := strings.Join(w.term.text(), "\n"); strings.Contains(text, "answer two") || !strings.Contains(text, "third message") {
					t.Fatalf("%s, %s, in the reader:\n%s", app, name, text)
				}
				w.key(tea.KeyMsg{Type: tea.KeyEsc})
			}
			w.settle()
			w.settle()
			text := strings.Join(w.term.text(), "\n")
			for part, want := range map[string]int{"first message": 1, "answer one": 1, "second message": 0, "answer two": 0, "third message": 1} {
				if n := strings.Count(text, part); n != want {
					t.Fatalf("%s, %s: %q is there %d times\n%s", app, name, part, n, text)
				}
			}
		}
	}
}

// One answer of the terminal can get lost. The next question may have to wait for that, but
// not every one after it.
func TestLostAnswer(t *testing.T) {
	w := session{app: "tmux", width: 80, height: 24}.open(t)
	ask := func(width int) {
		w.resize(width, 24)
		w.do("still")
		w.do("frame")
		if !w.transcript.asked {
			t.Fatal("asked nothing")
		}
	}
	timeout := func() {
		w.input.last = 0
		w.update(noAnswerMsg(w.questions))
	}
	ask(70)
	w.term.answers = ""
	timeout()
	ask(60)
	w.do("place")
	timeout()
	if !w.transcript.exact {
		t.Fatal("it did answer the second question")
	}
	w.settle()
	ask(50)
	if w.do("place"); w.transcript.asked {
		t.Fatal("still behind by one answer")
	}
	before := w.questions
	ask(60)
	w.input.last = 0
	if w.update(noAnswerMsg(before)); !w.transcript.asked {
		t.Fatal("gave up on this one after the time for an earlier one")
	}
	w.input.translate([]byte(w.term.answers))
	if timeout(); !w.transcript.exact {
		t.Fatal("the answer was there, only the news of it wasn't")
	}
}

// Some terminals never say where their cursor is. The chat goes on without that.
func TestTerminalThatNeverAnswers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		w := openWindow(t, "tmux", 60, 12)
		w.turn = nil
		w.open(tea.WindowSizeMsg{Width: 60, Height: 12})
		w.screen.drain()
		if !w.transcript.asked {
			t.Fatal("the first frame asked nothing")
		}
		timeout := w.Init()
		if timeout == nil {
			t.Fatal("no timeout for the cursor position")
		}
		w.update(timeout())
		if w.transcript.asked {
			t.Fatal("still waits for an answer")
		}
		w.asked()
		w.input.ask(true) // This can be a moment after the wait for it started.
		_, again := w.update(noAnswerMsg(w.questions))
		if again == nil {
			t.Fatal("too early, and it doesn't wait again")
		}
		w.update(again())
		w.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("hello")})
		if !w.do("frame") || !strings.Contains(strings.Join(w.term.text(), "\n"), ">>> hello") {
			t.Fatalf("still waits:\n%s", strings.Join(w.term.text(), "\n"))
		}
	})
}

// The conversation can change while all of it is open on the full screen.
func TestLoadWithTheReaderOpen(t *testing.T) {
	for name, load := range map[string]func(*chatModel){
		"clear": func(m *chatModel) { Clear{}.apply(m) },
		"load":  func(m *chatModel) { m.loadTranscript([]api.Message{{Role: "user", Content: "another one"}}) },
	} {
		w := session{app: "tmux", width: 60, height: 12}.open(t)
		w.turn = nil
		w.key(tea.KeyMsg{Type: tea.KeyCtrlO})
		w.frame()
		if w.term.main == nil {
			t.Fatal("not on the full screen")
		}
		load(w.chatModel)
		w.frame()
		if text := strings.Join(w.term.text(), "\n"); w.term.main != nil || !strings.Contains(text, ">>>") || strings.Contains(text, "Full conversation") {
			t.Fatalf("%s: on the full screen: %v\n%s", name, w.term.main != nil, text)
		}
	}
}

// A question can wait behind a terminal that's slow to take what we write. A key
// must not answer it before the person could see it.
func TestApprovalWaitsUntilItIsOnScreen(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		out := &slowTerminal{open: make(chan struct{})}
		m := &chatModel{ctx: t.Context(), layout: newLayout(80, 24), turn: testTurn(t)}
		m.screen = testScreen(t, out, 80, 24, func() {})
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
		time.Sleep(answerAfter)
		if enter() {
			t.Fatal("answered before a byte of it was written")
		}
		close(out.open)
		m.screen.drain()
		time.Sleep(frameEvery)
		m.Update(frameMsg{})
		m.screen.drain()
		if enter() {
			t.Fatal("answered the moment it appeared")
		}
		time.Sleep(answerAfter)
		if !enter() {
			t.Fatal("it can't be answered")
		}
	})
}
