package chat

import (
	"context"
	"reflect"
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
	m := chatModel{state: State{Commands: []Command{{Name: "/help"}, {Name: "/model"}, {Name: "/reviewer"}}}, layout: newLayout(40, 12)}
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
			state:      State{Model: "writer:cloud", Permissions: &agent.ApprovalState{}, Reviewer: "reviewer:cloud", Context: tc.tokens},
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
	m := chatModel{layout: newLayout(100, 20), state: State{Model: "writer", Permissions: &agent.ApprovalState{}}}
	m.state.Permissions.SetMode(agent.ApprovalModeAuto)
	if got := stripChatANSI(m.View()); !strings.Contains(got, "·  ask") {
		t.Fatalf("expected fallback to ask while no reviewer is available: %s", got)
	}
	m.state.Reviewer = "writer:local"
	if got := stripChatANSI(m.View()); !strings.Contains(got, "auto (writer:local)") {
		t.Fatalf("auto did not resume when reviewer became available: %s", got)
	}
}

func TestLoadEmptyModelResetsTranscript(t *testing.T) {
	m := chatModel{layout: newLayout(100, 20), turn: testTurn(t)}
	m.loadTranscript([]api.Message{{Role: "assistant", Content: "last answer"}})
	m.Update(doneMsg{reply: Reply{Action: Load(nil)}})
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
		for _, line := range lines[:len(lines)-1] {
			if line != chatMetaStyle.Render(ansi.Strip(line)) {
				t.Fatalf("thinking row depends on surrounding terminal style: %q", line)
			}
		}
		if got := lines[len(lines)-1]; got != "Normal answer" {
			t.Fatalf("answer picked up thinking style: %q", got)
		}
	}
}

func TestRunningSlashCompletionKeepsTheTurnAndDraft(t *testing.T) {
	worker := testTurn(t)
	m := chatModel{turn: worker, layout: newLayout(60, 11), state: State{
		Commands: []Command{{Name: "/model"}, {Name: "/clear"}, {Name: "/copy", Local: CopyAnswer}},
	}}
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
	m := chatModel{state: State{WordWrap: true}, layout: newLayout(88, 24), turn: testTurn(t)}
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: strings.Repeat("body\n", 50) + "```go\npackage"}})
	m.Update(agent.Event{Payload: &agent.MessageDelta{Content: " main\n```\n\n**Live tail**"}})
	for _, size := range []tea.WindowSizeMsg{{Width: 88, Height: 24}, {Width: 32, Height: 9}} {
		m.Update(size)
		view := stripChatANSI(m.View())
		if strings.Contains(view, "```") || !strings.Contains(view, "package main") || !strings.Contains(view, "Live tail") ||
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
	program = tea.NewProgram(&m, tea.WithContext(ctx), tea.WithoutRenderer(), tea.WithInput(nil),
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
	if !strings.Contains(strings.Join(m.transcript.history.lines, "\n"), "file text") || m.transcript.lastAnswer != strings.Repeat("ab", 4096) || m.turn != nil {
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
	m := chatModel{state: State{Permissions: &agent.ApprovalState{}}, overlay: overlay{approval: newApprovalPrompt(msg)}}
	m.key(tea.KeyMsg{Type: tea.KeyShiftTab})
	if m.overlay.approval == nil || len(m.overlay.approval.choices) != 2 || m.state.Permissions.AllGranted() {
		t.Fatal("unscoped confirmation was bypassed")
	}
}

func TestHiddenThinkingStaysPrivateWhenExpanded(t *testing.T) {
	state := State{SuppressThinking: true}
	msgs := []api.Message{{Role: "assistant", Thinking: "private", Content: "previous answer"}}
	m := chatModel{layout: newLayout(80, 15), state: state, turn: testTurn(t)}
	m.loadTranscript(msgs)
	if m.transcript.lastAnswer != "previous answer" || len(m.transcript.entries) != 1 {
		t.Fatal("loaded transcript was not restored")
	}
	m.transcript.expanded = true
	m.transcript.event(agent.Event{Payload: &agent.ThinkingDelta{Thinking: "private"}}, m.state, m.layout)
	m.Update(doneMsg{reply: Reply{State: state, Action: Preview{Request: api.ChatRequest{Messages: msgs}}}})
	if strings.Contains(strings.Join(m.overlay.preview.promptDebugLines(80), "\n"), "private") || msgs[0].Thinking != "private" {
		t.Fatal("request display exposed thinking or mutated the model's messages")
	}
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	if strings.Contains(strings.Join(m.transcript.history.lines, "\n"), "private") {
		t.Fatal("expanded transcript exposed thinking")
	}
}

func TestToolAndPreviewEscapeControlSequences(t *testing.T) {
	const payload = "abc\x1b[2J\a"
	m := chatModel{layout: newLayout(80, 15)}
	m.transcript.event(agent.Event{Payload: &agent.ToolFinished{ToolName: payload, Args: map[string]any{payload: payload}, Content: payload}}, m.state, m.layout)
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	lines := append(m.transcript.history.lines, promptDebugMessageLines(1, api.Message{Role: "tool", Content: payload, ToolName: payload, ToolCallID: payload}, 80)...)
	if strings.Contains(strings.Join(lines, "\n"), "\x1b[2J") || strings.Contains(strings.Join(lines, "\n"), "\a") {
		t.Fatal("untrusted terminal controls in transcript")
	}
}

func TestApprovalDetails(t *testing.T) {
	req := agent.ApprovalRequest{DeniedReview: &agent.ReviewDecision{Outcome: "deny", Risk: "high", Model: "reviewer", Rationale: "would replace files"}}
	req.AddToolCall("", "edit", "edit", map[string]any{"path": "example.go", "edits": []any{map[string]any{"oldText": "a", "newText": "ab"}}})
	req.AddToolCall("", "bash", "bash", map[string]any{"command": "pwd"})
	req.AddToolCall("", "skill", "skill", map[string]any{"name": "release-notes"})
	view := stripChatANSI(approvalText(req, 80))
	for _, want := range []string{"auto review denied (high risk)", "would replace files", "path: example.go", "edits: 1 (old: 1 chars, new: 2 chars)", "$ pwd", "name: release-notes"} {
		if !strings.Contains(view, want) {
			t.Fatalf("missing %q in %s", want, view)
		}
	}
}

func TestReaderScrollAndQuitGuards(t *testing.T) {
	m := chatModel{layout: newLayout(64, 16), state: State{History: true}}
	m.loadTranscript([]api.Message{{Role: "user", Content: "earlier prompt"}, {Role: "assistant", Content: strings.Repeat("paragraph\n", 100)}})
	m.key(tea.KeyMsg{Type: tea.KeyCtrlO})
	m.scrollWheel(tea.MouseMsg{Type: tea.MouseWheelUp})
	if m.transcript.history.scroll != 3 {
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
	_, in := m.composer.take(m.state)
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
	_, in := c.take(State{MultiModal: true})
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
		Command: "/model", Title: "Select a model", Current: "a:local", Items: []tui.SelectItem{{Name: "a:local"}, {Name: "b:local"}},
		RefreshItems: func() ([]tui.SelectItem, error) {
			return []tui.SelectItem{{Name: "b:local"}, {Name: "a:local"}, {Name: "c:local"}}, nil
		},
	}
	refresh := picker.apply(&m)
	m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("local")})
	m.key(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(refresh())
	if item, ok := m.overlay.picker.SelectedItem(); !ok || item.Name != "b:local" || m.overlay.picker.Filter() != "local" || !strings.Contains(m.View(), "c:local") {
		t.Fatalf("refresh moved selection or reset the filter: %s", m.View())
	}
	late := picker.apply(&m)
	m.key(tea.KeyMsg{Type: tea.KeyEsc})
	Picker{Command: "/think", Title: "Thinking mode", Items: []tui.SelectItem{{Name: "auto"}}}.apply(&m)
	m.Update(late())
	if item, ok := m.overlay.picker.SelectedItem(); !ok || item.Name != "auto" {
		t.Fatalf("late model refresh replaced thinking options: %s", m.View())
	}
}

func TestCommandPresentation(t *testing.T) {
	s := State{Commands: []Command{
		{Name: "/grade", Description: "Choose reviewer", Arguments: []string{"model", "default"}, Picker: "/grade model"},
		{Name: "/close", Local: Quit},
	}}
	m := chatModel{state: s}
	m.composer.insertInputRunes([]rune("/grade mo"))
	if !m.composer.completeInput(s) || string(m.composer.input) != "/grade model" {
		t.Fatal("missing argument completion")
	}
	if !s.opensPicker("/grade  model") || s.opensPicker("/grade model name") {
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
	tr.openHistory("ctrl+o", l, true)
	got := stripChatANSI(tr.renderTranscript(l.width))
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
