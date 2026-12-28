package chat

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

func TestReplacementWaitsForFirstRequest(t *testing.T) {
	m := chatModel{ctx: t.Context(), layout: newLayout(80, 24)}
	m.transcript.size = m.layout
	m.loadTranscript([]api.Message{
		{Role: "user", Content: "Describe", Images: []api.ImageData{[]byte("pixels")}},
		{Role: "assistant", Content: "Original answer"},
		{Role: "user", Content: "Next"},
		{Role: "assistant", Content: "Later answer"},
	})
	m.transcript.print()
	m.goBack(0)
	m.composer.insertInputRunes([]rune(" again"))
	m.exec = func(ctx context.Context, in Input, sink agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		if in.Back != 1 || in.ID <= 2 {
			t.Errorf("replacement = %+v", in)
		}
		if len(in.Images) > 0 {
			return Reply{}, errors.New("unsupported image")
		}
		return Reply{}, sink.(*turn).ReportRequest(ctx, api.ChatRequest{})
	}
	m.submit()
	m.Update(m.turn.wait()())
	if got := m.shown(); len(m.sent) != 2 || !strings.Contains(got, "Original answer") || !strings.Contains(got, "Later answer") {
		t.Fatalf("lost original chat: %s", got)
	}
	if !m.back.on || m.back.at != 0 || string(m.composer.input) != "Describe[Image #1] again" || len(m.composer.inputAttachments) != 1 {
		t.Fatalf("lost edited draft: %+v", m.composer.draft)
	}
	m.composer.replace("Describe again")
	m.submit()
	m.Update(agent.Event{Payload: &agent.Compacted{Content: "Earlier work", CompactionStats: agent.CompactionStats{AfterTokens: 123}}})
	if got := m.shown(); !strings.Contains(got, "Later answer") || strings.Contains(got, "Summarized") {
		t.Fatalf("changed the transcript before the request: %s", got)
	}
	m.Update(m.turn.wait()())
	if got := m.shown(); len(m.sent) != 1 || m.sent[0].id != 4 || strings.Contains(got, "Later answer") || !strings.Contains(got, "Describe again") {
		t.Fatalf("replacement did not commit: %s", got)
	}
	if strings.Count(m.shown(), "Summarized the conversation") != 1 || m.transcript.tokens != 123 {
		t.Fatalf("lost the preflight summary: %s", m.shown())
	}
	m.Update(m.turn.wait()())
}

func TestFailedQueuedCommandStopsFollowingCommands(t *testing.T) {
	m := chatModel{ctx: t.Context(), turn: testTurn(t), layout: newLayout(80, 24)}
	m.transcript.size = m.layout
	m.loadTranscript([]api.Message{{Role: "assistant", Content: "keep me"}})
	run := func(_, _ string) Invocation { return Work{} }
	m.state.Commands = Catalog{{Name: "/save", Resolve: run}, {Name: "/clear", Resolve: run}}
	state := m.state.SessionState
	m.exec = func(_ context.Context, in Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		if in.Text != "/save" {
			t.Errorf("unexpected execution of %q", in.Text)
		}
		return Reply{State: state}, errors.New("already exists")
	}
	for _, text := range []string{"/save", "/clear", "unsent"} {
		m.composer.replace(text)
		m.submit()
	}
	m.composer.replace("still typing")
	m.Update(doneMsg{reply: Reply{State: state}})
	m.Update(m.turn.wait()())
	if m.turn != nil || len(m.queued) > 0 || !strings.Contains(m.shown(), "keep me") || !strings.Contains(m.notice, "Skipped 1") {
		t.Fatalf("queue didn't stop: %q, %s", m.notice, m.shown())
	}
	if got := string(m.composer.input); got != "unsent\n\nstill typing" {
		t.Fatalf("draft = %q", got)
	}
}

func TestQueuedPastedCommandSeparatesMessages(t *testing.T) {
	m := chatModel{ctx: t.Context(), turn: testTurn(t), layout: newLayout(80, 24)}
	m.transcript.size = m.layout
	m.state.Commands = Catalog{{Name: "/set", Resolve: func(_, arg string) Invocation { return Work{} }}}
	state := m.state.SessionState
	received := make(chan Input, 3)
	m.exec = func(_ context.Context, in Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		received <- in
		return Reply{State: state}, nil
	}
	command := "/set system " + strings.Repeat("instruction\n", 11) + "end"
	for _, text := range []string{"first", command, "next"} {
		m.key(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(text), Paste: true})
		m.submit()
	}
	m.composer.replace("unfinished")
	m.Update(doneMsg{reply: Reply{State: state}})
	for _, want := range []string{"first", command, "next"} {
		if m.turn == nil {
			t.Fatalf("missing %q", want)
		}
		m.Update(m.turn.wait()())
		in := <-received
		if _, work := in.Command.(Work); work != (want == command) || in.Text != want {
			t.Fatalf("sent %+v, want %q", in, want)
		}
	}
	if got := string(m.composer.input); got != "unfinished" {
		t.Fatal(got)
	}
}

func TestInterruptedGenerationKeepsQueuedCommands(t *testing.T) {
	m := chatModel{ctx: t.Context(), turn: testTurn(t), layout: newLayout(80, 24)}
	m.transcript.size = m.layout
	m.state.Commands = Catalog{{Name: "/model", Resolve: func(_, _ string) Invocation { return Work{} }}}
	state := m.state.SessionState
	m.exec = func(_ context.Context, in Input, _ agent.EventSink, _ agent.ApprovalPrompter) (Reply, error) {
		if in.Text != "/model local" {
			t.Errorf("unexpected execution of %q", in.Text)
		}
		return Reply{State: state}, nil
	}
	m.composer.replace("/model local")
	m.submit()
	m.composer.replace("unsent")
	m.submit()
	m.Update(doneMsg{reply: Reply{State: state}, err: context.Canceled})
	if m.turn == nil || !m.turn.command || string(m.composer.input) != "unsent" {
		t.Fatal("stopping an answer should run the queued model switch and return the prompt")
	}
	m.Update(m.turn.wait()())
}

func TestMentionCompletionBeforeQueuing(t *testing.T) {
	m := chatModel{ctx: t.Context(), turn: testTurn(t), layout: newLayout(80, 24)}
	m.state.Dir = t.TempDir()
	const file = "sub/sample-file.txt"
	if err := os.Mkdir(filepath.Join(m.state.Dir, "sub"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(m.state.Dir, file), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	m.composer.listedFiles(filesMsg{m.state.Dir, []projectPath{{file, file}}})
	m.composer.replace("Read @samp")
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if got := strings.TrimSpace(string(m.composer.input)); got != "Read @"+file || len(m.queued) != 0 {
		t.Fatalf("after completion: %q, queue: %+v", got, m.queued)
	}
	m.key(tea.KeyMsg{Type: tea.KeyEnter})
	if len(m.queued) != 1 || m.queued[0].input.Text != "Read @"+file {
		t.Fatalf("queue: %+v", m.queued)
	}
}

func TestEditorExpandsPasteAndKeepsMedia(t *testing.T) {
	var c composer
	text := strings.Repeat("old line\n", 10)
	c.insertPastedTextPlaceholder(text)
	c.attach("image", []byte("image"))
	if got := c.editorText(); got != text+"[Image #1]" {
		t.Fatalf("editor sees %q", got)
	}
	c.replace(strings.Replace(c.editorText(), "old", "edited", 1))
	in := c.submission(string(c.input))
	if in.Text != strings.Replace(text, "old", "edited", 1) || len(in.Images) != 1 || string(in.Images[0]) != "image" || len(c.inputPastedTexts) != 0 {
		t.Fatalf("submission = %+v", in)
	}
}
