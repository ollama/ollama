//go:build windows || darwin

package ui

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

// write has the model write a file in a chat, which doesn't ask, and returns
// the chat once it's done.
func write(t *testing.T, s *Server, id, file, text string) Snapshot {
	t.Helper()
	handle[any](t, s, "chat.send", map[string]string{"id": id, "text": "write " + file + " " + text})
	return waitDone(t, s, id)
}

func content(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return "(none)"
	}
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestAsk checks files in the chat's folder change without asking, in Ask and
// where Auto has nothing to review for it, but not those that change how other
// programs run.
func TestAsk(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	dir := inFolder(t)
	for _, mode := range []string{"ask", "auto"} {
		chat := handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.mode", map[string]string{"id": chat.ID, "mode": mode})
		write(t, s, chat.ID, "a.txt", mode)
		if got := content(t, filepath.Join(dir, "a.txt")); got != mode {
			t.Errorf("in %s, the file is %q", mode, got)
		}
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "write AGENTS.md hi"})
		b := waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
		handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": false})
		waitDone(t, s, chat.ID)
		if got := content(t, filepath.Join(dir, "AGENTS.md")); got != "(none)" {
			t.Errorf("in %s, not allowed, the file is %q", mode, got)
		}
	}
}

// TestApprovedEdits checks prompted writes and edits succeed after approval in
// Auto and Ask modes, that "Always allow edits in this chat" covers subsequent
// ordinary files, and that protected files still ask on their own.
func TestApprovedEdits(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" {
			fake.ServeHTTP(w, r)
			return
		}
		var req api.ChatRequest
		json.NewDecoder(r.Body).Decode(&req)
		if len(req.Tools) == 1 && req.Tools[0].Function.Name == "submit_decision" {
			call, _ := json.Marshal(map[string]any{
				"id": "review_1",
				"function": map[string]any{
					"name": "submit_decision",
					"arguments": map[string]any{
						"risk_level":         "low",
						"user_authorization": "high",
						"outcome":            "allow",
						"rationale":          "Matches the user's request.",
					},
				},
			})
			fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":[%s]},"done":true,"done_reason":"stop"}`+"\n", call)
			return
		}
		if len(req.Messages) > 0 {
			if last := req.Messages[len(req.Messages)-1]; last.Role == "user" && strings.HasPrefix(last.Content, "edit ") {
				f := strings.SplitN(last.Content, " ", 4)
				call, _ := json.Marshal(map[string]any{
					"id": "call_1",
					"function": map[string]any{
						"name": "edit",
						"arguments": map[string]any{
							"path":  f[1],
							"edits": []map[string]any{{"old_text": f[2], "new_text": f[3]}},
						},
					},
				})
				fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":[%s]},"done":true,"done_reason":"stop","prompt_eval_count":100,"eval_count":20}`+"\n", call)
				return
			}
			if last := req.Messages[len(req.Messages)-1]; last.Role == "user" && strings.HasPrefix(last.Content, "write ") {
				f := strings.SplitN(last.Content, " ", 3)
				call, _ := json.Marshal(map[string]any{
					"id": "call_1",
					"function": map[string]any{
						"name":      "write",
						"arguments": map[string]any{"path": f[1], "content": f[2]},
					},
				})
				fmt.Fprintf(w, `{"model":"fake","message":{"role":"assistant","content":"","tool_calls":[%s]},"done":true,"done_reason":"stop","prompt_eval_count":100,"eval_count":20}`+"\n", call)
				return
			}
		}
		fmt.Fprintln(w, `{"model":"fake","message":{"role":"assistant","content":"Hello from the model."},"done":true,"done_reason":"stop"}`)
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)

	lastTool := func(t *testing.T, snap Snapshot) Block {
		t.Helper()
		for i := len(snap.Blocks) - 1; i >= 0; i-- {
			if snap.Blocks[i].Kind == "tool" {
				return snap.Blocks[i]
			}
		}
		t.Fatalf("no tool block in %+v", snap.Blocks)
		return Block{}
	}

	t.Run("auto review approves write and edit", func(t *testing.T) {
		fake.loaded.Store(agent.LocalReviewerMinContext)
		fake.parameters.Store(agent.LocalReviewerMinParameters)
		defer fake.loaded.Store(0)
		defer fake.parameters.Store(0)
		s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
		defer s.Close()
		dir := inFolder(t)
		chat := handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.mode", map[string]string{"id": chat.ID, "mode": "auto"})

		snap := write(t, s, chat.ID, "a.txt", "one")
		if b := lastTool(t, snap); b.State != "done" || b.Review == nil || b.Review.Outcome != "allow" {
			t.Fatalf("expected Auto to approve the write, got %+v", b)
		}
		if got := content(t, filepath.Join(dir, "a.txt")); got != "one" {
			t.Fatalf("after auto write, a.txt = %q, want %q", got, "one")
		}

		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "edit a.txt one two"})
		snap = waitDone(t, s, chat.ID)
		if b := lastTool(t, snap); b.State != "done" || b.Review == nil || b.Review.Outcome != "allow" {
			t.Fatalf("expected Auto to approve the edit, got %+v", b)
		}
		if got := content(t, filepath.Join(dir, "a.txt")); got != "two" {
			t.Fatalf("after auto edit, a.txt = %q, want %q", got, "two")
		}
	})

	t.Run("ask mode outside the chat folder", func(t *testing.T) {
		s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
		defer s.Close()
		chat := handle[Summary](t, s, "chat.new", nil)
		handle[any](t, s, "chat.mode", map[string]string{"id": chat.ID, "mode": "ask"})
		path := filepath.Join(chat.Folder, "..", "notes", "todo.md")
		file := filepath.ToSlash(leadsTo(path))
		made := Changed{Path: file, State: "new", Added: 1, Patch: "@@ -0,0 +1 @@\n+one\n"}
		edited := Changed{Path: file, Added: 1, Removed: 1, Patch: "@@ -1 +1 @@\n-one\n+two\n"}
		both := Changed{Path: file, State: "new", Added: 2, Removed: 1, Patch: made.Patch + edited.Patch}
		for _, step := range []struct {
			text, content string
			reply, all    Changed
		}{
			{"write " + path + " one", "one", made, made},
			// The relative path names the same file, but an edit needs its own approval.
			{"edit ../notes/todo.md one two", "two", edited, both},
		} {
			handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": step.text})
			b := waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
			if b.Always != "Always allow for this file" {
				t.Errorf("external approval = %q", b.Always)
			}
			handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true, "always": true})
			snap := waitDone(t, s, chat.ID)
			if got := content(t, path); got != step.content {
				t.Fatalf("after %q, file = %q, want %q", step.text, got, step.content)
			}
			end := snap.Blocks[len(snap.Blocks)-1]
			if diff := cmp.Diff([]Changed{step.reply}, end.Changes); diff != "" {
				t.Errorf("after %q, reply changes (-want +got):\n%s", step.text, diff)
			}
			if snap.Chat.Changed != 1 {
				t.Errorf("after %q, %d files changed, want 1", step.text, snap.Chat.Changed)
			}
			all := handle[[]Changed](t, s, "chat.changes", map[string]string{"id": chat.ID})
			if diff := cmp.Diff([]Changed{step.all}, all); diff != "" {
				t.Errorf("after %q, chat changes (-want +got):\n%s", step.text, diff)
			}
		}
	})

	t.Run("ask mode approval and protected files", func(t *testing.T) {
		s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
		defer s.Close()
		home, err := os.UserHomeDir()
		if err != nil {
			t.Fatal(err)
		}
		chat := handle[Summary](t, s, "chat.new", nil)
		// Working in the home folder makes ordinary edits require approval.
		handle[any](t, s, "chat.folder", map[string]string{"id": chat.ID, "folder": home})

		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "write a.txt one"})
		b := waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
		if b.Always != "Always allow edits in this chat" {
			t.Errorf("ordinary write always = %q", b.Always)
		}
		handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true, "always": true})
		snap := waitDone(t, s, chat.ID)
		if tool := lastTool(t, snap); tool.State != "done" {
			t.Fatalf("approved write failed: %+v", tool)
		}
		if got := content(t, filepath.Join(home, "a.txt")); got != "one" {
			t.Fatalf("a.txt = %q, want %q", got, "one")
		}

		// The remembered chat-wide grant covers a subsequent edit without asking.
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "edit a.txt one two"})
		snap = waitDone(t, s, chat.ID)
		if tool := lastTool(t, snap); tool.State != "done" {
			t.Fatalf("remembered edit failed: %+v", tool)
		}
		if got := content(t, filepath.Join(home, "a.txt")); got != "two" {
			t.Fatalf("a.txt = %q, want %q", got, "two")
		}
		end := snap.Blocks[len(snap.Blocks)-1]
		if diff := cmp.Diff([]Changed{{
			Folder: home, Path: "a.txt", Added: 1, Removed: 1, Patch: "@@ -1 +1 @@\n-one\n+two\n",
		}}, end.Changes); diff != "" {
			t.Errorf("remembered edit changes (-want +got):\n%s", diff)
		}

		// Protected files do not inherit the chat-wide edit grant and still run once approved.
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "write AGENTS.md hi"})
		b = waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
		if b.Always != "Always allow for this file" {
			t.Errorf("protected file always = %q, want per-file scope", b.Always)
		}
		handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
		snap = waitDone(t, s, chat.ID)
		if tool := lastTool(t, snap); tool.State != "done" {
			t.Fatalf("approved protected write failed: %+v", tool)
		}
		if got := content(t, filepath.Join(home, "AGENTS.md")); got != "hi" {
			t.Fatalf("AGENTS.md = %q, want %q", got, "hi")
		}
	})
}

// At the end of a reply, pick up later changes to the approved file, but
// never use a replacement link to read a different file into the diff.
func TestExternalChangeAtReplyEnd(t *testing.T) {
	for _, swap := range []string{"none", "file", "parent"} {
		t.Run(swap, func(t *testing.T) {
			project, dir := t.TempDir(), t.TempDir()
			path := filepath.Join(dir, "notes", "todo.md")
			v := &view{conversation: conversation{turn: &turn{}}}
			w := &writeTool{keeper: keeper{newChats(&Events{}, nil, nil, nil), v, v.turn}}
			args := map[string]any{"path": path, "content": "written"}
			tc := agent.ToolContext{WorkingDir: project, ApprovedScope: w.ApprovalScopeIn(args, project)}
			if _, err := w.Execute(t.Context(), tc, args); err != nil {
				t.Fatal(err)
			}

			want := "written"
			if swap == "none" {
				put(t, path, "later")
				want = "later"
			} else {
				from, to := path, "other.md"
				if swap == "parent" {
					from, to = filepath.Dir(path), t.TempDir()
					put(t, filepath.Join(to, "todo.md"), "other")
				} else {
					put(t, filepath.Join(filepath.Dir(path), to), "other")
				}
				if err := os.Rename(from, from+".old"); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(to, from); err != nil {
					t.Skip(err)
				}
			}
			if got := v.settled(); len(got) != 1 || got[0].Patch != "@@ -0,0 +1 @@\n+"+want+"\n" {
				t.Errorf("settled changes = %+v, want only %q", got, want)
			}
		})
	}

	t.Run("deleted before reply end", func(t *testing.T) {
		project, dir := t.TempDir(), t.TempDir()
		path := filepath.Join(dir, "todo.md")
		put(t, path, "before")
		v := &view{conversation: conversation{turn: &turn{}}}
		w := &writeTool{keeper: keeper{newChats(&Events{}, nil, nil, nil), v, v.turn}}
		args := map[string]any{"path": path, "content": "written"}
		tc := agent.ToolContext{WorkingDir: project, ApprovedScope: w.ApprovalScopeIn(args, project)}
		if _, err := w.Execute(t.Context(), tc, args); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
		want := []Changed{{
			Path:    filepath.ToSlash(leadsTo(path)),
			Removed: 1,
			State:   "deleted",
			Patch:   "@@ -1 +0,0 @@\n-before\n",
		}}
		if diff := cmp.Diff(want, v.settled()); diff != "" {
			t.Errorf("settled changes (-want +got):\n%s", diff)
		}
	})

	t.Run("local absolute and relative paths deduplicate", func(t *testing.T) {
		project := t.TempDir()
		path := filepath.Join(project, "a.txt")
		v := &view{conversation: conversation{turn: &turn{}}}
		k := keeper{newChats(&Events{}, nil, nil, nil), v, v.turn}
		w, e := &writeTool{keeper: k}, &editTool{keeper: k}

		writeArgs := map[string]any{"path": path, "content": "one"}
		tc := agent.ToolContext{WorkingDir: project, ApprovedScope: w.ApprovalScopeIn(writeArgs, project)}
		if _, err := w.Execute(t.Context(), tc, writeArgs); err != nil {
			t.Fatal(err)
		}
		editArgs := map[string]any{
			"path":  "a.txt",
			"edits": []any{map[string]any{"old_text": "one", "new_text": "two"}},
		}
		if _, err := e.Execute(t.Context(), agent.ToolContext{WorkingDir: project}, editArgs); err != nil {
			t.Fatal(err)
		}
		want := []Changed{{
			Folder: project,
			Path:   "a.txt",
			Added:  1,
			State:  "new",
			Patch:  "@@ -0,0 +1 @@\n+two\n",
		}}
		if diff := cmp.Diff(want, v.settled()); diff != "" {
			t.Errorf("settled changes (-want +got):\n%s", diff)
		}
	})
}

// TestChanges checks a reply says which files it changed and how, that the chat
// has what all of its replies did, and that it's all there once the app has quit.
func TestChanges(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	defer func() { s.Close() }()
	dir := inFolder(t)
	put(t, filepath.Join(dir, "old.txt"), "one\ntwo\n")

	chat := handle[Summary](t, s, "chat.new", nil)
	id := map[string]string{"id": chat.ID}
	var replies []Changed
	for _, w := range [][2]string{{"old.txt", "one\nthree\nfour\n"}, {"new/made.txt", "hi"}, {"old.txt", "one\nthree\nfive\n"}, {"old.txt", "one\nthree\nfive\n"}} {
		snap := write(t, s, chat.ID, w[0], w[1])
		replies = append(replies, snap.Blocks[len(snap.Blocks)-1].Changes...)
	}
	want := []Changed{
		{Folder: dir, Path: "old.txt", Added: 2, Removed: 1, Patch: "@@ -1,2 +1,3 @@\n one\n-two\n+three\n+four\n"},
		{Folder: dir, Path: "new/made.txt", Added: 1, State: "new", Patch: "@@ -0,0 +1 @@\n+hi\n"},
		// The last reply wrote it as it was, which changed nothing.
		{Folder: dir, Path: "old.txt", Added: 1, Removed: 1, Patch: "@@ -1,3 +1,3 @@\n one\n three\n-four\n+five\n"},
	}
	if diff := cmp.Diff(want, replies); diff != "" {
		t.Errorf("the replies' changes (-want +got):\n%s", diff)
	}
	all := []Changed{{Folder: dir, Path: "old.txt", Added: 3, Removed: 2, Patch: want[0].Patch + want[2].Patch}, want[1]}
	for _, when := range []string{"at first", "after starting again"} {
		if diff := cmp.Diff(all, handle[[]Changed](t, s, "chat.changes", id)); diff != "" {
			t.Errorf("%s, the chat's changes (-want +got):\n%s", when, diff)
		}
		snap := handle[Snapshot](t, s, "chat.open", id)
		if snap.Chat.Changed != 2 || len(snap.Blocks[3].Changes) != 1 || snap.Blocks[3].Changes[0] != want[0] {
			t.Errorf("%s, %d files changed, the first reply %+v", when, snap.Chat.Changed, snap.Blocks[3].Changes)
		}
		s.Close()
		s = newServer(t, db)
		handle[Snapshot](t, s, "chat.open", id)
	}
}

// TestTogether checks what several replies did to a file is told once.
func TestTogether(t *testing.T) {
	f := func(state, patch string) Changed {
		return Changed{Folder: "/a", Path: "f", State: state, Added: 1, Patch: patch}
	}
	for _, tt := range []struct {
		name    string
		replies []Changed
		want    []Changed
	}{
		{"edited twice", []Changed{f("", "@@1"), f("", "@@2")}, []Changed{{Folder: "/a", Path: "f", Added: 2, Patch: "@@1@@2"}}},
		{"made, then edited", []Changed{f("new", ""), f("", "@@2")}, []Changed{{Folder: "/a", Path: "f", State: "new", Added: 2, Patch: "@@2"}}},
		{"made, then deleted", []Changed{f("new", "@@1"), f("deleted", "@@2")}, []Changed{}},
		{"deleted, then made", []Changed{f("deleted", "@@1"), f("new", "@@2")}, []Changed{{Folder: "/a", Path: "f", Added: 2, Patch: "@@1@@2"}}},
		{"edited, then deleted", []Changed{f("", "@@1"), f("deleted", "@@2")}, []Changed{{Folder: "/a", Path: "f", State: "deleted", Added: 2, Patch: "@@1@@2"}}},
		{"isn't text", []Changed{f("", "@@1"), f("", "It isn't text.")}, []Changed{{Folder: "/a", Path: "f", Added: 2, Patch: "It isn't text."}}},
		{"another folder's", []Changed{f("", "@@1"), {Folder: "/b", Path: "f"}}, []Changed{f("", "@@1"), {Folder: "/b", Path: "f"}}},
	} {
		v := &view{}
		for _, c := range tt.replies {
			v.blocks = append(v.blocks, Block{Kind: "end", Changes: []Changed{c}})
		}
		if diff := cmp.Diff(tt.want, v.together()); diff != "" {
			t.Errorf("%s (-want +got):\n%s", tt.name, diff)
		}
	}
}

// TestEdit checks an edited message carries on from where it was, without what
// came after, and that the files changed since stay as they are.
func TestEdit(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	file := filepath.Join(inFolder(t), "a.txt")

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "my name is Sam"})
	waitDone(t, s, chat.ID)
	write(t, s, chat.ID, "a.txt", "1")
	before := write(t, s, chat.ID, "a.txt", "2")

	handle[any](t, s, "chat.edit", map[string]any{"id": chat.ID, "block": before.Blocks[3].ID, "text": "never mind"})
	snap := waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user text end user text end" || snap.Blocks[3].Text != "never mind" {
		t.Errorf("blocks = %s: %+v", got, snap.Blocks)
	}
	if got := content(t, file); got != "2" {
		t.Errorf("the file is %q", got)
	}
	if req := fake.last(); !strings.Contains(req, "my name is Sam") || strings.Contains(req, "write a.txt") {
		t.Errorf("the model heard %s", req)
	}
}

// TestEditFromHistory checks a message can be edited in a chat opened again,
// where what the model saw is read back.
func TestEditFromHistory(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, db)
	chat := handle[Summary](t, s, "chat.new", nil)
	for _, text := range []string{"first", "second", "third"} {
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": text})
		waitDone(t, s, chat.ID)
	}
	s.Close()
	s = newServer(t, db)
	defer s.Close()
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	handle[any](t, s, "chat.edit", map[string]any{"id": chat.ID, "block": snap.Blocks[3].ID, "text": "instead"})
	waitDone(t, s, chat.ID)
	if req := fake.last(); !strings.Contains(req, "first") || strings.Contains(req, "second") || strings.Contains(req, "third") || !strings.Contains(req, "instead") {
		t.Errorf("the model heard %s", req)
	}
}

// TestQueue checks a message sent while a command runs waits for it without
// stopping it, can be taken back, and is heard next. What the command writes
// shows while it runs.
func TestQueue(t *testing.T) {
	fake := &model{command: "echo started; sleep 1; echo finished"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "running" && strings.Contains(b.Output, "started") })
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "not this"})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "and this"})
	snap := handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID})
	if len(snap.Queued) != 2 || snap.Queued[1].Text != "and this" {
		t.Fatalf("queued = %+v", snap.Queued)
	}
	if back := handle[[]Queued](t, s, "chat.unqueue", map[string]string{"id": chat.ID, "item": snap.Queued[0].ID}); len(back) != 1 || back[0].Text != "not this" {
		t.Errorf("taken back = %+v", back)
	}
	snap = waitDone(t, s, chat.ID)
	if got := blockKinds(snap.Blocks); got != "user tool end user text end" || snap.Blocks[3].Text != "and this" {
		t.Errorf("blocks = %s: %+v", got, snap.Blocks)
	}
	if out := snap.Blocks[1].Output; !strings.Contains(out, "finished") || len(snap.Queued) != 0 {
		t.Errorf("the command was cut short: %q, queued %+v", out, snap.Queued)
	}
	if req := fake.last(); !strings.Contains(req, "finished") || !strings.Contains(req, "and this") || strings.Contains(req, "not this") {
		t.Errorf("the model heard %s", req)
	}

	// Stopping gives back what the model hadn't got to.
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	b = waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "later"})
	if back := handle[[]Queued](t, s, "chat.stop", map[string]string{"id": chat.ID}); len(back) != 1 || back[0].Text != "later" {
		t.Errorf("stopping gave back %+v", back)
	}
}

// TestNotices checks the person hears when a chat needs them and when it
// finishes, and that an incognito chat says nothing of what's in it.
func TestNotices(t *testing.T) {
	ts := httptest.NewServer(&model{command: "echo ran-it"})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	told := make(chan Notice, 10)
	s.chats.tell = func(n Notice) { told <- n }
	for _, incognito := range []bool{false, true} {
		want := []string{"Wants to run echo ran-it", "Hello from the model."}
		if incognito {
			want = []string{"Needs you", "Finished"}
		}
		chat := handle[Summary](t, s, "chat.new", map[string]bool{"incognito": incognito})
		handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
		b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
		if n := <-told; n.Body != want[0] || n.Chat != chat.ID || incognito && n.Title != "Incognito chat" {
			t.Errorf("waiting, the person heard %+v", n)
		}
		handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
		if n := <-told; n.Body != want[1] {
			t.Errorf("finished, the person heard %+v", n)
		}
		waitDone(t, s, chat.ID)
	}
}

// TestFolder checks every new chat works in a folder of Ollama's own, made
// with its first message rather than before; that choosing another is for that
// chat only; and that one that's gone isn't swapped for another.
func TestFolder(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	// A folder the app before kept for every chat no longer counts.
	settings, err := s.Store.Settings()
	if err != nil {
		t.Fatal(err)
	}
	settings.WorkingDir = t.TempDir()
	if err := s.Store.SetSettings(settings); err != nil {
		t.Fatal(err)
	}
	home, _ := os.UserHomeDir()
	own := filepath.Join(home, "Ollama")

	if got := handle[State](t, s, "app.state", nil).Folder; got != own {
		t.Errorf("the folder = %q, want %q", got, own)
	}
	chat := handle[Summary](t, s, "chat.new", nil)
	if chat.Folder != own || isFolder(own) {
		t.Errorf("a new chat works in %q, made: %v", chat.Folder, isFolder(own))
	}
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "hello"})
	waitDone(t, s, chat.ID)
	if !isFolder(own) {
		t.Error("the folder wasn't made")
	}

	other := t.TempDir()
	handle[any](t, s, "chat.folder", map[string]string{"id": chat.ID, "folder": other})
	if got := handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID}).Chat.Folder; got != other {
		t.Errorf("the chat works in %q, want %q", got, other)
	}
	if got := handle[Summary](t, s, "chat.new", nil).Folder; got != own {
		t.Errorf("the next chat works in %q, want %q", got, own)
	}
	os.RemoveAll(other)
	if err := s.chats.send(chat.ID, message{text: "hi"}, s.saved()); err == nil || !strings.Contains(err.Error(), "couldn't find") {
		t.Errorf("sending with the folder gone: %v", err)
	}
}

func TestPlain(t *testing.T) {
	for in, want := range map[string]string{
		"same":                                  "same",
		"\x1b[32mok\x1b[0m done\r\n":            "ok done\n",
		"10%\r50%\r100%\nnext":                  "100%\nnext",
		"\x1b]0;title\x07text\x1b[2K\rreplaced": "replaced",
	} {
		if got := plain(in); got != want {
			t.Errorf("plain(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestBranch(t *testing.T) {
	dir := t.TempDir()
	repo, tree := filepath.Join(dir, "repo"), filepath.Join(dir, "tree")
	for path, text := range map[string]string{
		"repo/.git/HEAD":                "ref: refs/heads/fix/cart\n",
		"repo/.git/worktrees/tree/HEAD": "0123456789abcdef\n",
		"tree/.git":                     "gitdir: ../repo/.git/worktrees/tree\n",
		"repo/src/a.txt":                "",
		"plain/a.txt":                   "",
	} {
		path = filepath.Join(dir, filepath.FromSlash(path))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for at, want := range map[string]string{repo: "fix/cart", filepath.Join(repo, "src"): "fix/cart", tree: "0123456", filepath.Join(dir, "plain"): "", "plain": ""} {
		if got := branch(at); got != want {
			t.Errorf("branch(%s) = %q, want %q", at, got, want)
		}
	}
}

// TestOpenFolder checks a chat moves to the folder its model names, which is
// made if it isn't there, and that whole homes, keys and files are refused.
func TestOpenFolder(t *testing.T) {
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	if err := os.WriteFile(filepath.Join(home, "note.txt"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	cs := newChats(&Events{}, nil, nil, nil)
	turn := &turn{leave: func() {}}
	v := &view{info: chat{ID: "a", Folder: ownFolder()}, conversation: conversation{turn: turn}}
	cs.views["a"] = v
	for _, path := range []string{"~", "~/", filepath.VolumeName(home) + string(filepath.Separator), filepath.Dir(home), "~/.ssh", "~/work/.git", "~/note.txt"} {
		if _, err := (&openFolder{cs, v, turn}).Execute(t.Context(), agent.ToolContext{}, map[string]any{"path": path}); err == nil {
			t.Errorf("moved to %s", path)
		}
	}
	want := filepath.Join(home, "git", "notes")
	r, err := (&openFolder{cs, v, turn}).Execute(t.Context(), agent.ToolContext{}, map[string]any{"path": "~/git/notes"})
	if err != nil || !strings.Contains(r.Content, want) || v.info.Folder != want || !isFolder(want) {
		t.Errorf("moved to %q, %q, %v", v.info.Folder, r.Content, err)
	}
}

// TestEditScopeFollowsLinks checks always allowing edits doesn't cover Git's
// files, secrets, protected configuration files, or other folders when a link
// leads to them.
func TestEditScopeFollowsLinks(t *testing.T) {
	folder := t.TempDir()
	os.MkdirAll(filepath.Join(folder, ".git"), 0o755)
	os.MkdirAll(filepath.Join(folder, "src"), 0o755)
	for name, to := range map[string]string{
		"docs": ".git", "notes": ".env", "guide": "AGENTS.md", "out": t.TempDir(), "lib": "src",
	} {
		if err := os.Symlink(to, filepath.Join(folder, name)); err != nil {
			t.Skip(err)
		}
	}
	put(t, filepath.Join(folder, ".env"), "KEY=1\n")
	put(t, filepath.Join(folder, "AGENTS.md"), "rules\n")
	wantScope := editsScope + leadsTo(folder)
	for path, covered := range map[string]bool{
		"a.txt": true, "src/new/b.go": true, "lib/c.go": true,
		"docs/hooks/pre-commit": false, "notes": false, "guide": false,
		"out/x": false, ".git/config": false, "../x": false, "~/x": false, "~/../x": false, "./~/x": true, "~x": true,
		"AGENTS.md": false, ".bashrc": false, ".vscode/settings.json": false,
	} {
		scope := (&writeTool{}).ApprovalScopeIn(map[string]any{"path": path, "content": "x"}, folder)
		if got := scope == wantScope; got != covered {
			t.Errorf("%s covered = %v, want %v", path, got, covered)
		}
	}

	// Files inside an app-managed worktree still use the chat-wide edit scope,
	// while protected files inside the worktree keep per-file scopes.
	wt := filepath.Join(t.TempDir(), ".ollama", "worktrees", "repo-chat")
	if err := os.MkdirAll(wt, 0o755); err != nil {
		t.Fatal(err)
	}
	wantWT := editsScope + leadsTo(wt)
	for path, covered := range map[string]bool{"src/main.go": true, "AGENTS.md": false} {
		scope := (&writeTool{}).ApprovalScopeIn(map[string]any{"path": path, "content": "x"}, wt)
		if got := scope == wantWT; got != covered {
			t.Errorf("worktree %s covered = %v, want %v", path, got, covered)
		}
	}
}

// TestEditScopeValidation checks that folder-wide edit grants are rechecked
// before execution and cannot be reused across folders, external paths, or
// symlinks swapped in after approval.
func TestEditScopeValidation(t *testing.T) {
	newKeeper := func() keeper {
		return keeper{cs: newChats(&Events{}, nil, nil, nil), v: &view{}, t: &turn{}}
	}

	for _, kind := range []string{"write", "edit"} {
		t.Run(kind, func(t *testing.T) {
			makeTool := func() agent.Tool {
				if kind == "edit" {
					return &editTool{keeper: newKeeper()}
				}
				return &writeTool{keeper: newKeeper()}
			}
			makeArgs := func(path string) map[string]any {
				if kind == "edit" {
					return map[string]any{
						"path":  path,
						"edits": []any{map[string]any{"old_text": "before", "new_text": "after"}},
					}
				}
				return map[string]any{"path": path, "content": "after"}
			}
			wantRejected := func(t *testing.T, err error, desc string) {
				t.Helper()
				if err == nil || !strings.Contains(err.Error(), "file target changed after approval") {
					t.Fatalf("%s: err = %v, want file target changed after approval", desc, err)
				}
			}

			t.Run("rejects wrong folder and external path", func(t *testing.T) {
				folder, other, outside := t.TempDir(), t.TempDir(), t.TempDir()
				put(t, filepath.Join(folder, "a.txt"), "before")
				ext := filepath.Join(outside, "ext.txt")
				put(t, ext, "before")
				tool := makeTool()

				folderScope := tool.ApprovalScopeIn(makeArgs("a.txt"), folder)
				if !strings.HasPrefix(folderScope, editsScope) {
					t.Fatalf("scope = %q, want prefix %q", folderScope, editsScope)
				}
				otherScope := tool.ApprovalScopeIn(makeArgs("a.txt"), other)

				_, err := tool.Execute(t.Context(), agent.ToolContext{WorkingDir: folder, ApprovedScope: otherScope}, makeArgs("a.txt"))
				wantRejected(t, err, "folder-wide edit grant from another folder")
				_, err = tool.Execute(t.Context(), agent.ToolContext{WorkingDir: folder, ApprovedScope: folderScope}, makeArgs(ext))
				wantRejected(t, err, "folder-wide edit grant for an external file")
				if got := content(t, filepath.Join(folder, "a.txt")); got != "before" {
					t.Fatalf("local file changed unexpectedly: %q", got)
				}
				if got := content(t, ext); got != "before" {
					t.Fatalf("external file changed unexpectedly: %q", got)
				}

				if _, err := tool.Execute(t.Context(), agent.ToolContext{WorkingDir: folder, ApprovedScope: folderScope}, makeArgs("a.txt")); err != nil {
					t.Fatalf("valid folder-wide %s failed: %v", kind, err)
				}
				if got := content(t, filepath.Join(folder, "a.txt")); got != "after" {
					t.Fatalf("a.txt = %q, want %q", got, "after")
				}
			})

			for _, swap := range []struct {
				name   string
				target func(folder string) string
			}{
				{"escaping symlink", func(string) string { return t.TempDir() }},
				{"git directory", func(folder string) string { return filepath.Join(folder, ".git") }},
				{"protected directory", func(folder string) string { return filepath.Join(folder, ".vscode") }},
			} {
				t.Run("rejects "+swap.name+" swapped in after approval", func(t *testing.T) {
					folder := t.TempDir()
					sub := filepath.Join(folder, "sub")
					dest := swap.target(folder)
					for _, d := range []string{sub, dest} {
						if err := os.MkdirAll(d, 0o755); err != nil {
							t.Fatal(err)
						}
					}
					put(t, filepath.Join(sub, "a.txt"), "before")
					put(t, filepath.Join(dest, "a.txt"), "before")

					tool := makeTool()
					args := makeArgs(filepath.Join("sub", "a.txt"))
					scope := tool.ApprovalScopeIn(args, folder)
					if !strings.HasPrefix(scope, editsScope) {
						t.Fatalf("scope = %q, want prefix %q", scope, editsScope)
					}

					if err := os.RemoveAll(sub); err != nil {
						t.Fatal(err)
					}
					if err := os.Symlink(dest, sub); err != nil {
						t.Skip(err)
					}
					_, err := tool.Execute(t.Context(), agent.ToolContext{WorkingDir: folder, ApprovedScope: scope}, args)
					wantRejected(t, err, kind+" after swapping sub to "+swap.name)
					if got := content(t, filepath.Join(dest, "a.txt")); got != "before" {
						t.Fatalf("target file changed through swapped symlink: %q", got)
					}
				})
			}

			t.Run("rejects symlinked working folder swapped after approval", func(t *testing.T) {
				base := t.TempDir()
				first, second := filepath.Join(base, "first"), filepath.Join(base, "second")
				for _, d := range []string{first, second} {
					if err := os.MkdirAll(d, 0o755); err != nil {
						t.Fatal(err)
					}
					put(t, filepath.Join(d, "a.txt"), "before")
				}
				link := filepath.Join(base, "work")
				if err := os.Symlink(first, link); err != nil {
					t.Skip(err)
				}

				tool := makeTool()
				args := makeArgs("a.txt")
				scope := tool.ApprovalScopeIn(args, link)
				if !strings.HasPrefix(scope, editsScope) {
					t.Fatalf("scope = %q, want prefix %q", scope, editsScope)
				}

				if err := os.Remove(link); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(second, link); err != nil {
					t.Fatal(err)
				}
				_, err := tool.Execute(t.Context(), agent.ToolContext{WorkingDir: link, ApprovedScope: scope}, args)
				wantRejected(t, err, kind+" after repointing working folder symlink")
				if got := content(t, filepath.Join(second, "a.txt")); got != "before" {
					t.Fatalf("repointed folder file changed: %q", got)
				}
			})
		})
	}
}
