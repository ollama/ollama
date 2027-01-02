//go:build windows || darwin

package ui

import (
	"context"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
)

// TestLooksOnly checks the commands that run without asking are the ones
// that only look around the folder.
func TestLooksOnly(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("every command asks on Windows")
	}
	home := t.TempDir()
	t.Setenv("HOME", home)
	folder := filepath.Join(home, "project")
	os.MkdirAll(folder, 0o755)
	put(t, filepath.Join(folder, "a.txt"), "hi\n")
	put(t, filepath.Join(folder, ".env"), "KEY=1\n")
	os.Symlink("/etc/hosts", filepath.Join(folder, "out"))

	for _, command := range []string{
		"ls", "ls -la", "pwd", "cat a.txt", "head -n 5 a.txt", "wc -l a.txt", "rg TODO", "rg -n 'func main'",
		`find . -name "*.go"`, "ls ./", "git status", "git diff --stat", "git log -3", "git show HEAD",
	} {
		if _, ok := looking(t.Context(), command, folder); !ok {
			t.Errorf("%q asks", command)
		}
	}
	for _, command := range []string{
		"cat .env", "cat out", "cat /etc/passwd", "cat ../x", "ls ~", "rg --hidden x", "rg -uu x", "rg --pre=sh x",
		"find . -delete", "find . -exec rm {} ;", "find -L .", "git push", "git -c x=y status", "git diff --output=x",
		"echo hi > a.txt", "ls | sh", "cat $(x)", "rm a.txt", "cat *", "ls; rm a.txt", "npm test", "/bin/ls",
		"cat 'a.txt", "", "git log --outpu=x", "git diff --ext-d", "git show HEAD:.env", "git log --show-signature",
		"rg --no-ignore-vcs x", "rg --hostname-bin id x", "rg -f .env x", "cat later.txt",
	} {
		if _, ok := looking(t.Context(), command, folder); ok {
			t.Errorf("%q doesn't ask", command)
		}
	}
	if _, ok := looking(t.Context(), "ls", home); ok {
		t.Error("looking around the home folder doesn't ask")
	}
	private := filepath.Join(home, ".ssh")
	if err := os.Mkdir(private, 0o700); err != nil {
		t.Fatal(err)
	}
	if _, ok := looking(t.Context(), "ls .", private); ok {
		t.Error("looking around a private folder doesn't ask")
	}
}

// TestLookingSkipsSecrets checks rg leaves out the folder's secrets, though it's
// told to look in hidden files by a glob.
func TestLookingSkipsSecrets(t *testing.T) {
	if _, err := exec.LookPath("rg"); err != nil || runtime.GOOS == "windows" {
		t.Skip("rg isn't here")
	}
	folder := t.TempDir()
	for _, name := range []string{"a.txt", ".env", "server.key", ".ssh/config"} {
		os.MkdirAll(filepath.Dir(filepath.Join(folder, name)), 0o755)
		put(t, filepath.Join(folder, name), "SECRET\n")
	}
	for _, command := range []string{"rg SECRET", "rg SECRET -g '*'", "rg SECRET --glob=.env", "rg -g '.en?' -g '*.txt' -- SECRET", "rg -g '**/config' SECRET -g a.txt"} {
		run, ok := looking(t.Context(), command, folder)
		if !ok {
			t.Errorf("%q asks", command)
			continue
		}
		r, _ := (&tools.Bash{}).Execute(context.Background(), agent.ToolContext{WorkingDir: folder}, map[string]any{"command": run})
		if strings.Contains(strings.ReplaceAll(r.Content, "a.txt:SECRET\n", ""), "SECRET") {
			t.Errorf("%q found %q", command, r.Content)
		}
	}
}

// TestEditStopsCommand checks changing a message stops the command its reply was
// running before the chat goes on from there, and the model doesn't hear of it.
func TestEditStopsCommand(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the fake model runs a bash command")
	}
	fake := &model{command: "echo $$ > pid; sleep 60"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	dir := inFolder(t)

	chat := handle[Summary](t, s, "chat.new", nil).ID
	handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "run it"})
	b := waitFor(t, s, chat, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat, "block": b.ID, "allow": true})
	var pid int
	for deadline := time.Now().Add(10 * time.Second); pid == 0; time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the command didn't start")
		}
		data, _ := os.ReadFile(filepath.Join(dir, "pid"))
		pid, _ = strconv.Atoi(strings.TrimSpace(string(data)))
	}

	sent := handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat}).Blocks[0].ID
	handle[any](t, s, "chat.edit", map[string]string{"id": chat, "block": sent, "text": "hello"})
	if p, err := os.FindProcess(pid); err == nil && p.Signal(syscall.Signal(0)) == nil {
		t.Error("the command runs on")
	}
	snap := waitDone(t, s, chat)
	if got := blockKinds(snap.Blocks); got != "user text end" {
		t.Errorf("blocks = %s: %+v", got, snap.Blocks)
	}
	if req := fake.last(); strings.Contains(req, "sleep 60") || strings.Contains(req, "stopped") {
		t.Errorf("the model heard %s", req)
	}
}

// TestStopCommand checks that only the command running now can be stopped.
// Stopping it goes on to the next one. Deleting the chat stops them all.
func TestStopCommand(t *testing.T) {
	fake := &model{command: "echo started; sleep 30", moreCommands: []string{"echo second"}}
	if runtime.GOOS == "windows" {
		fake.command = "[Console]::WriteLine('started'); Start-Sleep -Seconds 30"
	}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	start := func(t *testing.T) Snapshot {
		t.Helper()
		id := handle[Summary](t, s, "chat.new", nil).ID
		handle[any](t, s, "chat.send", map[string]string{"id": id, "text": "run it"})
		b := waitFor(t, s, id, func(b Block) bool { return b.State == "waiting" })
		handle[any](t, s, "chat.approve", map[string]any{"id": id, "block": b.ID, "allow": true})
		waitFor(t, s, id, func(b Block) bool { return b.State == "running" && strings.Contains(b.Output, "started") })
		return handle[Snapshot](t, s, "chat.open", map[string]string{"id": id})
	}

	t.Run("stop one", func(t *testing.T) {
		snap := start(t)
		id := snap.Chat.ID
		first := snap.Blocks[1]
		if got := blockKinds(snap.Blocks); got != "user tool" || first.State != "running" {
			t.Errorf("before stopping: %s, %s", got, first.State)
		}
		handle[any](t, s, "command.stop", map[string]string{"id": id, "block": first.ID})
		second := waitFor(t, s, id, func(b Block) bool { return b.State == "waiting" })
		if s.chats.stopCommand(id, second.ID) == nil {
			t.Error("stopped a command that hadn't started")
		}
		handle[any](t, s, "chat.approve", map[string]any{"id": id, "block": second.ID, "allow": true})
		done := waitDone(t, s, id)
		if done.Blocks[1].State != "stopped" || done.Blocks[2].State != "done" || !strings.Contains(done.Blocks[2].Output, "second") {
			t.Errorf("after stopping: %+v", done.Blocks)
		}
		if req := fake.last(); !strings.Contains(req, "The user stopped this command") {
			t.Errorf("the model heard %s", req)
		}
	})

	t.Run("delete and undo", func(t *testing.T) {
		snap := start(t)
		args := map[string]string{"id": snap.Chat.ID}
		handle[any](t, s, "chat.delete", args)
		handle[any](t, s, "chat.restore", args)
		back := handle[Snapshot](t, s, "chat.open", args)
		if blockKinds(back.Blocks) != "user tool end" || back.Blocks[1].State != "stopped" {
			t.Errorf("after undo: %+v", back.Blocks)
		}
		if s.chats.stopCommand(snap.Chat.ID, snap.Blocks[1].ID) == nil {
			t.Error("a stopped command came back with the chat")
		}
	})
}
