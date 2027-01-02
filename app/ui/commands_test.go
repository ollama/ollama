//go:build windows || darwin

package ui

import (
	"context"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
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
	os.MkdirAll(filepath.Join(folder, "~", "project"), 0o755)
	os.Symlink("/etc/hosts", filepath.Join(folder, "~", "project", "a.txt"))

	for _, command := range []string{
		"ls", "ls -la", "pwd", "cat a.txt", "head -n 5 a.txt", "wc -l a.txt", "rg TODO", "rg -n 'func main'",
		`find . -name "*.go"`, "ls ./", "git status", "git diff --stat", "git log -3", "git show HEAD",
	} {
		if _, ok := looking(t.Context(), command, folder); !ok {
			t.Errorf("%q asks", command)
		}
	}
	for _, command := range []string{
		"cat .env", "cat out", "cat '~/project/a.txt'", "cat /etc/passwd", "cat ../x", "ls ~", "rg --hidden x", "rg -uu x", "rg --pre=sh x",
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

// TestBackground checks a command that runs long goes on in the background
// while the reply carries on, and that the model hears how it ended when
// the person stops it.
func TestBackground(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the fake model runs a bash command")
	}
	was := foreground
	foreground = 300 * time.Millisecond
	t.Cleanup(func() { foreground = was })
	fake := &model{command: "echo started; sleep 30; echo late"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	snap := waitDone(t, s, chat.ID)
	tool := snap.Blocks[1]
	if tool.State != "running" || !tool.Away {
		t.Fatalf("the command = %+v", tool)
	}
	if req := fake.last(); !strings.Contains(req, "still running") || !strings.Contains(req, "started") {
		t.Errorf("the model heard %s", req)
	}

	handle[any](t, s, "command.stop", map[string]string{"id": chat.ID, "block": tool.ID})
	waitFor(t, s, chat.ID, func(b Block) bool { return b.ID == tool.ID && b.State == "stopped" })
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "how did it go?"})
	waitDone(t, s, chat.ID)
	if req := fake.last(); !strings.Contains(req, "was stopped by the user") {
		t.Errorf("the model didn't hear the command stopped: %s", req)
	}

	// Deleting its chat stops one, which it still says if it's brought back.
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b = waitFor(t, s, chat.ID, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	waitDone(t, s, chat.ID)
	handle[any](t, s, "chat.delete", map[string]string{"id": chat.ID})
	for deadline := time.Now().Add(10 * time.Second); s.chats.jobsIn(s.chats.deleted[chat.ID]) > 0 && time.Now().Before(deadline); {
		time.Sleep(10 * time.Millisecond)
	}
	handle[any](t, s, "chat.restore", map[string]string{"id": chat.ID})
	waitFor(t, s, chat.ID, func(o Block) bool { return o.ID == b.ID && o.State == "stopped" })
}

// TestEditStopsCommands checks changing a message stops the reply and the commands
// that came of it and of what followed, and waits for them, before the chat goes on
// from there; that what came before it, and in other chats, runs on; and that the
// model hears of the ones that are still part of the chat, and no others.
func TestEditStopsCommands(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the fake model runs a bash command")
	}
	was := foreground
	foreground = 200 * time.Millisecond
	t.Cleanup(func() { foreground = was })
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	dir := inFolder(t)
	// leave has a command go on in the background, and returns its message.
	leave := func(chat, name string) string {
		fake.mu.Lock()
		fake.command = "echo $$ > " + name + "; sleep 60"
		fake.mu.Unlock()
		handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "run it"})
		b := waitFor(t, s, chat, func(b Block) bool { return b.State == "waiting" })
		handle[any](t, s, "chat.approve", map[string]any{"id": chat, "block": b.ID, "allow": true})
		snap := waitDone(t, s, chat)
		at := slices.IndexFunc(snap.Blocks, func(o Block) bool { return o.ID == b.ID })
		if !snap.Blocks[at].Away {
			t.Fatalf("the command = %+v", snap.Blocks[at])
		}
		return snap.Blocks[at-1].ID
	}
	running := func(name string) bool {
		pid, err := strconv.Atoi(strings.TrimSpace(content(t, filepath.Join(dir, name))))
		if err != nil {
			t.Fatal(err)
		}
		p, err := os.FindProcess(pid)
		return err == nil && p.Signal(syscall.Signal(0)) == nil
	}

	other := handle[Summary](t, s, "chat.new", nil).ID
	leave(other, "other")
	chat := handle[Summary](t, s, "chat.new", nil).ID
	leave(chat, "first")
	second := leave(chat, "second")
	leave(chat, "third")
	handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "keep going"})
	waitFor(t, s, chat, func(b Block) bool { return b.Text == "On and on" })

	handle[any](t, s, "chat.edit", map[string]string{"id": chat, "block": second, "text": "hello"})
	for name, want := range map[string]bool{"other": true, "first": true, "second": false, "third": false} {
		if got := running(name); got != want {
			t.Errorf("changed the second message: the %s command runs = %v", name, got)
		}
	}
	snap := waitDone(t, s, chat)
	if got := blockKinds(snap.Blocks); got != "user tool text end user text end" || snap.Blocks[1].State != "running" {
		t.Errorf("blocks = %s: %+v", got, snap.Blocks)
	}
	if req := fake.last(); !strings.Contains(req, "first") || strings.Contains(req, "second") || strings.Contains(req, "third") || strings.Contains(req, "stopped") {
		t.Errorf("the model heard %s", req)
	}

	// The model hears how the first one ended, also once that message is changed.
	handle[any](t, s, "command.stop", map[string]string{"id": chat, "block": snap.Blocks[1].ID})
	waitFor(t, s, chat, func(b Block) bool { return b.State == "stopped" })
	handle[any](t, s, "chat.send", map[string]string{"id": chat, "text": "how did it go?"})
	snap = waitDone(t, s, chat)
	handle[any](t, s, "chat.edit", map[string]string{"id": chat, "block": snap.Blocks[7].ID, "text": "well?"})
	waitDone(t, s, chat)
	if req := fake.last(); strings.Contains(req, "how did it go?") || strings.Count(req, "was stopped by the user") != 1 {
		t.Errorf("the model heard %s", req)
	}
}

// jobsIn counts a chat's commands that are running.
func (cs *chats) jobsIn(v *view) int {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return len(v.jobs)
}

// TestStopCommand checks stopping a command stops only it: the reply goes
// on, and the model hears it was stopped.
func TestStopCommand(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the fake model runs a bash command")
	}
	fake := &model{command: "sleep 30"}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()

	chat := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": chat.ID, "text": "run it"})
	b := waitFor(t, s, chat.ID, func(b Block) bool { return b.Kind == "tool" && b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": chat.ID, "block": b.ID, "allow": true})
	// The block runs a moment before its command does.
	for deadline := time.Now().Add(10 * time.Second); s.chats.command(chat.ID, b.ID, true) != nil; time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the command didn't start")
		}
	}
	snap := waitDone(t, s, chat.ID)
	if tool := snap.Blocks[1]; tool.State != "stopped" {
		t.Errorf("the command = %+v", tool)
	}
	if req := fake.last(); !strings.Contains(req, "The user stopped this command") {
		t.Errorf("the model heard %s", req)
	}
}
