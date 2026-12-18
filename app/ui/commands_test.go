//go:build windows || darwin

package ui

import (
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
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
		`find . -name "*.go"`, "git status", "git diff --stat", "git log -3", "git show HEAD",
	} {
		if !looksOnly(command, folder) {
			t.Errorf("%q asks", command)
		}
	}
	for _, command := range []string{
		"cat .env", "cat out", "cat /etc/passwd", "cat ../x", "ls ~", "rg --hidden x", "rg -uu x", "rg --pre=sh x",
		"find . -delete", "find . -exec rm {} ;", "find -L .", "git push", "git -c x=y status", "git diff --output=x",
		"echo hi > a.txt", "ls | sh", "cat $(x)", "rm a.txt", "cat *", "ls; rm a.txt", "npm test", "/bin/ls",
		"cat 'a.txt", "",
	} {
		if looksOnly(command, folder) {
			t.Errorf("%q doesn't ask", command)
		}
	}
	if looksOnly("ls", home) {
		t.Error("looking around the home folder doesn't ask")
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
