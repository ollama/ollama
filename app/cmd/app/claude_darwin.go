package main

// #include "window_darwin.h"
import "C"

import (
	"log/slog"
	"os/exec"
	"time"

	"github.com/ollama/ollama/cmd/launch"
)

// The sheet names the copy of Claude the person agreed to restart.
// An empty path means Claude was already closed when the window opened.
type claudeRestart struct {
	pid  int
	path string
}

var claudeChoice = make(chan claudeRestart, 1)

//export claudeRestartChoice
func claudeRestartChoice(pid C.int, path *C.char) {
	claudeChoice <- claudeRestart{int(pid), C.GoString(path)}
}

func migrateClaude() {
	c := &launch.ClaudeDesktop{}
	for {
		err := c.PrepareMigration()
		if err == nil {
			break
		}
		slog.Warn("failed to load Claude Desktop models", "error", err)
		time.Sleep(time.Minute)
	}
	if !c.UsesOllamaGateway() {
		return
	}

	reopen, ok := closeClaude(
		func() bool { return bool(C.claudeRunning()) },
		func() claudeRestart {
			C.askToRestartClaude()
			return <-claudeChoice
		},
		func(pid int) bool { return c.UsesOllamaGateway() && bool(C.quitClaude(C.int(pid))) },
	)
	if !ok {
		slog.Warn("Claude Desktop did not quit, leaving its profile unchanged")
		return
	}
	if err := c.MoveToServer(); err != nil {
		slog.Warn("failed to move Claude Desktop to the server", "error", err)
	}
	if reopen != "" {
		if err := exec.Command("/usr/bin/open", reopen).Run(); err != nil {
			slog.Warn("failed to reopen Claude Desktop", "error", err)
		}
	}
}

// Claude saves its settings on exit. Wait only after the person clicks
// Restart Claude, and only reopen a copy we actually asked to quit.
func closeClaude(running func() bool, ask func() claudeRestart, quit func(int) bool) (reopen string, closed bool) {
	if !running() {
		return "", true
	}
	choice := ask()
	if !running() {
		return "", true
	}
	if choice.path == "" || !quit(choice.pid) {
		return "", false
	}
	deadline := time.Now().Add(30 * time.Second)
	for running() {
		if !time.Now().Before(deadline) {
			return "", false
		}
		time.Sleep(200 * time.Millisecond)
	}
	return choice.path, true
}
