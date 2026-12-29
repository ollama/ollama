package main

import (
	"testing"
	"testing/synctest"
	"time"
)

func TestClaudeRestart(t *testing.T) {
	const path = "/Applications/Claude.app"
	for _, tt := range []struct {
		name      string
		open      bool
		exitEarly bool
		quit      bool
		exitAfter time.Duration
		wantWait  time.Duration
		migrate   bool
		reopen    string
	}{
		{name: "already closed", migrate: true},
		{name: "closed before confirmation", open: true, exitEarly: true, migrate: true},
		{name: "confirmed", open: true, quit: true, exitAfter: time.Second, wantWait: time.Second, migrate: true, reopen: path},
		{name: "quit refused", open: true},
		{name: "quit timed out", open: true, quit: true, exitAfter: time.Hour, wantWait: 30 * time.Second},
	} {
		t.Run(tt.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				open := tt.open
				asked, quitting := false, false
				start := time.Now()
				running := func() bool {
					return open && (!quitting || time.Since(start) < tt.exitAfter)
				}
				ask := func() claudeRestart {
					if asked || !open {
						t.Fatal("unexpected restart prompt")
					}
					asked = true
					// Leaving the window hidden must not start the quit timeout.
					time.Sleep(time.Hour)
					start = time.Now()
					open = !tt.exitEarly
					return claudeRestart{pid: 42, path: path}
				}
				quit := func(pid int) bool {
					if !asked || !open || quitting || pid != 42 {
						t.Fatalf("unexpected quit of pid %d", pid)
					}
					quitting = true
					return tt.quit
				}
				reopen, migrate := closeClaude(running, ask, quit)
				if asked != tt.open || quitting != (tt.open && !tt.exitEarly) ||
					migrate != tt.migrate || reopen != tt.reopen || time.Since(start) != tt.wantWait {
					t.Fatalf("asked=%t quit=%t migrate=%t reopen=%q waited=%v", asked, quitting, migrate, reopen, time.Since(start))
				}
			})
		})
	}
}
