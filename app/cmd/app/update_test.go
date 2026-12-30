//go:build darwin || windows

package main

import (
	"context"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/app/ui"
	"github.com/ollama/ollama/app/updater"
)

func TestClearObsoleteOffer(t *testing.T) {
	pending := true
	var state ui.UpdateState
	c := updateController{
		pending: func() bool { return pending },
		show:    func(s ui.UpdateState, _ string) { state = s },
	}
	c.offer("v2-rc1")
	c.clearObsolete()
	if state != ui.UpdateReady {
		t.Fatal("lost a valid offer")
	}
	pending = false
	c.clearObsolete()
	if state != ui.UpdateNone || c.version != "" {
		t.Fatal("kept a preview offer after opting out")
	}
}

func TestManualUpdate(t *testing.T) {
	for _, tc := range []struct {
		name                   string
		installErr, restartErr error
		pending                bool
		want                   ui.UpdateState
		message                string
	}{
		{"successful handoff", nil, nil, false, ui.UpdateInstalling, ""},
		{"cancelled", context.Canceled, nil, true, ui.UpdateReady, ""},
		{"permission", os.ErrPermission, nil, true, ui.UpdateReady, "write access"},
		{"helper timeout", context.DeadlineExceeded, nil, true, ui.UpdateReady, "too long"},
		{"discarded", errors.New("invalid archive"), nil, false, ui.UpdateNone, "no longer available"},
		{"manual replacement", updater.ErrUpdateObsolete, nil, false, ui.UpdateNone, "Reopen"},
		{"launch failed", nil, errors.New("launch"), false, ui.UpdateNone, "restart"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var states []ui.UpdateState
				var messages []string
				starts, restarts := 0, 0
				release := make(chan struct{})
				c := updateController{
					install: func() error {
						starts++
						<-release
						return tc.installErr
					},
					restart: func() error { restarts++; return tc.restartErr },
					pending: func() bool { return tc.pending },
					show:    func(s ui.UpdateState, _ string) { states = append(states, s) },
					report:  func(m string) { messages = append(messages, m) },
				}
				_ = c.start() // A click after the offer was cleared is inert.
				c.offer("v2")
				_ = c.start()
				synctest.Wait()
				// Simulate a slow helper. A late check and a second click on a
				// different surface must not reset progress or start another install.
				time.Sleep(2 * time.Minute)
				c.offer("v2")
				_ = c.start()
				synctest.Wait()
				if starts != 1 || restarts != 0 || !slices.Equal(states, []ui.UpdateState{ui.UpdateReady, ui.UpdateInstalling}) {
					t.Fatalf("during preparation: starts=%d restarts=%d states=%v", starts, restarts, states)
				}
				close(release)
				synctest.Wait()
				if (restarts == 1) != (tc.installErr == nil) || states[len(states)-1] != tc.want {
					t.Fatalf("restarts=%d states=%v", restarts, states)
				}
				if tc.message == "" && len(messages) != 0 || tc.message != "" && (len(messages) != 1 || !strings.Contains(messages[0], tc.message)) {
					t.Fatalf("messages=%q, want %q", messages, tc.message)
				}
				_ = c.start()
				synctest.Wait()
				if (starts == 2) != (tc.want == ui.UpdateReady) {
					t.Fatalf("unexpected retry: %d starts", starts)
				}
			})
		})
	}
}
