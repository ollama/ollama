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
					install: func(reopen string) error {
						starts++
						if starts == 1 && reopen != "chat/first" || starts == 2 && reopen != "" {
							t.Errorf("install %d reopens %q", starts, reopen)
						}
						<-release
						return tc.installErr
					},
					restart: func(reopen string) error {
						restarts++
						if reopen != "chat/first" {
							t.Errorf("restart reopens %q", reopen)
						}
						return tc.restartErr
					},
					pending: func() bool { return tc.pending },
					show:    func(s ui.UpdateState, _ string) { states = append(states, s) },
					report:  func(m string) { messages = append(messages, m) },
				}
				_ = c.start("") // A click after the offer was cleared is inert.
				c.offer("v2")
				_ = c.start("chat/first")
				synctest.Wait()
				// Simulate a slow helper. A late check and a second click on a
				// different surface must not reset progress or start another install.
				time.Sleep(2 * time.Minute)
				c.offer("v2")
				_ = c.start("settings")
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
				_ = c.start("")
				synctest.Wait()
				if (starts == 2) != (tc.want == ui.UpdateReady) {
					t.Fatalf("unexpected retry: %d starts", starts)
				}
			})
		})
	}
}

func TestUpdateLaunch(t *testing.T) {
	for _, tc := range []struct {
		name                   string
		hidden, upgraded, fast bool
		view                   string
		wantHidden             bool
		wantView               string
	}{
		{"foreground", false, true, true, "chat/abc", false, "chat/abc"},
		{"setup failed", false, false, true, "settings", false, "settings"},
		{"background", true, true, true, "", true, ""},
		{"background after failure", true, false, true, "", true, ""},
		{"older updater", false, true, false, "", true, ""},
		{"login", true, true, true, "chat/abc", true, ""},
		{"ordinary launch", false, false, false, "chat/abc", false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hidden, view := updateLaunch(tc.hidden, tc.upgraded, tc.fast, tc.view)
			if hidden != tc.wantHidden || view != tc.wantView {
				t.Fatalf("got hidden=%v, view=%q", hidden, view)
			}
		})
	}
}
