//go:build windows

package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
)

func TestLoginShortcut(t *testing.T) {
	dir := t.TempDir()
	link := loginShortcut{
		source: filepath.Join(dir, "Ollama.lnk"),
		path:   filepath.Join(dir, "Startup", "test-ollama.lnk"),
	}
	if err := link.SetEnabled(true); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing installer shortcut: %v", err)
	}
	if err := os.WriteFile(link.source, []byte("original"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, on := range []bool{true, true, false, false, true} {
		if err := link.SetEnabled(on); err != nil {
			t.Fatal(err)
		}
		status, err := link.Status()
		if err != nil || status.Enabled != on {
			t.Fatalf("enabled = %v: got %+v, err = %v", on, status, err)
		}
		if on {
			if data, err := os.ReadFile(link.path); err != nil || string(data) != "original" {
				t.Fatalf("startup shortcut: %q, %v", data, err)
			}
		}
	}
	if err := os.Remove(link.source); err != nil {
		t.Fatal(err)
	}
	if err := link.SetEnabled(false); err != nil {
		t.Fatalf("couldn't disable startup without the installer shortcut: %v", err)
	}
}

func TestPrepareWindowsUpdate(t *testing.T) {
	for _, ready := range []bool{true, false} {
		synctest.Test(t, func(t *testing.T) {
			release := make(chan struct{})
			quit := false
			prepareWindowsUpdate(func() bool {
				<-release
				return ready
			}, func() { quit = true })
			synctest.Wait()
			if quit {
				t.Fatal("quit before preparation finished")
			}
			close(release)
			synctest.Wait()
			if quit != ready {
				t.Fatalf("helper ready = %v, quit = %v", ready, quit)
			}
		})
	}
}
