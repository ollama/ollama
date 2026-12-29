//go:build windows || darwin

package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/app/store"
)

func TestAutomaticUpgradeRequiresReadableSettings(t *testing.T) {
	root := t.TempDir()
	profile := filepath.Join(root, "profile")
	st := &store.Store{DBPath: filepath.Join(profile, "db.sqlite")}
	if err := st.SetSettings(store.Settings{AutoUpdateEnabled: false}); err != nil {
		t.Fatal(err)
	}
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}
	// Make the profile temporarily inaccessible, then bring it back.
	offline := filepath.Join(root, "offline")
	if err := os.Rename(profile, offline); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(profile, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	st = &store.Store{DBPath: st.DBPath}
	defer st.Close()
	if automaticUpgradeEnabled(st) {
		t.Error("automatic installation allowed with unreadable preferences")
	}
	if err := os.Remove(profile); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(offline, profile); err != nil {
		t.Fatal(err)
	}
	if automaticUpgradeEnabled(st) {
		t.Error("ignored saved opt-out")
	}
	if err := st.SetSettings(store.Settings{AutoUpdateEnabled: true}); err != nil {
		t.Fatal(err)
	}
	if !automaticUpgradeEnabled(st) {
		t.Error("automatic installation disabled after opt-in")
	}
}

func TestDispatchURLSchemeRequest(t *testing.T) {
	tests := []struct {
		name        string
		request     string
		wantConnect bool
		wantOpen    bool
		wantApps    bool
		wantErr     bool
	}{
		{name: "bare URL opens app", request: "ollama://", wantOpen: true},
		{name: "root URL opens app", request: "ollama:///", wantOpen: true},
		{name: "apps URL opens Apps", request: "ollama://apps", wantApps: true},
		{name: "apps path opens Apps", request: "ollama:///apps", wantApps: true},
		{name: "apps trailing slash opens Apps", request: "ollama://apps/", wantApps: true},
		{name: "connect URL starts connection", request: "ollama://connect", wantConnect: true},
		{name: "connect path starts connection", request: "ollama:///connect", wantConnect: true},
		{name: "unsupported URL", request: "ollama://unsupported", wantErr: true},
		{name: "invalid URL", request: "ollama://%", wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			connected := false
			opened := false
			openedApps := false
			err := dispatchURLSchemeRequest(
				tt.request,
				func() { connected = true },
				func() { opened = true },
				func() { openedApps = true },
			)
			if (err != nil) != tt.wantErr {
				t.Fatalf("dispatchURLSchemeRequest() error = %v, wantErr %v", err, tt.wantErr)
			}
			if connected != tt.wantConnect {
				t.Errorf("connect called = %v, want %v", connected, tt.wantConnect)
			}
			if opened != tt.wantOpen {
				t.Errorf("open called = %v, want %v", opened, tt.wantOpen)
			}
			if openedApps != tt.wantApps {
				t.Errorf("open Apps called = %v, want %v", openedApps, tt.wantApps)
			}
		})
	}
}

func TestRunInitialWindowsUIWithBareURL(t *testing.T) {
	hiddenCalls := 0
	urlCalls := 0
	windowCalls := 0
	openCalls := 0

	runInitialWindowsUI(
		false,
		"ollama://",
		func() { hiddenCalls++ },
		func(request string) {
			urlCalls++
			err := dispatchURLSchemeRequest(request,
				func() { t.Fatal("unexpected sign-in") },
				func() { openCalls++ },
				func() { t.Fatal("unexpected Apps navigation") },
			)
			if err != nil {
				t.Fatalf("dispatchURLSchemeRequest() error = %v", err)
			}
		},
		func(path string) {
			windowCalls++
		},
	)

	if urlCalls != 1 {
		t.Fatalf("URL handled %d times, want 1", urlCalls)
	}
	if openCalls != 1 {
		t.Errorf("app opened %d times, want 1", openCalls)
	}
	if hiddenCalls != 0 {
		t.Errorf("hidden startup called %d times, want 0", hiddenCalls)
	}
	if windowCalls != 0 {
		t.Errorf("window opened %d times, want 0", windowCalls)
	}
}

func TestRunInitialWindowsUIWithAppsURL(t *testing.T) {
	appsCalls := 0
	runInitialWindowsUI(
		false,
		"ollama://apps",
		func() { t.Fatal("unexpected hidden startup") },
		func(request string) {
			err := dispatchURLSchemeRequest(request,
				func() { t.Fatal("unexpected sign-in") },
				func() { t.Fatal("unexpected home navigation") },
				func() { appsCalls++ },
			)
			if err != nil {
				t.Fatalf("dispatchURLSchemeRequest() error = %v", err)
			}
		},
		func(string) { t.Fatal("unexpected window") },
	)
	if appsCalls != 1 {
		t.Fatalf("Apps opened %d times, want 1", appsCalls)
	}
}

func TestRunInitialWindowsUIOpensTheChat(t *testing.T) {
	var path string
	runInitialWindowsUI(
		false,
		"",
		func() { t.Fatal("unexpected hidden startup") },
		func(string) { t.Fatal("unexpected URL handling") },
		func(p string) { path = p },
	)
	if path != "/" {
		t.Fatalf("path = %q, want /", path)
	}
}
