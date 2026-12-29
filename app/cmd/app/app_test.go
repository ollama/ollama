//go:build windows || darwin

package main

import (
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/app/ui"
)

type testLoginItem struct{ enabled bool }

func (item *testLoginItem) Status() (ui.LoginStatus, error) {
	return ui.LoginStatus{Enabled: item.enabled}, nil
}

func (item *testLoginItem) SetEnabled(enabled bool) error {
	item.enabled = enabled
	return nil
}

func TestLoginItemFirstRun(t *testing.T) {
	path := filepath.Join(t.TempDir(), "app.sqlite")
	st := &store.Store{DBPath: path}
	defer st.Close()
	if err := st.SetHasCompletedFirstRun(false); err != nil {
		t.Fatal(err)
	}
	item := &testLoginItem{}
	if err := setupLoginItem(st, item); err != nil || !item.enabled {
		t.Fatalf("first run: enabled = %v, err = %v", item.enabled, err)
	}

	// A manual launch or update after opting out must leave it off.
	item.enabled = false
	next := &store.Store{DBPath: path}
	defer next.Close()
	if err := setupLoginItem(next, item); err != nil || item.enabled {
		t.Fatalf("next run: enabled = %v, err = %v", item.enabled, err)
	}

	// An unreadable first-run flag isn't permission to register again.
	broken := &store.Store{DBPath: t.TempDir()}
	if err := setupLoginItem(broken, item); err == nil || item.enabled {
		t.Fatalf("unreadable database: enabled = %v, err = %v", item.enabled, err)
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
