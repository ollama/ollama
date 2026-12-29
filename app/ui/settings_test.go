//go:build windows || darwin

package ui

import (
	"database/sql"
	"encoding/json"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/app/store"
)

func TestConcurrentSettingsChanges(t *testing.T) {
	path := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, path)
	defer s.Close()
	o, err := s.ollama(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	o.ContextLength = 8192

	// Hold the writer so overlapping requests can read the same old row.
	db, err := sql.Open("sqlite3", path+"?_txlock=immediate")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	tx, err := db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	defer tx.Rollback()
	done := make(chan error, 4)
	go func() { done <- s.setPrefs(json.RawMessage(`{"agent":false}`)) }()
	go func() { done <- s.setPrefs(json.RawMessage(`{"appearance":"dark"}`)) }()
	go func() { done <- s.setOllama(o) }()
	go func() { done <- s.finishOnboarding() }()
	time.Sleep(100 * time.Millisecond)
	if err := tx.Rollback(); err != nil {
		t.Fatal(err)
	}
	for range 4 {
		if err := <-done; err != nil {
			t.Error(err)
		}
	}
	got, err := s.Store.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if got.Agent || got.Appearance != "dark" || got.ContextLength != 8192 || got.OnboardingVersion != store.CurrentOnboardingVersion {
		t.Errorf("lost settings change: %+v", got)
	}
	s.chats.mu.Lock()
	defer s.chats.mu.Unlock()
	if p := s.chats.prefs; p.Agent || p.Appearance != "dark" {
		t.Errorf("chat preferences = %+v", p)
	}
}

// TestRestarts checks Ollama starts again only for what it reads as it starts.
func TestRestarts(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	restarts := 0
	s.Host.RestartServer = func() { restarts++ }
	folder := t.TempDir()
	for _, tt := range []struct {
		what   string
		change func(*Ollama)
		want   bool
	}{
		{"nothing", func(*Ollama) {}, false},
		{"updates", func(o *Ollama) { o.AutoUpdate = !o.AutoUpdate }, false},
		{"the context window", func(o *Ollama) { o.ContextLength = 8192 }, true},
		{"where models are", func(o *Ollama) { o.Models = folder }, true},
		{"nothing since", func(*Ollama) {}, false},
		{"back to the usual place", func(o *Ollama) { o.Models = "" }, true},
	} {
		o, err := s.ollama(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		tt.change(&o)
		was := restarts
		handle[any](t, s, "ollama.set", map[string]any{"ollama": o})
		if (restarts > was) != tt.want {
			t.Errorf("changing %s: %d restarts", tt.what, restarts-was)
		}
	}

	// The usual place follows OLLAMA_MODELS, whatever else is saved.
	handle[any](t, s, "prefs.set", map[string]any{"prefs": map[string]bool{"developer": true}})
	t.Setenv("OLLAMA_MODELS", folder)
	if o, err := s.ollama(t.Context()); err != nil || o.Models != folder || !o.ModelsDefault {
		t.Errorf("with OLLAMA_MODELS, models are in %q, %v", o.Models, err)
	}
}
