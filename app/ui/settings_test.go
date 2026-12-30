//go:build windows || darwin

package ui

import (
	"database/sql"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/app/store"
)

type testLoginItem struct {
	status LoginStatus
	err    error
}

func (item *testLoginItem) Status() (LoginStatus, error) { return item.status, nil }
func (item *testLoginItem) SetEnabled(enabled bool) error {
	if item.err != nil || item.status.Locked {
		return item.err
	}
	item.status.Enabled = enabled
	return nil
}

func TestLoginItemFirstRun(t *testing.T) {
	for _, tt := range []struct {
		name   string
		fail   bool
		optOut bool
		locked bool
	}{
		{name: "success"},
		{name: "retry", fail: true},
		{name: "opt out after failure", fail: true, optOut: true},
		{name: "requires approval", locked: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "app.sqlite")
			st := &store.Store{DBPath: path}
			defer st.Close()
			if err := st.SetHasCompletedFirstRun(false); err != nil {
				t.Fatal(err)
			}
			item := &testLoginItem{status: LoginStatus{Locked: tt.locked}}
			if tt.fail {
				item.err = errors.New("registration unavailable")
			}
			s := &Server{Store: st, Host: Host{LoginItem: item}}
			if err := s.setupLoginItem(); !errors.Is(err, item.err) || item.status.Enabled != (!tt.fail && !tt.locked) {
				t.Fatalf("first launch: status = %+v, err = %v", item.status, err)
			}
			item.err = nil
			if tt.optOut {
				handle[LoginStatus](t, s, "startup.set", map[string]bool{"enabled": false})
			}

			// Simulate an absent item on the next launch. Only a failed
			// registration without a later choice should be retried.
			item.status = LoginStatus{}
			next := &Server{Store: &store.Store{DBPath: path}, Host: s.Host}
			defer next.Store.Close()
			if err := next.setupLoginItem(); err != nil || item.status.Enabled != (tt.fail && !tt.optOut) {
				t.Fatalf("second launch: status = %+v, err = %v", item.status, err)
			}
		})
	}
}

func TestLoginItemUnreadableStore(t *testing.T) {
	item := &testLoginItem{}
	s := &Server{Store: &store.Store{DBPath: t.TempDir()}, Host: Host{LoginItem: item}}
	if err := s.setupLoginItem(); err == nil || item.status.Enabled {
		t.Fatalf("unreadable database: status = %+v, err = %v", item.status, err)
	}
}

func TestStartAtLogin(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	s.Host.RestartServer = func() { t.Fatal("changing startup restarted the server") }
	if got := handle[any](t, s, "startup.get", nil); got != nil {
		t.Fatalf("without a login item: %v", got)
	}
	item := &testLoginItem{status: LoginStatus{Enabled: true}}
	s.Host.LoginItem = item
	for _, enabled := range []bool{false, true, false} {
		got := handle[LoginStatus](t, s, "startup.set", map[string]bool{"enabled": enabled})
		if got.Enabled != enabled || item.status.Enabled != enabled {
			t.Fatalf("setting startup to %v: got %+v, OS has %+v", enabled, got, item.status)
		}
	}
	o := handle[Ollama](t, s, "ollama.get", nil)
	o.AutoUpdate = !o.AutoUpdate
	handle[Ollama](t, s, "ollama.set", map[string]any{"ollama": o})
	if item.status.Enabled {
		t.Fatal("changing updates re-enabled startup")
	}
	handle[Ollama](t, s, "ollama.reset", nil)
	if !item.status.Enabled {
		t.Fatal("reset didn't restore startup")
	}
	if _, err := s.Handle(t.Context(), "startup.set", []byte(`{}`)); err == nil || !item.status.Enabled {
		t.Fatalf("missing choice: got %+v, err = %v", item.status, err)
	}
	item.err = errors.New("permission denied")
	if _, err := s.Handle(t.Context(), "startup.set", []byte(`{"enabled":false}`)); !errors.Is(err, item.err) {
		t.Fatalf("changing startup: %v", err)
	}
	item.status = LoginStatus{Locked: true}
	if got := handle[LoginStatus](t, s, "startup.get", nil); got != item.status {
		t.Fatalf("disabled outside Ollama: got %+v", got)
	}
}

func TestLegacyThinkingSwitch(t *testing.T) {
	toggle := Efforts{Levels: []string{"off", "on"}}
	levels := Efforts{Levels: []string{"low", "high"}}
	for _, enabled := range []bool{true, false} {
		for _, level := range []string{"", "high"} {
			p := savedPrefs(store.Settings{ThinkEnabled: enabled, ThinkLevel: level})
			if got := toggle.choice(p.Effort, p.thinkEnabled); got != effort(enabled) {
				t.Errorf("switch %v with level %q gave %q", enabled, level, got)
			}
			if got := levels.choice(p.Effort, p.thinkEnabled); got != level {
				t.Errorf("level %q with switch %v gave %q", level, enabled, got)
			}
		}
	}
	if got := toggle.choice("off", true); got != "off" {
		t.Errorf("chat's explicit setting lost: %q", got)
	}
}

func TestConcurrentSettingsChanges(t *testing.T) {
	path := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, path)
	defer s.Close()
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
	done := make(chan error, 5)
	go func() { done <- s.setPrefs(json.RawMessage(`{"agent":false}`)) }()
	go func() { done <- s.setPrefs(json.RawMessage(`{"appearance":"dark"}`)) }()
	go func() { done <- s.setOllama(json.RawMessage(`{"contextLength":8192}`)) }()
	go func() { done <- s.setOllama(json.RawMessage(`{"autoUpdate":false}`)) }()
	go func() { done <- s.finishOnboarding() }()
	time.Sleep(100 * time.Millisecond)
	if err := tx.Rollback(); err != nil {
		t.Fatal(err)
	}
	for range 5 {
		if err := <-done; err != nil {
			t.Error(err)
		}
	}
	got, err := s.Store.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if got.Agent || got.Appearance != "dark" || got.ContextLength != 8192 || got.AutoUpdateEnabled || got.OnboardingVersion != store.CurrentOnboardingVersion {
		t.Errorf("lost settings change: %+v", got)
	}
	s.chats.mu.Lock()
	defer s.chats.mu.Unlock()
	if p := s.chats.prefs; p.Agent || p.Appearance != "dark" {
		t.Errorf("chat preferences = %+v", p)
	}
}

func TestOllamaEditsOnlyChangeSuppliedSettings(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	var updates []bool
	s.Host.AutoUpdate = func(on bool) { updates = append(updates, on) }
	set := func(change map[string]any) Ollama {
		t.Helper()
		return handle[Ollama](t, s, "ollama.set", map[string]any{"ollama": change})
	}
	folder := t.TempDir()
	set(map[string]any{"models": folder, "contextLength": 8192, "expose": true})
	o := set(map[string]any{"autoUpdate": false})
	if !o.Expose || o.Models != folder || o.ContextLength != 8192 {
		t.Fatalf("changing updates overwrote another field: %+v", o)
	}
	set(map[string]any{"cloud": false, "expose": false})
	o = set(map[string]any{"contextLength": 0})
	if o.AutoUpdate || o.Expose || o.Cloud || o.ContextLength != 0 || o.Models != folder {
		t.Fatalf("changing context overwrote another field: %+v", o)
	}
	if len(updates) != 1 || updates[0] {
		t.Errorf("update changes = %v, want [false]", updates)
	}
}

func TestUpdateState(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	for _, state := range []UpdateState{UpdateReady, UpdateInstalling, UpdateReady, UpdateNone} {
		before := s.Events.Seq()
		s.SetUpdate(state, "v0.43.0")
		snapshot := s.state(t.Context())
		events, _, cancel := s.Events.Subscribe(before)
		cancel()
		if len(events) != 1 {
			t.Fatalf("got %d update events", len(events))
		}
		var event struct {
			Type   string
			Update *Update
			Seq    uint64
		}
		if err := json.Unmarshal(events[0].JSON, &event); err != nil {
			t.Fatal(err)
		}
		if event.Type != "app.update" || snapshot.UpdateSeq != event.Seq || event.Seq <= before {
			t.Fatalf("state %q, snapshot at %d, event %+v", state, snapshot.UpdateSeq, event)
		}
		for _, got := range []*Update{event.Update, snapshot.Update} {
			if state == UpdateNone {
				if got != nil {
					t.Fatalf("expected cleared update, got %+v", got)
				}
			} else if got == nil || got.Version != "0.43.0" || got.Installing != (state == UpdateInstalling) {
				t.Fatalf("state %q, got %+v", state, got)
			}
		}
	}
}

func TestSettingsNotifyAutoUpdateAfterSave(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	var changes []bool
	s.Host.AutoUpdate = func(enabled bool) {
		saved, err := s.Store.Settings()
		if err != nil {
			t.Fatal(err)
		}
		if saved.AutoUpdateEnabled != enabled {
			t.Fatalf("notified %v before saving the preference", enabled)
		}
		changes = append(changes, enabled)
	}
	for _, enabled := range []bool{false, false, true} {
		handle[Ollama](t, s, "ollama.set", map[string]any{"ollama": map[string]bool{"autoUpdate": enabled}})
	}
	if len(changes) != 2 || changes[0] || !changes[1] {
		t.Fatalf("saved preferences = %v, want [false true]", changes)
	}
}

func TestPreviewUpdates(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	var changes []bool
	s.Host.AutoUpdate = func(enabled bool) {
		saved, err := s.Store.Settings()
		if err != nil || !enabled {
			t.Fatalf("auto update = %v, err = %v", enabled, err)
		}
		changes = append(changes, saved.PreviewUpdates)
	}
	if handle[Ollama](t, s, "ollama.get", nil).PreviewUpdates {
		t.Fatal("fresh install opted into previews")
	}
	for _, change := range []map[string]bool{{"previewUpdates": true}, {"previewUpdates": true}, {"expose": true}} {
		if !handle[Ollama](t, s, "ollama.set", map[string]any{"ollama": change}).PreviewUpdates {
			t.Fatal("preview preference lost")
		}
	}
	if handle[Ollama](t, s, "ollama.reset", nil).PreviewUpdates || len(changes) != 2 || !changes[0] || changes[1] {
		t.Fatalf("saved preview preferences = %v, want [true false]", changes)
	}
}

func TestRetrySettingsAfterConfigReadFailure(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	o, err := s.ollama(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	before := o
	o.ContextLength = 8192
	o.AutoUpdate = !o.AutoUpdate
	change, err := json.Marshal(o)
	if err != nil {
		t.Fatal(err)
	}
	var restarts, updates int
	s.Host.RestartServer = func() { restarts++ }
	s.Host.AutoUpdate = func(enabled bool) {
		updates++
		if enabled != o.AutoUpdate {
			t.Errorf("auto update = %v, want %v", enabled, o.AutoUpdate)
		}
	}
	checkSaved := func(want Ollama) {
		t.Helper()
		got, err := s.Store.Settings()
		if err != nil {
			t.Fatal(err)
		}
		if got.ContextLength != want.ContextLength || got.AutoUpdateEnabled != want.AutoUpdate {
			t.Errorf("saved context and auto update = %d, %v, want %d, %v", got.ContextLength, got.AutoUpdateEnabled, want.ContextLength, want.AutoUpdate)
		}
	}

	// A directory at server.json makes the cloud settings unreadable.
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	config := filepath.Join(home, ".ollama", "server.json")
	if err := os.MkdirAll(config, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := s.setOllama(change); err == nil {
		t.Fatal("expected config read failure")
	}
	if restarts != 0 || updates != 0 {
		t.Fatal("applied settings despite a failed read")
	}
	checkSaved(before)
	if err := os.Remove(config); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := s.setOllama(change); err != nil {
			t.Fatal(err)
		}
		checkSaved(o)
		if restarts != 1 || updates != 1 {
			t.Errorf("after retry: %d restarts, %d update changes, want one each", restarts, updates)
		}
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
