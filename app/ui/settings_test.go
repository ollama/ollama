//go:build windows || darwin

package ui

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
)

func TestOpenLicenses(t *testing.T) {
	s := &Server{}
	if _, err := s.Handle(t.Context(), "app.licenses", nil); err == nil {
		t.Fatal("expected an error when the host cannot open licenses")
	}

	var calls int
	var openErr error
	s.Host.OpenLicenses = func() error {
		calls++
		return openErr
	}
	handle[any](t, s, "app.licenses", nil)
	openErr = os.ErrNotExist
	if _, err := s.Handle(t.Context(), "app.licenses", nil); !errors.Is(err, openErr) {
		t.Fatalf("open error = %v, want %v", err, openErr)
	}
	if calls != 2 {
		t.Fatalf("opened licenses %d times, want 2", calls)
	}
}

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

// TestRestartWaits checks Ollama starts again for a setting only once a reply is
// done, and that a download goes on after it.
func TestRestartWaits(t *testing.T) {
	finish, cut, pulling := make(chan struct{}), make(chan struct{}), make(chan int, 2)
	pulls := 0
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			fmt.Fprint(w, `{"capabilities":["completion"]}`)
		case "/api/chat":
			var req api.ChatRequest
			json.NewDecoder(r.Body).Decode(&req)
			if len(req.Messages) > 0 && req.Messages[0].Content != namePrompt {
				fmt.Fprintln(w, `{"message":{"role":"assistant","content":"Once"},"done":false}`)
				w.(http.Flusher).Flush()
				<-finish
			}
			fmt.Fprintln(w, `{"message":{"role":"assistant","content":" upon a time."},"done":true,"done_reason":"stop"}`)
		case "/api/pull":
			pulls++
			pulling <- pulls
			if pulls == 1 {
				<-cut
				panic(http.ErrAbortHandler)
			}
			fmt.Fprintln(w, `{"status":"success"}`)
		}
	}))
	defer ts.Close()
	answer := sync.OnceFunc(func() { close(finish) })
	defer answer()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	restarted := make(chan struct{})
	s.Host.RestartServer = func() {
		close(restarted)
		close(cut)
	}

	download := s.pull("gemma4:e4b", false)
	<-pulling
	c := handle[Summary](t, s, "chat.new", nil)
	handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "a story"})
	waitFor(t, s, c.ID, func(b Block) bool { return b.Kind == "text" })
	if o := handle[Ollama](t, s, "ollama.set", map[string]any{"ollama": map[string]bool{"expose": true}}); !o.Waiting {
		t.Error("the change doesn't say it waits")
	}
	select {
	case <-restarted:
		t.Fatal("Ollama started again during a reply")
	case <-time.After(50 * time.Millisecond):
	}
	answer()
	waitDone(t, s, c.ID)
	<-restarted
	<-download.done
	if download.err != nil || len(pulling) != 1 {
		t.Errorf("the download didn't go on: %v", download.err)
	}
	if o := handle[Ollama](t, s, "ollama.get", nil); o.Waiting {
		t.Error("the change still waits")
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
		if err := s.chats.client.answering.Acquire(t.Context(), everything); err != nil {
			t.Fatal(err)
		}
		s.chats.client.answering.Release(everything)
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
