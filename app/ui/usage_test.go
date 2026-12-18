//go:build windows || darwin

package ui

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
)

// TestUsageWindow checks how much a model picked since the last reply would
// see: a cloud model all it can, and one on this computer no more than the
// server gives it.
func TestUsageWindow(t *testing.T) {
	ts := httptest.NewServer(&model{})
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	s := newServer(t, filepath.Join(t.TempDir(), "db.sqlite"))
	defer s.Close()
	for _, tt := range []struct {
		model        string
		length, want int
	}{
		{"fake:cloud", 4096, 8192},
		{"fake", 4096, 4096},
		{"fake", 1 << 20, 8192},
		{"fake", 0, 0},
	} {
		u := s.chats.usage(t.Context(), "", tt.model, tt.length)
		if u.Window != tt.want {
			t.Errorf("%s with %d: window %d, want %d", tt.model, tt.length, u.Window, tt.want)
		}
		if cloud := tt.model == "fake:cloud"; u.Cloud != cloud || cloud && u.Memory != 0 {
			t.Errorf("%s: %+v", tt.model, u)
		}
	}
}

// TestUsage checks a chat's context is told by what's in it, with the memory
// its model takes, and that an older chat's is estimated.
func TestUsage(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/ps" {
			fmt.Fprint(w, `{"models":[{"name":"other:latest","size":9,"context_length":9},{"name":"fake:latest","size":4000,"size_vram":3000,"context_length":2048,"details":{"quantization_level":"Q4_K_M"}}]}`)
			return
		}
		fake.ServeHTTP(w, r)
	}))
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	path := filepath.Join(t.TempDir(), "db.sqlite")
	s := newServer(t, path)
	ask := func() Usage {
		return handle[Usage](t, s, "chat.usage", map[string]string{"id": id(t, s), "model": "fake"})
	}

	c := handle[Summary](t, s, "chat.new", nil)
	if u := handle[Usage](t, s, "chat.usage", map[string]string{"id": c.ID, "model": "fake"}); u.Used != 0 || u.Window != 2048 {
		t.Errorf("a new chat's = %+v", u)
	}
	handle[any](t, s, "chat.send", map[string]string{"id": c.ID, "text": "write a.txt hello"})
	b := waitFor(t, s, c.ID, func(b Block) bool { return b.State == "waiting" })
	handle[any](t, s, "chat.approve", map[string]any{"id": c.ID, "block": b.ID, "allow": true})
	waitDone(t, s, c.ID)
	u := ask()
	if u.Used != 120 || u.Window != 2048 || u.Limit <= 0 || u.Limit > 2048 || u.System <= 0 || u.Tools <= 0 {
		t.Errorf("the context = %+v", u)
	}
	if u.Size != 4000 || u.GPU != 3000 || u.Quantization != "Q4_K_M" {
		t.Errorf("the model = %+v", u)
	}

	s.chats.mu.Lock()
	s.chats.views[c.ID].used = 0
	s.chats.mu.Unlock()
	if u := ask(); u.Used <= 0 {
		t.Errorf("an older chat's isn't estimated: %+v", u)
	}
	s.Close()
}

// id is the latest chat's.
func id(t *testing.T, s *Server) string {
	t.Helper()
	return handle[[]Summary](t, s, "chat.list", nil)[0].ID
}
