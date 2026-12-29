package agentstore

import (
	"database/sql"
	"errors"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func testStore(t *testing.T, path string) *Store {
	t.Helper()
	s, err := open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func TestConcurrentSessionWriters(t *testing.T) {
	ctx := t.Context()
	path := filepath.Join(t.TempDir(), "test #1", "db.sqlite")
	first, other := testStore(t, path), testStore(t, path)
	state := State{Model: "model"}
	if err := first.Save(ctx, "chat", "project", 0, state); err != nil {
		t.Fatal(err)
	}
	read, rev, err := other.Load(ctx, "chat", "project")
	if err != nil {
		t.Fatal(err)
	}
	state.Messages = []api.Message{{Role: "user", Content: "latest"}}
	if err := first.Save(ctx, "chat", "project", rev, state); err != nil {
		t.Fatal(err)
	}
	if err := other.Save(ctx, "chat", "project", rev, read); !errors.Is(err, ErrConflict) {
		t.Fatalf("stale save: %v", err)
	}
	got, rev, err := other.Load(ctx, "chat", "project")
	if err != nil || len(got.Messages) != 1 || got.Messages[0].Content != "latest" {
		t.Fatalf("latest state = %+v, %v", got, err)
	}
	if err := first.Delete(ctx, "chat"); err != nil {
		t.Fatal(err)
	}
	if err := other.Save(ctx, "chat", "project", rev, got); !errors.Is(err, ErrConflict) {
		t.Fatalf("save after deletion: %v", err)
	}
	if _, _, err := first.Load(ctx, "chat", "project"); !errors.Is(err, sql.ErrNoRows) {
		t.Fatalf("deleted session: %v", err)
	}
}

func TestExpiredAndUnsupportedSessions(t *testing.T) {
	ctx := t.Context()
	path := filepath.Join(t.TempDir(), "db.sqlite")
	s := testStore(t, path)
	for _, id := range []string{"old", "future", "bad"} {
		if err := s.Save(ctx, id, "project", 0, State{Model: "model"}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.db.Exec("UPDATE agent_sessions SET updated_at = ? WHERE id = 'old'", time.Now().Add(-31*24*time.Hour).Unix()); err != nil {
		t.Fatal(err)
	}
	if _, err := s.db.Exec("UPDATE agent_sessions SET version = 2 WHERE id = 'future'; UPDATE agent_sessions SET state = '{' WHERE id = 'bad'"); err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.Load(ctx, "old", "project"); !errors.Is(err, sql.ErrNoRows) {
		t.Fatalf("expired session: %v", err)
	}
	next := testStore(t, path)
	var count int
	if err := next.db.QueryRow("SELECT count(*) FROM agent_sessions WHERE id = 'old'").Scan(&count); err != nil || count != 0 {
		t.Fatalf("expired session retained: %d, %v", count, err)
	}
	for _, id := range []string{"future", "bad"} {
		if _, _, err := next.Load(ctx, id, "project"); err == nil || errors.Is(err, sql.ErrNoRows) {
			t.Errorf("invalid state %q treated as missing or valid: %v", id, err)
		}
	}
}
