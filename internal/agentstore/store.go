// Package agentstore checkpoints the model context of an ACP session.
// The desktop app owns the other tables in the same file.
package agentstore

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "github.com/mattn/go-sqlite3"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/onboarding"
)

const retention = 30 * 24 * time.Hour

var ErrConflict = errors.New("session changed or was deleted in another process")

type Store struct {
	db *sql.DB
}

// State deliberately excludes permissions, credentials, tools, and system prompts.
type State struct {
	Model    string        `json:"model"`
	Cloud    bool          `json:"cloud,omitempty"`
	Effort   string        `json:"effort,omitempty"`
	Messages []api.Message `json:"messages"`
}

func Open() (*Store, error) {
	path := onboarding.AppDatabasePath()
	if path == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return nil, err
		}
		path = filepath.Join(home, ".ollama", "db.sqlite")
	}
	return open(path)
}

func open(path string) (*Store, error) {
	if !filepath.IsAbs(path) {
		return nil, errors.New("expected an absolute database path")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	// Set private permissions before SQLite creates any journal files.
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0o600)
	if err == nil {
		if err := f.Close(); err != nil {
			return nil, err
		}
	} else if !errors.Is(err, os.ErrExist) {
		return nil, err
	}
	if info, err := os.Lstat(path); err != nil || !info.Mode().IsRegular() {
		return nil, errors.New("expected a regular database file")
	}
	u := url.URL{
		Scheme:   "file",
		Path:     "/" + strings.TrimPrefix(filepath.ToSlash(path), "/"),
		RawQuery: "mode=rw&_journal_mode=WAL&_busy_timeout=2000",
	}
	db, err := sql.Open("sqlite3", u.String())
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	// This table can be created before the first desktop launch. Never run
	// desktop migrations or update its settings or schema version from the CLI.
	_, err = db.Exec(`
		CREATE TABLE IF NOT EXISTS agent_sessions (
			id TEXT PRIMARY KEY,
			cwd TEXT NOT NULL,
			version INTEGER NOT NULL,
			revision INTEGER NOT NULL,
			state BLOB NOT NULL,
			updated_at INTEGER NOT NULL
		);
		CREATE INDEX IF NOT EXISTS idx_agent_sessions_updated_at ON agent_sessions(updated_at);
		DELETE FROM agent_sessions WHERE updated_at < ?`, time.Now().Add(-retention).Unix())
	if err != nil {
		db.Close()
		return nil, err
	}
	return &Store{db}, nil
}

func (s *Store) Close() error { return s.db.Close() }

func (s *Store) Load(ctx context.Context, id, dir string) (State, int64, error) {
	var state State
	var data []byte
	var version, revision int64
	err := s.db.QueryRowContext(ctx, `SELECT version, revision, state FROM agent_sessions
		WHERE id = ? AND cwd = ? AND updated_at >= ?`, id, dir, time.Now().Add(-retention).Unix()).Scan(&version, &revision, &data)
	if err != nil {
		return State{}, 0, err
	}
	if version != 1 {
		return State{}, 0, fmt.Errorf("unsupported session format %d", version)
	}
	if err := json.Unmarshal(data, &state); err != nil || state.Model == "" || revision < 1 {
		return State{}, 0, errors.New("invalid saved session")
	}
	for _, message := range state.Messages {
		switch message.Role {
		case "user", "assistant", "tool":
		default:
			return State{}, 0, errors.New("invalid saved message role")
		}
	}
	return state, revision, nil
}

// Check before starting work that could have side effects. Save checks the
// revision again in case another editor committed during this turn.
func (s *Store) Check(ctx context.Context, id string, revision int64) error {
	var current int64
	err := s.db.QueryRowContext(ctx, "SELECT revision FROM agent_sessions WHERE id = ?", id).Scan(&current)
	if errors.Is(err, sql.ErrNoRows) || err == nil && current != revision {
		return ErrConflict
	}
	return err
}

// Only revision zero can create a session. A stale writer cannot overwrite a
// newer turn or bring a deleted session back.
func (s *Store) Save(ctx context.Context, id, dir string, revision int64, state State) error {
	data, err := json.Marshal(state)
	if err != nil {
		return err
	}
	now := time.Now().Unix()
	if revision == 0 {
		_, err = s.db.ExecContext(ctx, `INSERT INTO agent_sessions(id, cwd, version, revision, state, updated_at)
			VALUES (?, ?, 1, 1, ?, ?)`, id, dir, data, now)
		return err
	}
	result, err := s.db.ExecContext(ctx, `UPDATE agent_sessions SET state = ?, revision = revision + 1, updated_at = ?
		WHERE id = ? AND cwd = ? AND revision = ? AND version = 1`, data, now, id, dir, revision)
	if err != nil {
		return err
	}
	if n, err := result.RowsAffected(); err != nil {
		return err
	} else if n == 0 {
		return ErrConflict
	}
	return nil
}

func (s *Store) Delete(ctx context.Context, id string) error {
	_, err := s.db.ExecContext(ctx, "DELETE FROM agent_sessions WHERE id = ?", id)
	return err
}
