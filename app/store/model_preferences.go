//go:build windows || darwin

package store

import (
	"database/sql"
	"encoding/json"
	"errors"

	"github.com/ollama/ollama/types/model"
)

// ModelPreferences are local to the desktop profile. An omitted setting
// follows the default, which is distinct from explicitly disabling thinking.
type ModelPreferences struct {
	ContextLength int               `json:"contextLength,omitempty"`
	HistoryLimit  int               `json:"historyLimit,omitempty"`
	Think         *model.ThinkValue `json:"think,omitempty"`
}

func (s *Store) ModelPreferences(key string) (ModelPreferences, error) {
	var prefs ModelPreferences
	if err := s.ensureDB(); err != nil {
		return prefs, err
	}
	var raw string
	err := s.db.conn.QueryRow(`SELECT preferences FROM desktop_model_preferences WHERE model = ?`, key).Scan(&raw)
	if errors.Is(err, sql.ErrNoRows) {
		return prefs, nil
	}
	if err != nil {
		return prefs, err
	}
	err = json.Unmarshal([]byte(raw), &prefs)
	return prefs, err
}

func (s *Store) SetModelPreferences(key string, prefs ModelPreferences) error {
	if err := s.ensureDB(); err != nil {
		return err
	}
	if prefs.ContextLength == 0 && prefs.HistoryLimit == 0 && prefs.Think == nil {
		_, err := s.db.conn.Exec(`DELETE FROM desktop_model_preferences WHERE model = ?`, key)
		return err
	}
	raw, err := json.Marshal(prefs)
	if err != nil {
		return err
	}
	_, err = s.db.conn.Exec(`INSERT INTO desktop_model_preferences (model, preferences)
		VALUES (?, ?) ON CONFLICT(model) DO UPDATE SET preferences = excluded.preferences`, key, string(raw))
	return err
}
