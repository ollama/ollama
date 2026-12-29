//go:build windows || darwin

package store

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/internal/agentstore"
	"github.com/ollama/ollama/internal/onboarding"
)

func TestAgentAndDesktopShareDatabase(t *testing.T) {
	for _, first := range []string{"desktop", "agent"} {
		t.Run(first+" first", func(t *testing.T) {
			home := t.TempDir()
			for _, key := range []string{"HOME", "USERPROFILE", "LOCALAPPDATA"} {
				t.Setenv(key, home)
			}
			var app *database
			startDesktop := func() {
				if err := os.MkdirAll(filepath.Dir(onboarding.AppDatabasePath()), 0o700); err != nil {
					t.Fatal(err)
				}
				db, err := newDatabase(onboarding.AppDatabasePath())
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { db.Close() })
				app = db
				if err := app.saveChat(Chat{ID: "desktop", Title: "Desktop chat"}); err != nil {
					t.Fatal(err)
				}
			}
			if first == "desktop" {
				startDesktop()
			}
			acp, err := agentstore.Open()
			if err != nil {
				t.Fatal(err)
			}
			defer acp.Close()
			if err := acp.Save(t.Context(), "editor", "project", 0, agentstore.State{Model: "local"}); err != nil {
				t.Fatal(err)
			}
			if first == "agent" {
				startDesktop()
			}
			if chats, err := app.getAllChats(); err != nil || len(chats) != 1 || chats[0].ID != "desktop" {
				t.Fatalf("desktop history = %v, %v", chats, err)
			}
			if version, err := app.getSchemaVersion(); err != nil || version != currentSchemaVersion {
				t.Fatalf("desktop schema = %d, %v", version, err)
			}
			var id string
			if err := app.conn.QueryRow("SELECT id FROM agent_sessions WHERE id = 'editor'").Scan(&id); err != nil || id != "editor" {
				t.Fatalf("editor checkpoint = %q, %v", id, err)
			}
		})
	}
}
