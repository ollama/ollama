//go:build windows || darwin

package tools

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestProjectPermissions(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "main.go")
	if err := os.WriteFile(file, []byte("original"), 0o600); err != nil {
		t.Fatal(err)
	}
	var w Workspace
	p, err := w.Select(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Disconnect(p.ID)
	r := NewRegistry()
	if err := w.Register(r, p.ID, nil); err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Get("write_file"); ok {
		t.Fatal("write_file registered without permission")
	}
	if err := w.Register(r, "wrong", nil); err == nil {
		t.Fatal("accepted invalid project")
	}
	if _, text, err := r.Execute(t.Context(), "read_file", map[string]any{"path": "main.go"}); err != nil || text != "original" {
		t.Fatal(text, err)
	}
	if _, text, err := r.Execute(t.Context(), "list_files", map[string]any{"path": "."}); err != nil || !strings.Contains(text, "main.go") {
		t.Fatal(text, err)
	}
	for _, path := range []string{"../outside", file, ".git/config", ".env", "project/.env", "server.pem", "dir/../main.go", "node_modules/demo", "a:b"} {
		if _, err := projectPath(w.root, path, false); err == nil {
			t.Errorf("accepted %s", path)
		}
	}
	if os.Symlink(file, filepath.Join(dir, "link")) == nil {
		if _, _, err := r.Execute(t.Context(), "read_file", map[string]any{"path": "link"}); err == nil {
			t.Fatal("followed symlink")
		}
	}
	allowed := false
	change := false
	if err := w.Register(r, p.ID, func(edit Edit) error {
		if edit.After != "updated" {
			t.Fatal("wrong proposal")
		}
		if change {
			if err := os.WriteFile(file, []byte("newer"), 0o600); err != nil {
				return err
			}
		}
		if !w.Decide(edit.ID, allowed) || w.Decide(edit.ID, true) {
			t.Error("review must resolve exactly once")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	write := func(name string) error {
		_, _, err := r.Execute(t.Context(), "write_file", map[string]any{"path": name, "content": "updated"})
		return err
	}
	check := func(expected string) {
		t.Helper()
		data, err := os.ReadFile(file)
		if err != nil || string(data) != expected {
			t.Fatalf("file %q, err %v", data, err)
		}
	}
	if err := write("main.go"); err != nil {
		t.Fatal(err)
	}
	check("original")
	allowed = true
	change = true
	if err := write("main.go"); err == nil {
		t.Fatal("overwrote a concurrent edit")
	}
	check("newer")
	change = false
	if err := write("main.go"); err != nil {
		t.Fatal(err)
	}
	check("updated")
	if err := write("new.go"); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	if err := w.Register(r, p.ID, func(edit Edit) error { cancel(); return nil }); err != nil {
		t.Fatal(err)
	}
	if _, _, err := r.Execute(ctx, "write_file", map[string]any{"path": "main.go", "content": "cancel"}); err == nil {
		t.Fatal("ignored cancellation")
	}
	check("updated")
	w.Disconnect(p.ID)
	if _, _, err := r.Execute(t.Context(), "read_file", map[string]any{"path": "main.go"}); err == nil {
		t.Fatal("read after disconnect")
	}
}

func TestClosingWorkspaceDeclinesPendingEdit(t *testing.T) {
	dir := t.TempDir()
	var w Workspace
	project, err := w.Select(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Reset()
	registry := NewRegistry()
	if err := w.Register(registry, project.ID, func(edit Edit) error {
		w.Reset()
		if w.Decide(edit.ID, true) {
			t.Fatal("accepted approval from a closed window")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	_, result, err := registry.Execute(t.Context(), "write_file", map[string]any{"path": "notes.txt", "content": "pending"})
	if err != nil || !strings.Contains(result, "declined") {
		t.Fatalf("unexpected edit result %q: %v", result, err)
	}
	if _, err := w.Preview(project.ID); err == nil {
		t.Fatal("previous folder still connected")
	}
	if _, err := os.Stat(filepath.Join(dir, "notes.txt")); !os.IsNotExist(err) {
		t.Fatalf("unexpected file after closing: %v", err)
	}
}

func TestWorkspacePreview(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{".env", "creds.pem", "main.go", "id_ed25519", "config.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("secret data"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Mkdir(filepath.Join(dir, "src"), 0o700); err != nil {
		t.Fatal(err)
	}
	_ = os.Symlink(filepath.Join(dir, "main.go"), filepath.Join(dir, "link"))
	var w Workspace
	p, err := w.Select(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(p.Entries, ","); got != "config.txt,main.go,src/" || p.Truncated {
		t.Errorf("wrong preview: %s", got)
	}
	if err := os.WriteFile(filepath.Join(dir, "new.txt"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	now, err := w.Preview(p.ID)
	if err != nil || !strings.Contains(strings.Join(now.Entries, ","), "new.txt") {
		t.Error("preview was not refreshed")
	}
	for _, path := range []string{"./", "src/", "./src/"} {
		if _, err := projectPath(w.root, path, true); err != nil {
			t.Errorf("%s: %v", path, err)
		}
	}
	w.Disconnect(p.ID)
	if _, err := w.Preview(p.ID); err == nil {
		t.Error("could read stale workspace")
	}
}
