package tools

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
)

func TestEditReplacesUniqueText(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello world\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     "note.txt",
		"old_text": "hello",
		"new_text": "hi",
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(result.Content, "Updated note.txt") {
		t.Fatalf("result = %q", result.Content)
	}
	for _, want := range []string{
		"Updated note.txt (1 edit, 1 replacement).\n--- a/note.txt\n+++ b/note.txt\n",
		"@@ -1 +1 @@\n-hello world\n+hi world\n",
	} {
		if !strings.Contains(result.Content, want) {
			t.Fatalf("result missing %q, got %q", want, result.Content)
		}
	}

	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "hi world\n" {
		t.Fatalf("content = %q", content)
	}
}

func TestEditRequiresUniqueMatchByDefault(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("same same\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     "note.txt",
		"old_text": "same",
		"new_text": "other",
	})
	if err == nil {
		t.Fatal("expected ambiguous edit to fail")
	}
	if !strings.Contains(err.Error(), "matched 2 times") {
		t.Fatalf("err = %v", err)
	}
}

func TestEditAppliesMultipleEdits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("alpha beta gamma delta\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "beta", "new_text": "BETA"},
			map[string]any{"old_text": "delta", "new_text": "DELTA"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(result.Content, "2 edits, 2 replacements") {
		t.Fatalf("result = %q", result.Content)
	}

	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "alpha BETA gamma DELTA\n" {
		t.Fatalf("content = %q", content)
	}
}

func TestEditMatchesEditsAgainstOriginalContent(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("abc def\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// edits[1] must target the original "def", not the one introduced by edits[0].
	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "abc", "new_text": "def"},
			map[string]any{"old_text": "def", "new_text": "ghi"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "def ghi\n" {
		t.Fatalf("content = %q", content)
	}
}

func TestEditRejectsOverlappingEdits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("abc\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "ab", "new_text": "x"},
			map[string]any{"old_text": "bc", "new_text": "y"},
		},
	})
	if err == nil {
		t.Fatal("expected overlapping edits to fail")
	}
	if !strings.Contains(err.Error(), "overlap") {
		t.Fatalf("err = %v", err)
	}
}

func TestEditMultipleEditsNotFoundIndexed(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello world\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "hello", "new_text": "hi"},
			map[string]any{"old_text": "missing", "new_text": "x"},
		},
	})
	if err == nil {
		t.Fatal("expected missing edit to fail")
	}
	if !strings.Contains(err.Error(), "edits[1]") {
		t.Fatalf("err = %v", err)
	}
}

func TestEditMultipleEditsAmbiguousIndexed(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello same same\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "hello", "new_text": "hi"},
			map[string]any{"old_text": "same", "new_text": "x"},
		},
	})
	if err == nil {
		t.Fatal("expected ambiguous edit to fail")
	}
	if !strings.Contains(err.Error(), "edits[1]") || !strings.Contains(err.Error(), "matched 2 times") {
		t.Fatalf("err = %v", err)
	}
}

func TestEditRejectsEmptyEdits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	for name, args := range map[string]map[string]any{
		"missing edits": {"path": "note.txt"},
		"empty edits":   {"path": "note.txt", "edits": []any{}},
	} {
		if _, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, args); err == nil {
			t.Fatalf("%s: expected error", name)
		} else if !strings.Contains(err.Error(), "edits parameter is required") {
			t.Fatalf("%s: err = %v", name, err)
		}
	}
}

func TestEditRejectsEmptyOldTextInArray(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "hello", "new_text": "hi"},
			map[string]any{"old_text": "", "new_text": "x"},
		},
	})
	if err == nil {
		t.Fatal("expected empty old_text to fail")
	}
	if !strings.Contains(err.Error(), "edits[1].old_text must not be empty") {
		t.Fatalf("err = %v", err)
	}
}

func TestEditAcceptsJSONStringEdits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello world\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":  "note.txt",
		"edits": `[{"oldText": "hello", "newText": "hi"}, {"oldText": "world", "newText": "earth"}]`,
	})
	if err != nil {
		t.Fatal(err)
	}

	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "hi earth\n" {
		t.Fatalf("content = %q", content)
	}
}

func TestEditRejectsReplaceAllWithMultipleEdits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("a b c\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":        "note.txt",
		"replace_all": true,
		"edits": []any{
			map[string]any{"old_text": "a", "new_text": "x"},
			map[string]any{"old_text": "b", "new_text": "y"},
		},
	})
	if err == nil {
		t.Fatal("expected replace_all with multiple edits to fail")
	}
	if !strings.Contains(err.Error(), "replace_all") {
		t.Fatalf("err = %v", err)
	}
}

func TestEditRejectsNoChange(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     "note.txt",
		"old_text": "hello",
		"new_text": "hello",
	})
	if err == nil {
		t.Fatal("expected no-change edit to fail")
	}
	if !strings.Contains(err.Error(), "no changes") {
		t.Fatalf("err = %v", err)
	}
	if strings.Contains(err.Error(), "--- a/") || strings.Contains(err.Error(), "diff lines elided") {
		t.Fatalf("no-change error should not carry diff info: %v", err)
	}
}

func TestEditAppendsUnifiedDiffForMultiEdit(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("one\ntwo\nthree\nfour\nfive\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "two", "new_text": "TWO"},
			map[string]any{"old_text": "four", "new_text": "FOUR"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := "Updated note.txt (2 edits, 2 replacements).\n" +
		"--- a/note.txt\n+++ b/note.txt\n" +
		"@@ -1,5 +1,5 @@\n one\n-two\n+TWO\n three\n-four\n+FOUR\n five\n"
	if result.Content != want {
		t.Fatalf("result = %q", result.Content)
	}
}

func TestEditAppendsUnifiedDiffForReplaceAll(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("aa bb aa\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":        "note.txt",
		"replace_all": true,
		"edits": []any{
			map[string]any{"old_text": "aa", "new_text": "xx"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	want := "Updated note.txt (1 edit, 2 replacements).\n" +
		"--- a/note.txt\n+++ b/note.txt\n" +
		"@@ -1 +1 @@\n-aa bb aa\n+xx bb xx\n"
	if result.Content != want {
		t.Fatalf("result = %q", result.Content)
	}
}

func TestEditTruncatesLargeDiff(t *testing.T) {
	dir := t.TempDir()

	var content strings.Builder
	content.WriteString("alpha\n")
	for i := range 38 {
		fmt.Fprintf(&content, "fill-a-%02d\n", i)
	}
	content.WriteString("charlie\n")
	for i := range 38 {
		fmt.Fprintf(&content, "fill-b-%02d\n", i)
	}
	content.WriteString("echo\n")
	for i := range 20 {
		fmt.Fprintf(&content, "fill-c-%02d\n", i)
	}
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte(content.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	bulk := strings.Repeat(strings.Repeat("x", 50)+"\n", 250)
	updated := strings.Replace(content.String(), "alpha", "ALPHA", 1)
	updated = strings.Replace(updated, "charlie", bulk, 1)
	updated = strings.Replace(updated, "echo", "ECHO", 1)

	result, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"edits": []any{
			map[string]any{"old_text": "alpha", "new_text": "ALPHA"},
			map[string]any{"old_text": "charlie", "new_text": bulk},
			map[string]any{"old_text": "echo", "new_text": "ECHO"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(result.Content, "Updated note.txt (3 edits, 3 replacements).\n--- a/note.txt\n+++ b/note.txt\n") {
		t.Fatalf("missing message and diff header: %q", result.Content)
	}

	lines := strings.Split(strings.TrimSuffix(result.Content, "\n"), "\n")
	if len(lines) > 1+editDiffMaxLines {
		t.Fatalf("result = %d lines, want at most %d", len(lines), 1+editDiffMaxLines)
	}
	if strings.Count(result.Content, "@@ -") != 2 {
		t.Fatalf("expected 2 kept hunks, result = %q", result.Content)
	}
	for _, want := range []string{"-alpha\n+ALPHA\n", "-echo\n+ECHO\n"} {
		if !strings.Contains(result.Content, want) {
			t.Fatalf("missing kept hunk %q, result = %q", want, result.Content)
		}
	}
	if strings.Contains(result.Content, strings.Repeat("x", 50)) {
		t.Fatalf("middle hunk should be elided, result = %q", result.Content)
	}

	elided := -1
	for _, line := range lines {
		var n int
		if _, err := fmt.Sscanf(line, "... [%d diff lines elided] ...", &n); err == nil {
			elided = n
		}
	}
	if elided <= 0 {
		t.Fatalf("expected an elision note with a positive count, result = %q", result.Content)
	}

	got, err := os.ReadFile(filepath.Join(dir, "note.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != updated {
		t.Fatal("file content does not match the edited version")
	}
}

func TestEditTrimsOversizedSingleHunk(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("alpha\ncharlie\ndelta\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	bulk := strings.Repeat("bulk\n", 500)
	result, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     "note.txt",
		"old_text": "charlie",
		"new_text": bulk,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(result.Content, "Updated note.txt (1 edit, 1 replacement).\n") {
		t.Fatalf("missing message: %q", result.Content)
	}

	lines := strings.Split(strings.TrimSuffix(result.Content, "\n"), "\n")
	if len(lines) > 1+editDiffMaxLines {
		t.Fatalf("result = %d lines, want at most %d", len(lines), 1+editDiffMaxLines)
	}
	if !strings.Contains(result.Content, "... ") || !strings.Contains(result.Content, "diff lines elided") {
		t.Fatalf("missing elision note, result = %q", result.Content)
	}
	if strings.Count(result.Content, "+bulk\n") == 0 {
		t.Fatal("expected trimmed hunk to keep some added lines")
	}

	if !strings.HasPrefix(result.Content, "Updated note.txt (1 edit, 1 replacement).\n--- a/note.txt\n+++ b/note.txt\n") {
		t.Fatalf("missing message and diff header, result = %q", result.Content)
	}

	header := lines[3]
	var oldStart, oldCount, newStart, newCount int
	if n, err := fmt.Sscanf(header, "@@ -%d,%d +%d,%d @@", &oldStart, &oldCount, &newStart, &newCount); err != nil || n != 4 {
		t.Fatalf("hunk header %q does not list counts", header)
	}
	oldShown, newShown := 0, 0
	for _, line := range lines[4:] { // body starts after message, ---/+++, and the @@ line
		if strings.HasPrefix(line, "... ") {
			break
		}
		switch line[0] {
		case ' ':
			oldShown++
			newShown++
		case '-':
			oldShown++
		case '+':
			newShown++
		}
	}
	if oldShown != oldCount || newShown != newCount {
		t.Fatalf("hunk header %s does not match shown lines (old=%d new=%d)", header, oldShown, newShown)
	}

	got, err := os.ReadFile(filepath.Join(dir, "note.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "alpha\n"+bulk+"\ndelta\n" {
		t.Fatal("file content does not match the edited version")
	}
}

func TestEditUnifiedDiff(t *testing.T) {
	if diff := editUnifiedDiff("x.txt", "same\n", "same\n"); diff != "" {
		t.Fatalf("diff = %q, want empty", diff)
	}
	big := strings.Repeat("a", editDiffMaxBytes+1)
	if diff := editUnifiedDiff("x.txt", big, "same\n"); diff != "" {
		t.Fatalf("oversized original gave diff %q", diff)
	}
	if diff := editUnifiedDiff("x.txt", "same\n", big); diff != "" {
		t.Fatalf("oversized updated gave diff %q", diff)
	}

	diff := editUnifiedDiff("x.txt", "one\ntwo\nthree\n", "one\nTWO\nthree\n")
	want := "--- a/x.txt\n+++ b/x.txt\n@@ -1,3 +1,3 @@\n one\n-two\n+TWO\n three\n"
	if diff != want {
		t.Fatalf("diff = %q, want %q", diff, want)
	}
}

func TestEditRejectsEscapingPath(t *testing.T) {
	dir := t.TempDir()
	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     "../outside.txt",
		"old_text": "old",
		"new_text": "new",
	})
	if err == nil {
		t.Fatal("expected escaping path to fail")
	}
	if !strings.Contains(err.Error(), "path escapes working directory") {
		t.Fatalf("err = %v", err)
	}
}

func TestEditRejectsSymlinkEscape(t *testing.T) {
	dir := t.TempDir()
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "note.txt"), []byte("old\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dir, "link")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     filepath.Join("link", "note.txt"),
		"old_text": "old",
		"new_text": "new",
	})
	if err == nil {
		t.Fatal("expected symlink escape to fail")
	}
	if !strings.Contains(err.Error(), "path escapes working directory") {
		t.Fatalf("err = %v", err)
	}

	content, err := os.ReadFile(filepath.Join(outside, "note.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "old\n" {
		t.Fatalf("outside content changed to %q", content)
	}
}

func TestEditRejectsFinalSymlink(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target.txt")
	if err := os.WriteFile(target, []byte("old\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "link.txt")
	if err := os.Symlink("target.txt", link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":     "link.txt",
		"old_text": "old",
		"new_text": "new",
	})
	if err == nil {
		t.Fatal("expected final symlink edit to fail")
	}
	if !strings.Contains(err.Error(), "is a symlink") {
		t.Fatalf("err = %v", err)
	}
	content, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	if string(content) != "old\n" {
		t.Fatalf("target content changed to %q", content)
	}
	info, err := os.Lstat(link)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("link mode = %v, want symlink", info.Mode())
	}
}

func TestReadRejectsParentOutsideCurrentWorkingDir(t *testing.T) {
	root := t.TempDir()
	subdir := filepath.Join(root, "sub")
	if err := os.Mkdir(subdir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "note.txt"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: subdir}, map[string]any{
		"path": "../note.txt",
	})
	if err == nil {
		t.Fatal("expected parent path to fail")
	}
	if !strings.Contains(err.Error(), "path escapes working directory") {
		t.Fatalf("err = %v", err)
	}
}

func TestApprovalTrustsOrdinaryProjectFilesOnly(t *testing.T) {
	dir := t.TempDir()
	tool := &Read{}
	for _, name := range []string{"README.md", ".ENV.local", "private.pem", "credential\u017f", ".\u00dfh"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("text"), 0o600); err != nil {
			t.Fatal(err)
		}
		args := map[string]any{"path": name}
		if tool.RequiresApproval(args, dir) != (name != "README.md") {
			t.Errorf("unexpected read policy for %q", name)
		}
		if (&Edit{}).IsProjectEdit(args, dir) != (name == "README.md") {
			t.Errorf("unexpected edit policy for %q", name)
		}
	}
	outside := filepath.Join(t.TempDir(), "README.md")
	if err := os.WriteFile(outside, []byte("outside"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"", "missing", outside} {
		if !tool.RequiresApproval(map[string]any{"path": path}, dir) {
			t.Errorf("read %q bypassed approval", path)
		}
	}

	protected := []string{
		outside, "../other", "~/other", ".git/hooks/pre-commit", "new/.ollama/config", "new/credentials.json", "agents.md", "docs/CLAUDE.md", "GEMINI.md",
		"AGENTS.md.", "AGENTS.md ", "server.key.", "GIT~1/hooks/pre-commit",
		"LaunchAgents/agent.plist", "WindowsPowerShell/Microsoft.PowerShell_profile.ps1", "Start Menu/Programs/Startup/run.cmd",
		"id_r\u017fa", "LaunchAgent\u017f/agent.plist",
		".git", "sub/.GIT/config", ".config/git/config", ".hus\u212ay/pre-commit", ".vscode/tasks.json", ".envrc", "lefthook.yml",
		".agents/skills/review/SKILL.md", ".claude/settings.json", ".claude/worktrees", ".claude/worktrees/fix/.git",
		".ollama/config.json", ".ollama/worktrees/fix.json", ".ollama/worktrees/fix/.git", ".ollama/worktrees/fix/AGENTS.md",
	}
	if err := os.Symlink(".", filepath.Join(dir, "alias")); err == nil {
		protected = append(protected, "alias/new.txt")
	}
	for _, name := range protected {
		if (&Write{}).IsProjectEdit(map[string]any{"path": name}, dir) {
			t.Errorf("expected approval for %q", name)
		}
	}
	for _, name := range []string{"./~/other", "~other", ".gitignore", ".github/workflows/test.yaml", ".config/nextest.toml", ".claude/worktrees/fix/main.go", ".ollama/worktrees/fix/main.go"} {
		if !(&Write{}).IsProjectEdit(map[string]any{"path": name}, dir) {
			t.Errorf("unexpected approval for %q", name)
		}
	}
	for name, want := range map[string]bool{".git/hooks": false, ".claude/worktrees/fix": true, ".ollama/worktrees/fix": true} {
		started := filepath.Join(dir, name)
		if err := os.MkdirAll(started, 0o700); err != nil {
			t.Fatal(err)
		}
		if got := (&Write{}).IsProjectEdit(map[string]any{"path": "note.txt"}, started); got != want {
			t.Errorf("project edit in %s = %t, want %t", name, got, want)
		}
	}
}

func TestHomeFolderIsNotAProject(t *testing.T) {
	parent := t.TempDir()
	home := filepath.Join(parent, "me")
	project := filepath.Join(home, "project")
	if err := os.MkdirAll(project, 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	for dir, want := range map[string]bool{parent: false, home: false, project: true} {
		args := map[string]any{"path": "note.txt"}
		if got := (&Write{}).IsProjectEdit(args, dir); got != want {
			t.Errorf("project edit in %s = %t, want %t", dir, got, want)
		}
	}
	t.Setenv("HOME", "")
	t.Setenv("USERPROFILE", "")
	if (&Write{}).IsProjectEdit(map[string]any{"path": "note.txt"}, project) {
		t.Error("allowed an edit with an unknown home folder")
	}
}

func TestReadDefaultsToEntireFile(t *testing.T) {
	dir := t.TempDir()
	content := "one\ntwo\nthree\n"
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != content {
		t.Fatalf("content = %q", result.Content)
	}
}

func TestReadMissingFile(t *testing.T) {
	project, outside := t.TempDir(), t.TempDir()
	read := &Read{}
	for _, path := range []string{
		"src/missing.ts",
		"../notes/missing.ts",
		filepath.Join(outside, "missing.ts"),
		filepath.Join(outside, "src", "missing.ts"),
	} {
		args := map[string]any{"path": path}
		tc := agent.ToolContext{WorkingDir: project, ApprovedScope: read.ApprovalScopeIn(args, project)}
		_, err := read.Execute(t.Context(), tc, args)
		if !errors.Is(err, os.ErrNotExist) || err.Error() != path+": file does not exist" {
			t.Errorf("read %q: %v", path, err)
		}
	}
}

func TestReadAllowsAbsolutePathInsideWorkingDir(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	content := "one\ntwo\nthree\n"
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": path,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != content {
		t.Fatalf("content = %q", result.Content)
	}
}

func TestReadRejectsAbsolutePathOutsideWorkingDirWithoutApproval(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("secret\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: t.TempDir()}, map[string]any{
		"path": path,
	})
	if err == nil {
		t.Fatal("expected absolute path outside the working directory to fail")
	}
	if !strings.Contains(err.Error(), "path escapes working directory") {
		t.Fatalf("err = %v", err)
	}
}

func TestExternalReadApprovalIsBoundToTarget(t *testing.T) {
	project, downloads := t.TempDir(), filepath.Join(t.TempDir(), "Downloads")
	if err := os.Mkdir(downloads, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(downloads, "handoff.md")
	other := filepath.Join(downloads, "other.md")
	for _, file := range []string{path, other, filepath.Join(project, "handoff.md")} {
		if err := os.WriteFile(file, []byte("notes"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	read := &Read{}
	args := map[string]any{"path": path}
	tc := agent.ToolContext{WorkingDir: project, ApprovedScope: read.ApprovalScopeIn(args, project)}
	if !read.RequiresUserApproval(tc.ApprovedScope) {
		t.Fatal("external read did not require user approval")
	}
	if _, err := read.Execute(t.Context(), tc, map[string]any{"path": other}); err == nil {
		t.Fatal("read another file with the same approval")
	}

	// The target can change while the question is on screen.
	if err := os.Rename(downloads, downloads+"-original"); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(project, downloads); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if _, err := read.Execute(t.Context(), tc, args); err == nil {
		t.Fatal("a different target inherited the approval")
	}
}

func TestRootRejectsDirectorySymlinkSwappedInAfterResolution(t *testing.T) {
	for _, tc := range []struct {
		name, subdir string
		external     bool   // absolute path outside the working directory
		write        bool   // missing directories may be created
		exists       string // part of the target that exists before the swap
		swap         string // directory replaced by a symlink, relative to base
	}{
		{"working directory", "", false, false, "notes", "notes"},
		{"parent", "", true, false, "notes", "notes"},
		{"ancestor", "nested", true, false, "notes/nested", "notes"},
		{"planted directory", "nested", true, true, "notes", "notes/nested"},
		{"missing parent", "nested", true, true, "", "notes"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base := t.TempDir()
			notes := filepath.Join(base, "notes")
			other := filepath.Join(base, "other")
			for _, dir := range []string{filepath.Join(base, filepath.FromSlash(tc.exists)), filepath.Join(other, tc.subdir)} {
				if err := os.MkdirAll(dir, 0o700); err != nil {
					t.Fatal(err)
				}
			}
			workingDir, path := t.TempDir(), filepath.Join(notes, tc.subdir, "file.txt")
			if !tc.external {
				workingDir, path = notes, "file.txt"
			}
			target, err := resolveToolPath(workingDir, path)
			if err != nil {
				t.Fatal(err)
			}
			// Replace a directory after resolution, before the handle is opened.
			swap := filepath.Join(base, filepath.FromSlash(tc.swap))
			if _, err := os.Lstat(swap); err == nil {
				if err := os.Rename(swap, swap+"-original"); err != nil {
					t.Fatal(err)
				}
			} else if !os.IsNotExist(err) {
				t.Fatal(err)
			}
			if err := os.Symlink(filepath.Join(other, tc.subdir), swap); err != nil {
				t.Skipf("symlinks unavailable: %v", err)
			}
			if root, _, err := target.openRoot(tc.write); err == nil {
				root.Close()
				t.Fatal("accepted a directory symlink introduced after resolution")
			}
		})
	}
}

func TestApprovedExternalWriteRejectsDirectorySymlinkPlantedAfterApproval(t *testing.T) {
	project, base := t.TempDir(), t.TempDir()
	dir, other := filepath.Join(base, "notes"), filepath.Join(base, "other")
	for _, d := range []string{dir, other} {
		if err := os.Mkdir(d, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(dir, "new", "notes.md")
	write := &Write{}
	args := map[string]any{"path": path, "content": "new notes"}
	tc := agent.ToolContext{WorkingDir: project, ApprovedScope: write.ApprovalScopeIn(args, project)}
	if err := os.Symlink(other, filepath.Join(dir, "new")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if _, err := write.Execute(t.Context(), tc, args); err == nil {
		t.Fatal("write followed a directory symlink planted after approval")
	}
	if _, err := os.Stat(filepath.Join(other, "notes.md")); !os.IsNotExist(err) {
		t.Fatalf("wrote through the symlink: %v", err)
	}
}

func TestApprovedExternalFileToolsResolveMissingDirectories(t *testing.T) {
	project, downloads := t.TempDir(), filepath.Join(t.TempDir(), "Downloads")
	if err := os.Mkdir(downloads, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(downloads, "new", "notes.md")
	for _, step := range []struct {
		tool agent.Tool
		args map[string]any
		want string
	}{
		{&Write{}, map[string]any{"path": path, "content": "new notes"}, "Wrote 9 bytes to " + path},
		{&Edit{}, map[string]any{"path": path, "old_text": "new", "new_text": "edited"}, "Updated " + path},
		{&Read{}, map[string]any{"path": path}, "edited notes"},
	} {
		tc := agent.ToolContext{WorkingDir: project, ApprovedScope: step.tool.ApprovalScopeIn(step.args, project)}
		result, err := step.tool.Execute(t.Context(), tc, step.args)
		if err != nil {
			t.Fatalf("%s: %v", step.tool.Name(), err)
		}
		if !strings.HasPrefix(result.Content, step.want) {
			t.Fatalf("%s = %q, want prefix %q", step.tool.Name(), result.Content, step.want)
		}
	}
	// Write created the approved directory, edit changed the file in place,
	// and read returned the result.
	if data, err := os.ReadFile(path); err != nil || string(data) != "edited notes" {
		t.Fatalf("content = %q, %v", data, err)
	}
}

func TestFileToolsWorkInHomeFolder(t *testing.T) {
	home, project := t.TempDir(), t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	const path = "~/notes/todo.md"
	absolute := filepath.Join(home, "notes", "todo.md")
	for _, step := range []struct {
		tool agent.Tool
		args map[string]any
		want string
	}{
		{&Write{}, map[string]any{"path": path, "content": "buy milk"}, "Wrote 8 bytes to " + path},
		{&Edit{}, map[string]any{"path": path, "old_text": "milk", "new_text": "bread"}, "Updated " + path},
		{&Read{}, map[string]any{"path": path}, "buy bread"},
	} {
		tc := agent.ToolContext{WorkingDir: project}
		if _, err := step.tool.Execute(t.Context(), tc, step.args); err == nil {
			t.Errorf("%s worked without approval", step.tool.Name())
		}
		tc.ApprovedScope = step.tool.ApprovalScopeIn(map[string]any{"path": absolute}, project)
		result, err := step.tool.Execute(t.Context(), tc, step.args)
		if err != nil || !strings.HasPrefix(result.Content, step.want) {
			t.Errorf("%s = %q, %v, want prefix %q", step.tool.Name(), result.Content, err, step.want)
		}
	}
	if data, err := os.ReadFile(absolute); err != nil || string(data) != "buy bread" {
		t.Errorf("content = %q, %v", data, err)
	}
	if left, err := os.ReadDir(project); err != nil || len(left) > 0 {
		t.Errorf("left %v in the project, %v", left, err)
	}
}

func TestReadAllowsAbsolutePathThroughSymlinkedWorkingDir(t *testing.T) {
	realDir := t.TempDir()
	path := filepath.Join(realDir, "note.txt")
	if err := os.WriteFile(path, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(t.TempDir(), "alias")
	if err := os.Symlink(realDir, alias); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: alias}, map[string]any{
		"path": path,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != "hello\n" {
		t.Fatalf("content = %q", result.Content)
	}
}

func TestReadRejectsAbsolutePathThroughParentSymlink(t *testing.T) {
	workDir := t.TempDir()
	outsideDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(outsideDir, "secret.txt"), []byte("secret\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(workDir, "escape")
	if err := os.Symlink(outsideDir, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}

	read := &Read{}
	args := map[string]any{"path": filepath.Join(link, "secret.txt")}
	if scope := read.ApprovalScopeIn(args, workDir); scope != "" {
		t.Fatalf("unexpected grant through an escaping symlink: %q", scope)
	}
	_, err := read.Execute(t.Context(), agent.ToolContext{WorkingDir: workDir}, args)
	if err == nil {
		t.Fatal("expected a path through an escaping symlink to fail")
	}
	if !strings.Contains(err.Error(), "path escapes working directory") {
		t.Fatalf("err = %v", err)
	}
}

func TestReadAllowsAbsolutePathWithInnerDotDot(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": filepath.Join(dir, "sub", "..", "note.txt"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != "hello\n" {
		t.Fatalf("content = %q", result.Content)
	}
}

func TestReadRejectsAbsoluteDirectory(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": filepath.Join(dir, "sub"),
	})
	if err == nil {
		t.Fatal("expected absolute directory to fail")
	}
	if !strings.Contains(err.Error(), "is a directory") {
		t.Fatalf("err = %v", err)
	}
}

func TestReadRejectsAbsoluteSymlink(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target.txt")
	if err := os.WriteFile(target, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "alias")
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": link,
	})
	if err == nil {
		t.Fatal("expected absolute symlink to be rejected")
	}
	if !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("err = %v, want symlink rejection", err)
	}
}

func TestExternalFilesRequireApprovalForEachAction(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(t.TempDir(), "note.txt")
	if err := os.WriteFile(path, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	args := map[string]any{"path": path, "old_text": "hello", "new_text": "edited", "content": "replaced"}
	tools := []agent.Tool{&Read{}, &Edit{}, &Write{}}
	for _, tool := range tools {
		for _, grant := range append(tools, nil) {
			if grant == tool {
				continue
			}
			tc := agent.ToolContext{WorkingDir: dir}
			if grant != nil {
				tc.ApprovedScope = grant.ApprovalScopeIn(args, dir)
			}
			if _, err := tool.Execute(t.Context(), tc, args); err == nil {
				t.Errorf("%s accepted grant %q", tool.Name(), tc.ApprovedScope)
			}
		}
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != "hello" {
		t.Fatalf("unapproved change: %q, %v", data, err)
	}
}

func TestApprovedFileTargetRequiresApprovedActionAndPath(t *testing.T) {
	project, dir := t.TempDir(), t.TempDir()
	path := filepath.Join(dir, "notes", "todo.md")
	write := &Write{}

	tc := agent.ToolContext{WorkingDir: project}
	if _, err := ApprovedFileTarget(tc, "write", path); err == nil {
		t.Error("got a target without approval")
	}
	tc.ApprovedScope = write.ApprovalScopeIn(map[string]any{"path": path}, project)
	if _, err := ApprovedFileTarget(tc, "edit", path); err == nil {
		t.Error("got an edit target with a write approval")
	}
	if _, err := ApprovedFileTarget(tc, "write", filepath.Join(dir, "other.md")); err == nil {
		t.Error("got a target for another file")
	}

	target, err := ApprovedFileTarget(tc, "write", path)
	if err != nil {
		t.Fatalf("approved write target failed: %v", err)
	}
	wantDir, err := canonicalPath(dir)
	if err != nil {
		t.Fatal(err)
	}
	wantPath := filepath.Join(wantDir, "notes", "todo.md")
	if target.Path() != wantPath {
		t.Errorf("target.Path() = %q, want %q", target.Path(), wantPath)
	}
	if _, err := target.ReadFile(1024); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing file ReadFile err = %v, want ErrNotExist", err)
	}

	if _, err := write.Execute(t.Context(), tc, map[string]any{"path": path, "content": "hello"}); err != nil {
		t.Fatal(err)
	}
	got, err := target.ReadFile(1024)
	if err != nil || string(got) != "hello" {
		t.Fatalf("ReadFile = (%q, %v), want (%q, nil)", got, err, "hello")
	}
	if _, err := target.ReadFile(3); err == nil {
		t.Error("ReadFile succeeded over byte limit")
	}

	localRel, err := ApprovedFileTarget(agent.ToolContext{WorkingDir: project}, "write", filepath.Join("sub", "note.md"))
	if err != nil || localRel.Path() != filepath.Join("sub", "note.md") {
		t.Errorf("local relative target = (%q, err=%v)", localRel.Path(), err)
	}
	localAbs, err := ApprovedFileTarget(agent.ToolContext{WorkingDir: project}, "write", filepath.Join(project, "sub", "note.md"))
	if err != nil || localAbs.Path() != filepath.Join("sub", "note.md") {
		t.Errorf("local absolute target = (%q, err=%v)", localAbs.Path(), err)
	}

	var zero FileTarget
	if _, err := zero.ReadFile(1024); !errors.Is(err, os.ErrInvalid) {
		t.Errorf("zero FileTarget.ReadFile err = %v, want ErrInvalid", err)
	}
}

func TestFileApprovalScopesUseResolvedTargets(t *testing.T) {
	dir := t.TempDir()
	root, err := workingDirAbs(dir)
	if err != nil {
		t.Fatal(err)
	}
	read := &Read{}
	edit := &Edit{}
	target := "read\x00" + filepath.Join(root, "notes.txt")

	if got := read.ApprovalScopeIn(map[string]any{"path": "notes.txt"}, dir); got != target {
		t.Fatalf("relative read scope = %q, want %q", got, target)
	}
	if got := read.ApprovalScopeIn(map[string]any{"path": filepath.Join(root, "notes.txt")}, dir); got != target {
		t.Fatalf("absolute read scope = %q, want the same scope as the relative read", got)
	}
	if got := read.ApprovalScopeIn(map[string]any{"path": "other.txt"}, dir); got == target {
		t.Fatalf("scopes collapsed across paths: %q", got)
	}
	if got, want := edit.ApprovalScopeIn(map[string]any{"path": "notes.txt"}, dir), "edit\x00"+filepath.Join(root, "notes.txt"); got != want {
		t.Fatalf("edit scope = %q, want %q", got, want)
	}
	if got := edit.ApprovalScopeIn(map[string]any{"path": filepath.Join(root, "notes.txt")}, dir); got != edit.ApprovalScopeIn(map[string]any{"path": "notes.txt"}, dir) {
		t.Fatalf("absolute edit scope = %q, want the same scope as the relative edit", got)
	}

	for _, tool := range []agent.Tool{read, edit, &Write{}} {
		const path = "../notes/todo.md"
		scope := tool.ApprovalScopeIn(map[string]any{"path": path}, dir)
		absolute := tool.ApprovalScopeIn(map[string]any{"path": filepath.Join(root, path)}, dir)
		if scope != absolute || !strings.HasPrefix(scope, externalFilePrefix) {
			t.Errorf("%s scope for %q = %q, want external scope %q", tool.Name(), path, scope, absolute)
		}
	}

	for _, path := range []string{"", " ", ".", ".."} {
		if got := read.ApprovalScopeIn(map[string]any{"path": path}, dir); got != "" {
			t.Errorf("invalid read path %q has a remembered scope %q", path, got)
		}
	}
	if got := edit.ApprovalScopeIn(map[string]any{}, dir); got != "" {
		t.Fatalf("missing edit path has a remembered scope %q", got)
	}
}

func TestReadStartEnd(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("one\ntwo\nthree\nfour\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":  "note.txt",
		"start": 2,
		"end":   3,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != "two\nthree\n" {
		t.Fatalf("content = %q", result.Content)
	}
}

func TestReadStartOnly(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("one\ntwo\nthree\nfour\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":  "note.txt",
		"start": 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != "three\nfour\n" {
		t.Fatalf("content = %q", result.Content)
	}
}

func TestReadEndOnly(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("one\ntwo\nthree\nfour\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "note.txt",
		"end":  2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != "one\ntwo\n" {
		t.Fatalf("content = %q", result.Content)
	}
}

type cancelOnRead struct {
	io.Reader
	cancel context.CancelFunc
}

func (r cancelOnRead) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	r.cancel()
	return n, err
}

func TestReadSelectionCanceledWhileSkippingLongLine(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	src := strings.NewReader(strings.Repeat("x", maxReadBytes+1) + "\ntarget\n")
	got, err := readLineSelection(ctx, cancelOnRead{src, cancel}, readSelection{start: 2, end: 2})
	if !errors.Is(err, context.Canceled) || got != "" || src.Len() == 0 {
		t.Fatalf("read returned %q, %v with %d bytes left, want cancellation before EOF", got, err, src.Len())
	}
}

func TestReadSelectionRejectsHugeSingleLine(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte(strings.Repeat("x", maxReadBytes+1)), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path":  "note.txt",
		"start": 1,
		"end":   1,
	})
	if err == nil {
		t.Fatal("expected huge selected line to fail")
	}
	if !strings.Contains(err.Error(), "selected content is too large") {
		t.Fatalf("err = %v", err)
	}
}

func TestReadAllWithinLimitRejectsGrowingRead(t *testing.T) {
	reader := io.MultiReader(
		strings.NewReader(strings.Repeat("x", maxReadBytes)),
		strings.NewReader("x"),
	)

	_, err := readAllWithinLimit(reader, maxReadBytes)
	if err == nil {
		t.Fatal("expected over-limit read to fail")
	}
	if !strings.Contains(err.Error(), "content is too large") {
		t.Fatalf("err = %v", err)
	}
}

func TestReadRejectsInvalidRange(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("one\ntwo\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, args := range []map[string]any{
		{"path": "note.txt", "start": 4, "end": 2},
		{"path": "note.txt", "end": 0},
		{"path": "note.txt", "end": -1},
		{"path": "note.txt", "end": "0"},
	} {
		_, err := (&Read{}).Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, args)
		if err == nil || !strings.Contains(err.Error(), "end must") {
			t.Errorf("read %v: expected invalid end, got %v", args, err)
		}
	}
	r, err := (&Read{}).Execute(t.Context(), agent.ToolContext{WorkingDir: dir}, map[string]any{"path": "note.txt", "start": 2})
	if err != nil || r.Content != "two\n" {
		t.Fatalf("omitted end: %q, %v", r.Content, err)
	}
}

func writeTestPNG(t *testing.T, dir, name string) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.RGBA{R: 0xff, A: 0xff})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestReadReturnsImageDataWhenModelSupportsImages(t *testing.T) {
	dir := t.TempDir()
	data := writeTestPNG(t, dir, "photo.png")

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir, SupportsImages: true}, map[string]any{
		"path": "photo.png",
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Images) != 1 {
		t.Fatalf("images = %d, want 1", len(result.Images))
	}
	if string(result.Images[0]) != string(data) {
		t.Fatal("image data mismatch")
	}
	if !strings.Contains(result.Content, "PNG image") {
		t.Fatalf("content = %q", result.Content)
	}
}

func TestReadRejectsImageWhenModelLacksImageSupport(t *testing.T) {
	dir := t.TempDir()
	writeTestPNG(t, dir, "photo.png")

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": "photo.png",
	})
	if err == nil || !strings.Contains(err.Error(), "does not support image input") {
		t.Fatalf("err = %v", err)
	}
}

func TestReadImageRejectsLineRanges(t *testing.T) {
	dir := t.TempDir()
	writeTestPNG(t, dir, "photo.png")

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir, SupportsImages: true}, map[string]any{
		"path":  "photo.png",
		"start": 1,
	})
	if err == nil || !strings.Contains(err.Error(), "line ranges are not supported for image files") {
		t.Fatalf("err = %v", err)
	}
}

func TestReadTextFileCarriesNoImages(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "note.txt"), []byte("plain text\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir, SupportsImages: true}, map[string]any{
		"path": "note.txt",
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Content != "plain text\n" || len(result.Images) != 0 {
		t.Fatalf("result = %#v", result)
	}
}

func TestEditRejectsOverlappingOccurrences(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	for text, old := range map[string]string{"ababa": "aba", "aaaaa": "aaa", "界界界": "界界"} {
		if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
		args := map[string]any{"path": "note.txt", "old_text": old, "new_text": "X"}
		tc := agent.ToolContext{WorkingDir: dir}
		if _, err := (&Edit{}).Execute(t.Context(), tc, args); err == nil {
			t.Fatalf("accepted ambiguous %q in %q", old, text)
		}
		if got, err := os.ReadFile(path); err != nil || string(got) != text {
			t.Fatalf("file after rejection: %q, %v", got, err)
		}
		args["replace_all"] = true
		if _, err := (&Edit{}).Execute(t.Context(), tc, args); err != nil {
			t.Fatal(err)
		}
		if got, err := os.ReadFile(path); err != nil || string(got) != strings.ReplaceAll(text, old, "X") {
			t.Fatalf("replace all: %q, %v", got, err)
		}
	}
}
