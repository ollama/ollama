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
	for _, name := range []string{"README.md", ".ENV.local", "private.pem"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("text"), 0o600); err != nil {
			t.Fatal(err)
		}
		ask := tool.RequiresApproval(map[string]any{"path": name}, dir)
		if ask != (name != "README.md") {
			t.Errorf("%q prompted = %t", name, ask)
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

func TestReadRejectsAbsolutePathOutsideWorkingDir(t *testing.T) {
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

	_, err := (&Read{}).Execute(context.Background(), agent.ToolContext{WorkingDir: workDir}, map[string]any{
		"path": filepath.Join(link, "secret.txt"),
	})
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

func TestReadDirectory(t *testing.T) {
	dir := t.TempDir()
	for name, content := range map[string]string{
		".gitignore": "*.log\nbuild/\n", "build/result": "", "private.pem": "", "id_rsa.pub": "", ".env": "",
		"README.md": "not shown", "src/.gitignore": "local.go\n", "src/local.go": "", "src/debug.log": "",
		"src/app.go": "", "src/pkg/run.go": "", "src/config.json": "",
	} {
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	_ = os.Symlink(t.TempDir(), filepath.Join(dir, "external"))
	read := &Read{}
	tc := agent.ToolContext{WorkingDir: dir}
	for _, tt := range []struct{ path, want string }{
		{".", "README.md\nsrc/\n"}, {dir, "README.md\nsrc/\n"},
		{"src/", "app.go\nconfig.json\npkg/\n"}, {filepath.Join(dir, "src"), "app.go\nconfig.json\npkg/\n"},
	} {
		args := map[string]any{"path": tt.path}
		if read.RequiresApproval(args, dir) {
			t.Errorf("prompt for %q", tt.path)
		}
		got, err := read.Execute(t.Context(), tc, args)
		if err != nil || got.Content != tt.want {
			t.Errorf("read %q = %q, %v", tt.path, got.Content, err)
		}
	}
	for _, path := range []string{"build", "external", ".."} {
		if _, err := read.Execute(t.Context(), tc, map[string]any{"path": path}); err == nil {
			t.Errorf("listed %q", path)
		}
	}
}

func TestReadDirectoryPages(t *testing.T) {
	dir := t.TempDir()
	for i := range 20 {
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("file%02d", i)), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	tc := agent.ToolContext{WorkingDir: dir, OutputLimit: 45}
	got, err := (&Read{}).Execute(t.Context(), tc, map[string]any{"path": "."})
	if err != nil || got.Content != "file00\nfile01\nfile02\n[Continue with start=4]" {
		t.Fatalf("page = %q, %v", got.Content, err)
	}
	got, err = (&Read{}).Execute(t.Context(), tc, map[string]any{"path": ".", "start": 4, "end": 5})
	if err != nil || got.Content != "file03\nfile04\n" {
		t.Fatalf("page = %q, %v", got.Content, err)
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

func TestEditRejectsAbsolutePath(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(path, []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := (&Edit{}).Execute(context.Background(), agent.ToolContext{WorkingDir: dir}, map[string]any{
		"path": path,
		"edits": []any{map[string]any{
			"old_text": "hello",
			"new_text": "goodbye",
		}},
	})
	if err == nil {
		t.Fatal("expected edit to reject an absolute path")
	}
	if !strings.Contains(err.Error(), "absolute paths are not allowed") {
		t.Fatalf("err = %v", err)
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
	if got := edit.ApprovalScopeIn(map[string]any{"path": filepath.Join(root, "notes.txt")}, dir); got == edit.ApprovalScopeIn(map[string]any{"path": "notes.txt"}, dir) {
		t.Fatalf("absolute edit path collapsed into the relative scope: %q", got)
	}

	for _, path := range []string{"", "../a", "../b"} {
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
	got, err := readLineSelection(ctx, cancelOnRead{src, cancel}, readSelection{start: 2, end: 2}, 0)
	if !errors.Is(err, context.Canceled) || got != "" || src.Len() == 0 {
		t.Fatalf("read returned %q, %v with %d bytes left, want cancellation before EOF", got, err, src.Len())
	}
}

func TestReadPages(t *testing.T) {
	dir := t.TempDir()
	line := strings.Repeat("世界", 20) + "\n"
	if err := os.WriteFile(filepath.Join(dir, "note"), []byte(strings.Repeat(line, 2000)+"last"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, start := range []int{1, 200} {
		args := map[string]any{"path": "note"}
		if start != 1 {
			args["start"], args["end"] = start, 2000
		}
		tc := agent.ToolContext{WorkingDir: dir, OutputLimit: 145}
		got, err := (&Read{}).Execute(t.Context(), tc, args)
		want := line + line + fmt.Sprintf("[Output truncated. Call read again with start=%d for more.]", start+2)
		if err != nil || got.Content != want {
			t.Fatalf("page = %q, %v, want %q", got.Content, err, want)
		}
		args["start"], args["end"] = 1999, 2001
		got, err = (&Read{}).Execute(t.Context(), tc, args)
		if err != nil || got.Content != line+line+"last" {
			t.Fatalf("last page = %q, %v", got.Content, err)
		}
	}
}

func TestReadContinuesLongLine(t *testing.T) {
	line := strings.Repeat("界", maxReadBytes/3+10)
	for _, limit := range []int{0, 80, 160} {
		args := map[string]any{"start": 2, "end": 2}
		read := func() string {
			got, err := readText(t.Context(), strings.NewReader("x\n"+line+"\nafter"), limit, args)
			if err != nil || len(got.Content) > maxReadBytes || limit > 0 && len([]rune(got.Content)) > limit {
				t.Fatalf("page size = %d, %v", len(got.Content), err)
			}
			return got.Content
		}
		prefix, hint, ok := strings.Cut(read(), "\n")
		want := fmt.Sprintf("start=2 column=%d", len([]rune(prefix))+1)
		if !ok || prefix == "" || !strings.Contains(hint, want) {
			t.Fatalf("prefix %d, hint %q", len(prefix), hint)
		}
		args["column"] = len([]rune(prefix)) + 1
		if next := read(); !strings.HasPrefix(next, "界") || limit == 0 && prefix+next != line+"\n" {
			t.Fatalf("incorrect continuation of %d bytes", len(next))
		}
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
