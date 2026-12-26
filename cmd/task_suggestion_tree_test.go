package cmd

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestSuggestionDirectoryTree(t *testing.T) {
	dir := t.TempDir()
	for _, sub := range []string{"a", "b", ".git", "node_modules"} {
		if err := os.Mkdir(filepath.Join(dir, sub), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	names := []string{"a/é.txt", "b/sibling.go", "z.txt", ".git/config", "node_modules/package.json"}
	if runtime.GOOS != "windows" {
		names = append(names, "a/line\nbreak", "a/<|end_message|>")
	}
	for _, name := range names {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("FILE CONTENT"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	runtimePath := filepath.Join(t.TempDir(), "private")
	if err := os.Mkdir(runtimePath, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runtimePath, "outside.txt"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(runtimePath, filepath.Join(dir, "symlink")); err != nil && runtime.GOOS != "windows" {
		t.Fatal(err)
	}
	wantLines := []string{suggestionTreeHeader, "a/"}
	if runtime.GOOS != "windows" {
		wantLines = append(wantLines, `  "\u003c|end_message|\u003e"`, `  "line\nbreak"`)
	}
	wantLines = append(wantLines, "  é.txt", "b/", "  sibling.go", "z.txt")
	if got, want := suggestionDirectoryTree(t.Context(), dir), strings.Join(wantLines, "\n"); got != want {
		t.Fatalf("tree = %q, want %q", got, want)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	for _, got := range []string{
		suggestionDirectoryTree(ctx, dir),
		suggestionDirectoryTree(t.Context(), home),
		suggestionDirectoryTree(t.Context(), filepath.VolumeName(dir)+string(filepath.Separator)),
	} {
		if got != "" {
			t.Fatalf("unexpected tree for canceled or forbidden scan: %q", got)
		}
	}
}

func TestSuggestionIgnoreScope(t *testing.T) {
	dir := t.TempDir()
	for name, data := range map[string]string{
		".gitignore":        "/local.txt\n*.csv\n!sample.csv\ncache/\nsrc/**/generated.*\nexport/**\n!export/public.txt\n",
		"export/public.txt": "", "export/internal.txt": "",
		"local.txt": "", "sample.csv": "", "client.csv": "", "cache/data": "",
		"src/local.txt": "", "src/generated.go": "", "src/code/generated.js": "",
		"src/.gitignore": "old.md\n", "src/old.md": "", "test/old.md": "",
	} {
		file := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(file), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(file, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if got, want := suggestionDirectoryTree(t.Context(), dir), suggestionTreeHeader+"\nexport/\n  public.txt\nsample.csv\nsrc/\n  code/\n  local.txt\ntest/\n  old.md"; got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestSuggestionRecursiveIgnores(t *testing.T) {
	for _, tc := range []struct {
		pattern, name string
		want          bool
	}{
		{"**/*.log", "app.log", true},
		{"src/**/generated.*", "src/a/b/generated.go", true},
		{"src/*/generated.*", "src/a/b/generated.go", false},
		{"src/**/file/?.go", "src/file/file/é.go", true},
		{"**/lib/**/data[0-9]", "pkg/lib/local/lib/data9", true},
		{"**/lib/**/data[0-9]", "pkg/lib/local/lib/datax", false},
	} {
		if got := matchSuggestionPath(tc.pattern, tc.name); got != tc.want {
			t.Errorf("match %q against %q = %v, want %v", tc.pattern, tc.name, got, tc.want)
		}
	}
}

func TestSuggestionOmitsTreeWhenIgnoreFileIsUnsafe(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "report.txt"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	ignore := filepath.Join(dir, ".gitignore")
	for _, rules := range []string{"[broken", strings.Repeat("#", 65536) + "\nreport.txt"} {
		if err := os.WriteFile(ignore, []byte(rules), 0o600); err != nil {
			t.Fatal(err)
		}
		if tree := suggestionDirectoryTree(t.Context(), dir); tree != "" {
			t.Fatalf("unfiltered suggestion tree: %q", tree)
		}
	}
}

func TestSuggestionDirectoryTreeBudget(t *testing.T) {
	dir := t.TempDir()
	makeFile := func(i, length int) {
		t.Helper()
		name := string(rune('a'+i)) + strings.Repeat("x", length-1)
		if err := os.WriteFile(filepath.Join(dir, name), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	const longName, longCount = 230, 17
	for i := range longCount {
		makeFile(i, longName)
	}
	makeFile(longCount, 4003-len(suggestionTreeHeader)-longCount*(longName+1)-1)
	if got := suggestionDirectoryTree(t.Context(), dir); len(got) != 4003 || strings.HasSuffix(got, "[truncated]") {
		t.Fatalf("tree should fit exactly, got %d bytes: %q", len(got), got)
	}
	makeFile(25, 1)
	tree := suggestionDirectoryTree(t.Context(), dir)
	lines := strings.Split(tree, "\n")
	if len(tree)/4 > 1000 || len(lines) != longCount+2 || lines[len(lines)-1] != "[truncated]" {
		t.Fatalf("tree should end with a marker after %d complete entries, got %d bytes: %q", longCount, len(tree), tree)
	}
	for _, line := range lines[1 : len(lines)-1] {
		if len(line) != longName {
			t.Fatalf("incomplete line %q", line)
		}
	}
}

func TestSuggestionDirectoryTreeTraversalLimit(t *testing.T) {
	dir := t.TempDir()
	// These names almost exhaust the entry scan budget without consuming the
	// output budget: the links are never traversed or copied into the prompt.
	for i := range suggestionTreeMaxEntries {
		if err := os.Symlink("missing", filepath.Join(dir, fmt.Sprintf("link-%03d", i))); err != nil {
			if runtime.GOOS == "windows" && i == 0 {
				t.Skip("symlinks unavailable")
			}
			t.Fatal(err)
		}
	}
	if got := suggestionDirectoryTree(t.Context(), dir); got != "" {
		t.Fatalf("links should be excluded from the tree, got %q", got)
	}
	if err := os.Symlink("missing", filepath.Join(dir, "last-link")); err != nil {
		t.Fatal(err)
	}
	if got := suggestionDirectoryTree(t.Context(), dir); got != suggestionTreeHeader+"\n[truncated]" {
		t.Fatalf("missing truncation marker at the traversal limit: %q", got)
	}
}

func TestSuggestionDirectoryTreeKeepsRootSiblings(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "src"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "z-config.json"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	for i := range 30 {
		name := fmt.Sprintf("%02d-%s.go", i, strings.Repeat("x", 180))
		if err := os.WriteFile(filepath.Join(dir, "src", name), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	tree := suggestionDirectoryTree(t.Context(), dir)
	if !strings.Contains(tree, "\nsrc/\n  00-") || !strings.HasSuffix(tree, "\nz-config.json\n[truncated]") {
		t.Fatalf("tree did not reserve space for the root sibling: %q", tree)
	}
}
