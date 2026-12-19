package chat

import (
	"strings"
	"testing"
)

func TestBuildEditorCmdDefault(t *testing.T) {
	old := editorLookPath
	defer func() { editorLookPath = old }()
	editorLookPath = func(string) (string, error) { return "/usr/local/bin/nvim", nil }
	t.Setenv("OLLAMA_EDITOR", "")

	cmd, err := buildEditorCmd("/work")
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(cmd.Args, " "); got != "nvim ." {
		t.Fatalf("args = %q", got)
	}
	if cmd.Dir != "/work" {
		t.Fatalf("dir = %q", cmd.Dir)
	}
}

func TestBuildEditorCmdOverride(t *testing.T) {
	t.Setenv("OLLAMA_EDITOR", "nvim /tmp/notes.md")
	cmd, err := buildEditorCmd("/work")
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(cmd.Args, " "); got != "sh -c nvim /tmp/notes.md" {
		t.Fatalf("args = %q", got)
	}
	if cmd.Dir != "/work" {
		t.Fatalf("dir = %q", cmd.Dir)
	}
}

func TestBuildEditorCmdNoNvim(t *testing.T) {
	old := editorLookPath
	defer func() { editorLookPath = old }()
	editorLookPath = func(string) (string, error) { return "", errTestNoNvim }
	t.Setenv("OLLAMA_EDITOR", "")
	if _, err := buildEditorCmd("/work"); err == nil || !strings.Contains(err.Error(), "nvim not found") {
		t.Fatalf("err = %v", err)
	}
}

func TestBuildDiffViewerCmdDefault(t *testing.T) {
	old := diffViewerLookPath
	defer func() { diffViewerLookPath = old }()
	diffViewerLookPath = func(string) (string, error) { return "/usr/local/bin/nvim", nil }
	t.Setenv("OLLAMA_DIFF", "")

	cmd, err := buildDiffViewerCmd("/work")
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(cmd.Args, " "); got != "nvim -c DiffviewOpen" {
		t.Fatalf("args = %q", got)
	}
	if cmd.Dir != "/work" {
		t.Fatalf("dir = %q", cmd.Dir)
	}
}

func TestBuildDiffViewerCmdOverride(t *testing.T) {
	t.Setenv("OLLAMA_DIFF", "nvim -c 'DiffviewOpen main...HEAD'")
	cmd, err := buildDiffViewerCmd("/work")
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(cmd.Args, " "); got != "sh -c nvim -c 'DiffviewOpen main...HEAD'" {
		t.Fatalf("args = %q", got)
	}
}

func TestBuildDiffViewerCmdNoNvim(t *testing.T) {
	old := diffViewerLookPath
	defer func() { diffViewerLookPath = old }()
	diffViewerLookPath = func(string) (string, error) { return "", errTestNoNvim }
	t.Setenv("OLLAMA_DIFF", "")
	if _, err := buildDiffViewerCmd("/work"); err == nil || !strings.Contains(err.Error(), "nvim not found") {
		t.Fatalf("err = %v", err)
	}
}

var errTestNoNvim = errTest("no nvim")

type errTest string

func (e errTest) Error() string { return string(e) }
