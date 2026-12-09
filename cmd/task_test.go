package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHasAudio(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"a.wav", "b.png"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for prompt, want := range map[string]bool{
		"transcribe " + filepath.Join(dir, "a.wav"):       true,
		"describe " + filepath.Join(dir, "b.png"):         false,
		"transcribe " + filepath.Join(dir, "missing.wav"): false,
		"no files here": false,
	} {
		if got := hasAudio(prompt); got != want {
			t.Errorf("hasAudio(%q) = %v, want %v", prompt, got, want)
		}
	}
}

func TestRunCommandSurface(t *testing.T) {
	root := NewCLI()
	run, _, err := root.Find([]string{"run"})
	if err != nil || run.Name() != "run" {
		t.Fatalf("find run: %v", err)
	}
	if err := run.ParseFlags([]string{"-a", "dsh"}); err == nil {
		t.Fatal("run accepted a harness selector")
	}
	if cmd, _, _ := root.Find([]string{"connect", "gmail"}); cmd != nil && cmd != root {
		t.Fatalf("unexpected command %s", cmd.CommandPath())
	}
}

func TestRunChecksTaskFlags(t *testing.T) {
	run := func(set ...string) error {
		cmd := newRunTestCmd(t)
		cmd.Flags().String("review-model", "", "")
		cmd.Flags().String("permission-mode", "", "")
		for i := 0; i+1 < len(set); i += 2 {
			cmd.Flags().Set(set[i], set[i+1])
		}
		return RunHandler(cmd, []string{"m", "hi"})
	}
	t.Setenv("OLLAMA_HOST", "http://127.0.0.1:1")
	if err := run("permission-mode", "yolo"); err == nil || !strings.Contains(err.Error(), "--permission-mode takes ask, auto or full") {
		t.Errorf("unexpected permission mode result: %v", err)
	}
}

func TestInHome(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	project := filepath.Join(home, "src", "app")
	if err := os.MkdirAll(project, 0o755); err != nil {
		t.Fatal(err)
	}
	if !inHome(home) || inHome(project) || inHome(filepath.Dir(home)) {
		t.Errorf("inHome: home %v, project %v, parent %v", inHome(home), inHome(project), inHome(filepath.Dir(home)))
	}
}
