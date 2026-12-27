package cmd

import (
	"bytes"
	"net/http"
	"net/http/httptest"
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

func TestRunRequiresExperimentalChat(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Errorf("unexpected request to %s", r.URL.Path)
		http.Error(w, "unexpected request", http.StatusBadRequest)
	}))
	defer server.Close()
	t.Setenv("OLLAMA_HOST", server.URL)
	for _, flag := range []string{"--auto", "--auto=false", "--yolo", "--permission-mode=full", "--review-model=reader", "--x-auto-verify"} {
		root := NewCLI()
		root.SetArgs([]string{"run", "writer", flag, "hello"})
		name, _, _ := strings.Cut(flag, "=")
		if err := root.Execute(); err == nil || !strings.Contains(err.Error(), name+" requires -x") {
			t.Errorf("run %s: %v", flag, err)
		}
	}
	root := NewCLI()
	root.SetArgs([]string{"run", "-x=false", "--yolo"})
	if err := root.Execute(); err == nil || !strings.Contains(err.Error(), "--yolo requires -x") {
		t.Errorf("disabled experimental chat: %v", err)
	}
}

func TestRunExperimentalPicker(t *testing.T) {
	run, _, err := NewCLI().Find([]string{"run"})
	if err != nil {
		t.Fatal(err)
	}
	if err := run.ValidateArgs(nil); err == nil {
		t.Fatal("run without -x should require a model")
	}
	if err := run.ParseFlags([]string{"-x"}); err != nil {
		t.Fatal(err)
	}
	if err := run.ValidateArgs(nil); err != nil {
		t.Fatalf("run -x should allow the picker: %v", err)
	}
}

func TestRunExperimentalHelp(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		root := NewCLI()
		var help bytes.Buffer
		root.SetOut(&help)
		args := []string{"run", "--help"}
		if enabled {
			args = append(args, "-x")
		}
		root.SetArgs(args)
		if err := root.Execute(); err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"auto", "yolo", "review-model", "permission-mode", "x-auto-verify"} {
			if strings.Contains(help.String(), "--"+name) != enabled {
				t.Errorf("unexpected --%s visibility in %v", name, args)
			}
		}
	}
}

func TestRunChecksTaskFlags(t *testing.T) {
	cmd, _, err := NewCLI().Find([]string{"run"})
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.ParseFlags([]string{"writer", "--permission-mode", "yolo", "-x"}); err != nil {
		t.Fatal(err)
	}
	if err := RunHandler(cmd, cmd.Flags().Args()); err == nil || !strings.Contains(err.Error(), "--permission-mode takes ask, auto or full") {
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
