package envconfig

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestOllamaHome(t *testing.T) {
	platformHome := "HOME"
	if runtime.GOOS == "windows" {
		platformHome = "USERPROFILE"
	} else if runtime.GOOS == "plan9" {
		platformHome = "home"
	}
	t.Setenv(platformHome, t.TempDir())
	t.Setenv("OLLAMA_HOME", "")
	t.Setenv("OLLAMA_MODELS", "")
	if got, want := Home(), filepath.Join(os.Getenv(platformHome), ".ollama"); got != want {
		t.Fatalf("Home() = %q, want %q", got, want)
	}
	if got, want := Models(), filepath.Join(Home(), "models"); got != want {
		t.Fatalf("Models() = %q, want %q", got, want)
	}
	override := filepath.Join(t.TempDir(), "custom home")
	t.Setenv("OLLAMA_HOME", override)
	if got, want := Home(), override; got != want {
		t.Fatalf("Home() = %q, want %q", got, want)
	}
	if got, want := Models(), filepath.Join(override, "models"); got != want {
		t.Fatalf("Models() = %q, want %q", got, want)
	}
	models := filepath.Join(t.TempDir(), "explicit models")
	t.Setenv("OLLAMA_MODELS", models)
	if got := Models(); got != models {
		t.Fatalf("Models() = %q, want %q", got, models)
	}
}

func TestOllamaHomeServerConfig(t *testing.T) {
	t.Cleanup(ReloadServerConfig)
	first, second := t.TempDir(), t.TempDir()
	t.Setenv("OLLAMA_NO_CLOUD", "")
	if err := os.WriteFile(filepath.Join(first, "server.json"), []byte("{\"disable_ollama_cloud\":true}"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_HOME", first)
	ReloadServerConfig()
	if got := NoCloudSource(); got != "config" {
		t.Fatalf("NoCloudSource() = %q, want config", got)
	}
	t.Setenv("OLLAMA_HOME", second)
	ReloadServerConfig()
	if got := NoCloudSource(); got != "none" {
		t.Fatalf("NoCloudSource() = %q, want none", got)
	}
}
