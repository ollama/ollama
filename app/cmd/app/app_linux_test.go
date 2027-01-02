//go:build linux

package main

import (
	"bytes"
	"image/png"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/app/store"
)

func TestHostExposes(t *testing.T) {
	tests := []struct {
		host string
		want bool
	}{
		{"127.0.0.1:11434", false},
		{"localhost:11434", false},
		{"0.0.0.0:11434", true},
		{":11434", true},
		{"[::]:11434", true},
		{"[::1]:11434", false},
		{"192.168.1.5:11434", true},
		{"http://127.0.0.1:11434", false},
		{"http://0.0.0.0:11434", true},
		{"unix:///tmp/ollama.sock", false},
		{"", false},
	}
	for _, tt := range tests {
		if got := hostExposes(tt.host); got != tt.want {
			t.Errorf("hostExposes(%q) = %v, want %v", tt.host, got, tt.want)
		}
	}
}

func TestDesktopEntry(t *testing.T) {
	got := desktopEntry("/opt/Ollama App/ollama-app")
	for _, want := range []string{
		"Exec=\"/opt/Ollama App/ollama-app\" %u",
		"Icon=ollama",
		"MimeType=x-scheme-handler/ollama;",
		"StartupWMClass=Ollama-app",
		"StartupNotify=true",
		"Type=Application",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("desktopEntry missing %q:\n%s", want, got)
		}
	}
}

func TestAppIconPNG(t *testing.T) {
	icon, err := appIconPNG()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasPrefix(icon, pngSignature) {
		t.Fatalf("icon is not a PNG")
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(icon))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Width != 256 || cfg.Height != 256 {
		t.Errorf("icon size = %dx%d, want 256x256", cfg.Width, cfg.Height)
	}
}

func TestMergeServiceEnvironmentCloudOptOut(t *testing.T) {
	base := store.Settings{Models: "/home/u/.ollama/models"}

	// OLLAMA_NO_CLOUD=0 must not clear the user's independent opt-out.
	settings, disableCloud, changed := mergeServiceEnvironment(base, true, map[string]string{"OLLAMA_NO_CLOUD": "0"})
	if disableCloud != nil {
		t.Errorf("disableCloud = %v, want nil for OLLAMA_NO_CLOUD=0", *disableCloud)
	}
	if changed || settings != base {
		t.Errorf("settings changed = %v (%#v), want unchanged", changed, settings)
	}

	// A service disabling cloud is reflected in the app.
	settings, disableCloud, _ = mergeServiceEnvironment(base, false, map[string]string{"OLLAMA_NO_CLOUD": "1"})
	if disableCloud == nil || !*disableCloud {
		t.Fatalf("disableCloud = %v, want true", disableCloud)
	}
	if settings != base {
		t.Errorf("cloud-only sync changed settings: %#v", settings)
	}

	// Already disabled: nothing to write.
	if _, disableCloud, _ = mergeServiceEnvironment(base, true, map[string]string{"OLLAMA_NO_CLOUD": "true"}); disableCloud != nil {
		t.Errorf("disableCloud = %v, want nil when already disabled", *disableCloud)
	}
}

func TestMergeServiceEnvironmentAdoptsSettings(t *testing.T) {
	base := store.Settings{}
	settings, _, changed := mergeServiceEnvironment(base, false, map[string]string{
		"OLLAMA_MODELS":         "/mnt/My Models",
		"OLLAMA_HOST":           "0.0.0.0:11434",
		"OLLAMA_CONTEXT_LENGTH": "8192",
		"OLLAMA_ORIGINS":        "*",
	})
	if !changed {
		t.Fatal("expected settings to change")
	}
	if settings.Models != "/mnt/My Models" {
		t.Errorf("Models = %q", settings.Models)
	}
	if !settings.Expose {
		t.Error("Expose = false, want true")
	}
	if settings.ContextLength != 8192 {
		t.Errorf("ContextLength = %d", settings.ContextLength)
	}
	if !settings.Browser {
		t.Error("Browser = false, want true")
	}
}

func TestMergeServiceEnvironmentNarrowsOrigins(t *testing.T) {
	settings := store.Settings{Browser: true}
	got, _, changed := mergeServiceEnvironment(settings, false, map[string]string{"OLLAMA_ORIGINS": "chrome-extension://*"})
	if !changed || got.Browser {
		t.Errorf("Browser = %v changed = %v, want false/true for an extension-only allowlist", got.Browser, changed)
	}
	got, _, changed = mergeServiceEnvironment(settings, false, map[string]string{})
	if !changed || got.Browser {
		t.Errorf("Browser = %v changed = %v, want false/true when origins are unset", got.Browser, changed)
	}
}

func TestMergeServiceEnvironmentKeepsWildcard(t *testing.T) {
	settings := store.Settings{}
	got, _, changed := mergeServiceEnvironment(settings, false, map[string]string{"OLLAMA_ORIGINS": "http://a,*"})
	if !changed || !got.Browser {
		t.Errorf("Browser = %v changed = %v, want true/true for a wildcard list", got.Browser, changed)
	}
}

func TestOriginsAllowAny(t *testing.T) {
	tests := []struct {
		origins string
		want    bool
	}{
		{"*", true},
		{"http://localhost:*", false},
		{"chrome-extension://*", false},
		{"http://a,http://b,*", true},
		{"http://a http://b *", false},
		{"", false},
	}
	for _, tt := range tests {
		if got := originsAllowAny(tt.origins); got != tt.want {
			t.Errorf("originsAllowAny(%q) = %v, want %v", tt.origins, got, tt.want)
		}
	}
}

func TestMergeServiceEnvironmentCloudBoolSpellings(t *testing.T) {
	for _, value := range []string{"1", "t", "T", "TRUE", "true", "True"} {
		_, disableCloud, _ := mergeServiceEnvironment(store.Settings{}, false, map[string]string{"OLLAMA_NO_CLOUD": value})
		if disableCloud == nil || !*disableCloud {
			t.Errorf("OLLAMA_NO_CLOUD=%q was not recognized", value)
		}
	}
	for _, value := range []string{"0", "f", "FALSE", "false"} {
		_, disableCloud, _ := mergeServiceEnvironment(store.Settings{}, true, map[string]string{"OLLAMA_NO_CLOUD": value})
		if disableCloud != nil {
			t.Errorf("OLLAMA_NO_CLOUD=%q cleared the opt-out", value)
		}
	}
}

func TestMergeServiceEnvironmentContextAuto(t *testing.T) {
	settings := store.Settings{ContextLength: 8192}
	got, _, changed := mergeServiceEnvironment(settings, false, map[string]string{"OLLAMA_CONTEXT_LENGTH": "0"})
	if !changed || got.ContextLength != 0 {
		t.Errorf("ContextLength = %d changed = %v, want 0/true for automatic mode", got.ContextLength, changed)
	}
}

func TestAutostart(t *testing.T) {
	a := autostart{path: filepath.Join(t.TempDir(), "autostart", "ollama-app.desktop"), exe: "/usr/bin/ollama-app"}
	for _, want := range []bool{false, true, false} {
		if err := a.SetEnabled(want); err != nil {
			t.Fatal(err)
		}
		status, err := a.Status()
		if err != nil {
			t.Fatal(err)
		}
		if status.Enabled != want {
			t.Fatalf("enabled = %v, want %v", status.Enabled, want)
		}
	}
}
