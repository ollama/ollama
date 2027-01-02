package launch

import (
	"os"
	"path/filepath"
	"testing"

	"gopkg.in/yaml.v3"
)

func TestMCodeWriteConfigCreatesOllamaProvider(t *testing.T) {

	dir := t.TempDir()
	t.Setenv("MINIMAX_DATA_DIR", dir)
	t.Setenv("OLLAMA_HOST", "127.0.0.1:11434")

	models := []LaunchModel{
		{Name: "qwen2.5:0.5b", ContextLength: 8192, MaxOutputTokens: 1024},
		{Name: "llama3.2", ContextLength: 131072},
	}
	if err := writeMCodeConfig("qwen2.5:0.5b", models); err != nil {
		t.Fatalf("writeMCodeConfig: %v", err)
	}

	data, err := os.ReadFile(filepath.Join(dir, "config.yaml"))
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	var cfg map[string]any
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	providers, _ := cfg["custom_provider"].(map[string]any)
	provider, _ := providers["ollama"].(map[string]any)
	if provider == nil {
		t.Fatalf("missing custom_provider.ollama: %#v", cfg)
	}
	if got, _ := provider["api"].(string); got != "openai-completions" {
		t.Fatalf("api = %q", got)
	}
	options, _ := provider["options"].(map[string]any)
	if got, _ := options["baseURL"].(string); got != "http://127.0.0.1:11434/v1" {
		t.Fatalf("baseURL = %q", got)
	}
	entries, _ := provider["models"].(map[string]any)
	if _, ok := entries["qwen2.5:0.5b"]; !ok {
		t.Fatalf("missing primary model: %#v", entries)
	}
	if _, ok := entries["llama3.2"]; !ok {
		t.Fatalf("missing secondary model: %#v", entries)
	}
	if got, _ := cfg["defaultModel"].(string); got != "custom_provider:ollama/qwen2.5:0.5b" {
		t.Fatalf("defaultModel = %q", got)
	}
}

func TestMCodeWriteConfigPreservesOtherProviders(t *testing.T) {

	dir := t.TempDir()
	t.Setenv("MINIMAX_DATA_DIR", dir)
	t.Setenv("OLLAMA_HOST", "127.0.0.1:11434")

	path := filepath.Join(dir, "config.yaml")
	initial := []byte("logLevel: info\ncustom_provider:\n  work:\n    name: Work\n    kind: custom\n    enabled: true\n")
	if err := os.WriteFile(path, initial, 0o600); err != nil {
		t.Fatal(err)
	}

	if err := writeMCodeConfig("gemma3", []LaunchModel{{Name: "gemma3", ContextLength: 8192}}); err != nil {
		t.Fatalf("writeMCodeConfig: %v", err)
	}

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := yaml.Unmarshal(data, &cfg); err != nil {
		t.Fatal(err)
	}
	providers, _ := cfg["custom_provider"].(map[string]any)
	if _, ok := providers["work"]; !ok {
		t.Fatalf("lost work provider: %#v", providers)
	}
	if _, ok := providers["ollama"]; !ok {
		t.Fatalf("missing ollama provider: %#v", providers)
	}
	if got, _ := cfg["logLevel"].(string); got != "info" {
		t.Fatalf("logLevel = %q", got)
	}
}

func TestMCodeModelAlias(t *testing.T) {
	if got := mcodeModelAlias("qwen2.5:0.5b"); got != "custom_provider:ollama/qwen2.5:0.5b" {
		t.Fatalf("alias = %q", got)
	}
}

func TestLookupIntegrationMCode(t *testing.T) {
	for _, name := range []string{"mcode", "minimax-code", "minimax"} {
		canonical, runner, err := LookupIntegration(name)
		if err != nil {
			t.Fatalf("LookupIntegration(%q): %v", name, err)
		}
		if canonical != "mcode" {
			t.Fatalf("canonical = %q", canonical)
		}
		if _, ok := runner.(*MCode); !ok {
			t.Fatalf("runner type = %T", runner)
		}
	}
}
