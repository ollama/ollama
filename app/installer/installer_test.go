package installer

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func runEntries(t *testing.T) []string {
	t.Helper()

	data, err := os.ReadFile(filepath.Join("..", "ollama.iss"))
	if err != nil {
		t.Fatal(err)
	}

	var entries []string
	inRun := false
	var current string
	flush := func() {
		if current != "" {
			entries = append(entries, current)
			current = ""
		}
	}

	for _, line := range strings.Split(string(data), "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "[") && strings.HasSuffix(trimmed, "]") {
			flush()
			inRun = strings.EqualFold(trimmed, "[Run]")
			continue
		}
		if !inRun {
			continue
		}
		if trimmed == "" || strings.HasPrefix(trimmed, ";") {
			flush()
			continue
		}
		if strings.HasSuffix(trimmed, "\\") {
			current += strings.TrimSpace(strings.TrimSuffix(trimmed, "\\")) + " "
			continue
		}
		current += trimmed
		flush()
	}
	flush()

	return entries
}

func TestInstallRunSkipsSilent(t *testing.T) {
	var appEntry string
	for _, entry := range runEntries(t) {
		if strings.Contains(entry, "{#MyAppExeName}") && strings.Contains(strings.ToLower(entry), "postinstall") {
			appEntry = entry
			break
		}
	}
	if appEntry == "" {
		t.Fatal("missing [Run] entry that launches {#MyAppExeName} after install")
	}

	lower := strings.ToLower(appEntry)
	flagsIndex := strings.Index(lower, "flags:")
	if flagsIndex == -1 {
		t.Fatalf("run entry launching {#MyAppExeName} has no Flags field: %s", appEntry)
	}
	flags := strings.Fields(lower[flagsIndex+len("flags:"):])
	for _, flag := range flags {
		if flag == "skipifsilent" {
			return
		}
	}
	t.Errorf("run entry launching {#MyAppExeName} must include skipifsilent flag: %s", appEntry)
}
