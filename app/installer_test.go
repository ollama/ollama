package app

import (
	"os"
	"strings"
	"testing"
)

func TestInstallerRunEntrySkipsSilentUpdate(t *testing.T) {
	contents, err := os.ReadFile("ollama.iss")
	if err != nil {
		t.Fatal(err)
	}

	inRunSection := false
	foundRunEntry := false
	for _, line := range strings.Split(string(contents), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "[") {
			inRunSection = strings.EqualFold(line, "[Run]")
			continue
		}
		if !inRunSection || line == "" || strings.HasPrefix(line, ";") {
			continue
		}
		if !strings.Contains(line, "{#MyAppExeName}") {
			continue
		}
		foundRunEntry = true

		flags := map[string]bool{}
		for _, part := range strings.Split(line, ";") {
			part = strings.TrimSpace(part)
			if !strings.HasPrefix(strings.ToLower(part), "flags:") {
				continue
			}
			for _, flag := range strings.Fields(strings.ToLower(strings.TrimSpace(part[len("flags:"):]))) {
				flags[flag] = true
			}
		}
		if !flags["postinstall"] {
			t.Error("interactive installs should still launch Ollama")
		}
		if !flags["skipifsilent"] {
			t.Error("silent updates must not launch Ollama")
		}
	}
	if !foundRunEntry {
		t.Fatal("installer has no [Run] entry for Ollama")
	}
}
