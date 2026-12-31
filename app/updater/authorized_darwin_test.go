package updater

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunHelperOnlyRunsOurInstaller(t *testing.T) {
	dir := t.TempDir()
	// Stand-ins for our installer and for one another program put in its place.
	installer := func(identifier string) string {
		data, err := os.ReadFile("/bin/echo")
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, identifier)
		if err := os.WriteFile(path, data, 0o755); err != nil {
			t.Fatal(err)
		}
		if out, err := exec.Command("/usr/bin/codesign", "--force", "--sign", "-", "--identifier", identifier, path).CombinedOutput(); err != nil {
			t.Fatalf("codesign: %s: %v", out, err)
		}
		return path
	}
	run := func(helper, requirement string) (string, error) {
		cmd := exec.Command("/bin/sh", "-c", runHelper, "OllamaUpdate", helper, requirement, "socket path", "42")
		cmd.Env = append(os.Environ(), "TMPDIR="+dir)
		out, err := cmd.Output()
		return strings.TrimSpace(string(out)), err
	}
	if out, err := run(installer("ours"), `identifier "ours"`); err != nil || out != "socket path 42" {
		t.Fatalf("our installer: %q, %v", out, err)
	}
	if out, err := run(installer("theirs"), `identifier "ours"`); err == nil || out != "" {
		t.Fatalf("ran a replaced installer: %q, %v", out, err)
	}
	// An ad hoc signature can claim our identifier, but not our certificate.
	if out, err := run(installer("com.ollama.ollama.update"), helperRequirement); err == nil || out != "" {
		t.Fatalf("ran an installer we didn't sign: %q, %v", out, err)
	}
}
