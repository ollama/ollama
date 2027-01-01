package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestSquirrel(t *testing.T) {
	contents := filepath.Join(t.TempDir(), "Test Bundle.app", "Contents")
	framework := filepath.Join(contents, "Frameworks", "Squirrel.framework", "Versions", "A")
	for _, dir := range []string{filepath.Join(contents, "MacOS"), filepath.Join(framework, "Resources")} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	helper := filepath.Join(framework, "Squirrel")
	if out, err := exec.Command("clang", "../squirrel/main.c", "-o", helper).CombinedOutput(); err != nil {
		t.Fatalf("building Squirrel: %v\n%s", err, out)
	}
	shipIt := filepath.Join(framework, "Resources", "ShipIt")
	if err := os.Symlink("../Squirrel", shipIt); err != nil {
		t.Fatal(err)
	}
	app := filepath.Join(contents, "MacOS", "Ollama")
	// A login launch must survive removal of the agent's process group.
	const script = `#!/bin/sh
if [ "$1" = "--login" ]; then
    [ "$(ps -o pgid= -p $$)" -eq "$$" ] || exit 1
fi
printf '[%s]' "$@"
`
	if err := os.WriteFile(app, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(helper, "background").CombinedOutput(); err != nil || string(out) != "[--login]" {
		t.Fatalf("login item: got %q, %v", out, err)
	}
	url := "file:///Applications/Test Bundle.app"
	if out, err := exec.Command(shipIt, "___launch___", url).CombinedOutput(); err != nil || string(out) != "[___launch___]["+url+"]" {
		t.Fatalf("ShipIt: got %q, %v", out, err)
	}
	if err := exec.Command(shipIt, "___launch___").Run(); err == nil {
		t.Fatal("accepted launch without an app URL")
	}
}
