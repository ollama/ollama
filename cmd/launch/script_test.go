package launch

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// macOS checks each new executable the first time it runs. Use one shell
// entry point for all the fakes, with a separate script beside each link.
// Sourcing it keeps $0, the arguments and stdin of the original command.
var scriptLauncher string

func linkScript(t *testing.T, path, content string) {
	t.Helper()
	if runtime.GOOS != "darwin" {
		if err := os.WriteFile(path, []byte(content), 0o755); err != nil {
			t.Fatal(err)
		}
		return
	}
	if err := os.WriteFile(path+".sh", []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(scriptLauncher, path); err != nil {
		t.Fatal(err)
	}
}

func setupScriptLauncher() (cleanup func(), err error) {
	dir, err := os.MkdirTemp("", "launch-scripts")
	if err != nil {
		return nil, err
	}
	scriptLauncher = filepath.Join(dir, "run")
	if err := os.WriteFile(scriptLauncher, []byte("#!/bin/sh\n. \"$0.sh\"\n"), 0o555); err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	return func() { os.RemoveAll(dir) }, nil
}
