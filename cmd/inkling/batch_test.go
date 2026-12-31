//go:build cgo && (darwin || ((linux || windows) && cuda))

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestScheduler(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "scheduler.exe")
	cxx := os.Getenv("CXX")
	if cxx == "" {
		cxx = "c++"
	}
	for _, cmd := range []*exec.Cmd{
		exec.Command(cxx, "-std=c++17", "test/schedule.cpp", "-o", bin),
		exec.Command(bin, t.TempDir()),
	} {
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%s: %v\n%s", cmd, err, out)
		}
	}
}
