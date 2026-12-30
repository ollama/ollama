//go:build cgo && (darwin || (linux && cuda))

package main

import (
	"os/exec"
	"path/filepath"
	"testing"
)

func TestScheduler(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "scheduler")
	for _, cmd := range []*exec.Cmd{
		exec.Command("c++", "-std=c++17", "test/schedule.cpp", "-o", bin),
		exec.Command(bin),
	} {
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%s: %v\n%s", cmd, err, out)
		}
	}
}
