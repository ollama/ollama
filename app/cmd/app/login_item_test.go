//go:build darwin || linux

package main

import (
	"os"
	"regexp"
	"strings"
	"testing"
)

func TestUnregisterLoginItemDoesNotMountVolumes(t *testing.T) {
	source, err := os.ReadFile("app_darwin.m")
	if err != nil {
		t.Fatal(err)
	}

	function := regexp.MustCompile(`(?s)- \(void\)unregisterSelfFromLoginItem \{.*?\n\}`).FindString(string(source))
	if function == "" {
		t.Fatal("unregisterSelfFromLoginItem not found in app_darwin.m")
	}

	calls := regexp.MustCompile(`LSSharedFileListItemResolve\s*\(([^;]*)\)`).FindAllStringSubmatch(function, -1)
	if len(calls) == 0 {
		t.Fatal("LSSharedFileListItemResolve call not found in unregisterSelfFromLoginItem")
	}

	for _, call := range calls {
		args := strings.Split(call[1], ",")
		if len(args) < 2 {
			t.Fatalf("LSSharedFileListItemResolve args = %q, want item and resolution flags", call[1])
		}
		flags := strings.TrimSpace(args[1])
		for _, want := range []string{
			"kLSSharedFileListNoUserInteraction",
			"kLSSharedFileListDoNotMountVolumes",
		} {
			if !strings.Contains(flags, want) {
				t.Fatalf("LSSharedFileListItemResolve flags = %q, missing %s: resolving login items can synchronously mount network volumes and block the UI", flags, want)
			}
		}
	}
}
