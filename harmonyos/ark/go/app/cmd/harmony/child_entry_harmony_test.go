//go:build harmonyos && harmony_ark

package main

import (
	"context"
	"errors"
	"maps"
	"net/http"
	"net/http/httptest"
	"testing"

	core "github.com/ollama/ollama/app/server"
	child "github.com/ollama/ollama/internal/harmonychild"
	"golang.org/x/sys/unix"
)

func TestArkLocalAPIFollowsVerifiedChild(t *testing.T) {
	t.Setenv("OLLAMA_HOST", "127.0.0.1:12434")
	id := core.CoreIdentity{PID: 7, StartTicks: 18}
	c := &harmonyCore{
		observe: func(string) (core.CoreIdentity, error) { return id, nil },
		proof: func(who core.CoreIdentity, addr string) string {
			if who == id && addr == "127.0.0.1:12434" {
				return "ark-private-channel-bind"
			}
			return ""
		},
	}
	snap := coreSnapshot{State: "ready", ReadinessProof: "ark-private-channel-bind+http", PID: id.PID, StartTicks: id.StartTicks}
	if got := c.arkLocalAPI(snap); got != "http://127.0.0.1:12434" {
		t.Fatalf("local API = %q", got)
	}
	snap.StartTicks++
	if c.arkLocalAPI(snap) != "" {
		t.Fatal("stale child still reported as ready")
	}
	snap.StartTicks--
	t.Setenv("OLLAMA_HOST", "127.0.0.1:11434")
	if c.arkLocalAPI(snap) != "" {
		t.Fatal("another service on the default port must not receive requests")
	}
}

func TestArkStorageLockPrecedesCoreReadiness(t *testing.T) {
	m := storageManagerFixture(t)
	next := m.core.guardArkRequests(http.NotFoundHandler())
	m.gate.Lock()
	locked := storageCall(m, next, "POST", "/api/pull", "{}")
	m.gate.Unlock()
	if locked.Code != http.StatusLocked {
		t.Fatalf("locked store returned %d", locked.Code)
	}
	if got := storageCall(m, next, "POST", "/api/pull", "{}"); got.Code != http.StatusServiceUnavailable {
		t.Fatalf("unavailable core returned %d", got.Code)
	}
}

func TestArkCoreUnavailable(t *testing.T) {
	for _, tc := range []struct {
		method, path string
		needsCore    bool
	}{
		{"GET", "/api/tags", true},
		{"POST", "/api/pull", true},
		{"POST", "/api/v1/chat/new", true},
		{"GET", "/api/harmony/downloads", true},
		{"GET", "/api/harmony/services", false},
		{"POST", "/api/harmony/services", false},
		{"GET", "/api/v1/chat/123", false},
		{"GET", "/api/v1/settings", false},
	} {
		if arkNeedsCore(httptest.NewRequest(tc.method, tc.path, nil)) != tc.needsCore {
			t.Errorf("%s %s", tc.method, tc.path)
		}
	}
}

func TestArkPrivateComponents(t *testing.T) {
	paths, err := harmonyRuntimeLayout("/old/bin/ollama-app")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"ollama-app":            child.Root + "/libollama_app.so",
		"ollama":                child.Root + "/libollama_core.so",
		"ollama-qwen4-x90":      child.Root + "/libollama_x90_short.so",
		"ollama-qwen4-x90-long": child.Root + "/libollama_x90_long.so",
	}
	if paths.BinRoot != child.Root || paths.Server != "" || !maps.Equal(paths.Components, want) {
		t.Fatalf("unexpected local installer layout: %+v", paths)
	}

	var s harmonyServer
	configureHarmonyServer(&s)
	if _, ok := s.backend.(noStandaloneServer); !ok {
		t.Fatal("must not use a standalone server from an earlier installation")
	}
	if err := s.backend.Start(t.Context(), serverConfig{}); err == nil {
		t.Fatal("unexpected standalone startup")
	}
	if err := s.backend.Stop(); err != nil {
		t.Fatal(err)
	}
}

func TestArkStorageStaysPrivate(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	if _, handled, err := harmonyManagedInspect(t.Context(), t.TempDir(), "qwen4:35b"); !handled || err == nil {
		t.Fatal("external model inspection must not fall through to a legacy executable")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, handled, err := harmonyManagedInspect(ctx, root, "qwen4:35b"); !handled || !errors.Is(err, context.Canceled) {
		t.Fatal("private inspection ignored cancellation")
	}
	if result, _, handled, err := harmonyManagedStorageProbe(t.Context(), -1, unix.Stat_t{}, ""); !handled || err == nil || result != nil {
		t.Fatal("unexpected native storage probe")
	}
}
