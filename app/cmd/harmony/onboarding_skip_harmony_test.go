//go:build harmonyos

package main

import (
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/app/store"
)

func TestEnsureHarmonyInitialSettingsDefaultSkipsOnboarding(t *testing.T) {
	prev := harmonySkipOnboarding
	harmonySkipOnboarding = "1"
	t.Cleanup(func() { harmonySkipOnboarding = prev })

	db := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer db.Close()

	ensureHarmonyInitialSettings(db)

	got, err := db.Settings()
	if err != nil {
		t.Fatalf("read settings: %v", err)
	}
	if got.OnboardingVersion < store.CurrentOnboardingVersion {
		t.Fatalf("expected OnboardingVersion >= %d, got %d", store.CurrentOnboardingVersion, got.OnboardingVersion)
	}
	if !got.SidebarOpen {
		t.Fatalf("expected SidebarOpen=true on first-run default skip")
	}

	// User collapsing the sidebar afterward must be preserved on subsequent launches.
	got.SidebarOpen = false
	if err := db.SetSettings(got); err != nil {
		t.Fatalf("save collapsed sidebar: %v", err)
	}
	ensureHarmonyInitialSettings(db)
	after, err := db.Settings()
	if err != nil {
		t.Fatalf("re-read settings: %v", err)
	}
	if after.SidebarOpen {
		t.Fatalf("expected user-collapsed SidebarOpen=false to be preserved")
	}
}

func TestEnsureHarmonyInitialSettingsRespectsWithOnboardingFlag(t *testing.T) {
	prev := harmonySkipOnboarding
	harmonySkipOnboarding = "0"
	t.Cleanup(func() { harmonySkipOnboarding = prev })

	db := &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	defer db.Close()

	ensureHarmonyInitialSettings(db)

	got, err := db.Settings()
	if err != nil {
		t.Fatalf("read settings: %v", err)
	}
	if got.OnboardingVersion != 0 {
		t.Fatalf("expected OnboardingVersion=0 when harmonySkipOnboarding=0, got %d", got.OnboardingVersion)
	}
}
