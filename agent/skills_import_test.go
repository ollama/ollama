package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeImportFixtureSkill(t *testing.T, dir string) {
	t.Helper()
	contents, err := os.ReadFile(filepath.Join("testdata", "import", "release-notes", skillFilename))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "release-notes", skillFilename)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, contents, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestImportSkillsCopiesFixtureAndIsIdempotent(t *testing.T) {
	source := t.TempDir()
	destination := t.TempDir()
	writeImportFixtureSkill(t, source)
	writeCatalogSkill(t, source, "broken", "---\nname: another-skill\ndescription: Deliberately invalid.\n---\nIgnore this.")
	if err := os.MkdirAll(filepath.Join(source, "release-notes", "references"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "release-notes", "references", "style.txt"), []byte("Keep it short.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(source, "release-notes", "scripts"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "release-notes", "scripts", "prepare.sh"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "ignored.md"), []byte("Ignored root file.\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	result, err := importSkillsFromDir("codex", source, destination)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := strings.Join(result.Imported, ","), "release-notes"; got != want {
		t.Fatalf("imported = %q, want %q", got, want)
	}
	catalog, err := DiscoverSkills(destination)
	if err != nil {
		t.Fatal(err)
	}
	skill, err := catalog.Load("release-notes")
	if err != nil || skill.Description != "Draft concise release notes." {
		t.Fatalf("imported skill = %#v, %v", skill, err)
	}
	if got := len(result.Failures); got != 1 || result.Failures[0].Name != "broken" {
		t.Fatalf("failures = %#v, want broken fixture failure", result.Failures)
	}
	for _, file := range []string{skillFilename, filepath.Join("references", "style.txt"), filepath.Join("scripts", "prepare.sh")} {
		if _, err := os.Stat(filepath.Join(destination, "release-notes", file)); err != nil {
			t.Fatalf("imported fixture file %q: %v", file, err)
		}
	}

	result, err = importSkillsFromDir("codex", source, destination)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := strings.Join(result.Existing, ","), "release-notes"; got != want {
		t.Fatalf("existing = %q, want %q", got, want)
	}
	if len(result.Imported) != 0 {
		t.Fatalf("repeated import copied skills: %#v", result.Imported)
	}
}

func TestImportSkillsIgnoresHiddenEntries(t *testing.T) {
	source := t.TempDir()
	destination := t.TempDir()
	writeImportFixtureSkill(t, source)
	writeCatalogSkill(t, filepath.Join(source, ".system"), "skill-creator", "bundled with Codex")
	writeCatalogSkill(t, source, ".hidden", "---\nname: hidden\ndescription: Not a skill.\n---\nbody")
	writeCatalogSkill(t, source, "Bad_Name", "---\nname: bad-name\ndescription: Invalid directory.\n---\nbody")
	if err := os.Symlink(filepath.Join(source, ".system"), filepath.Join(source, ".linked")); err != nil {
		t.Logf("symlink not supported: %v", err)
	}

	for _, want := range []struct{ imported, existing string }{
		{imported: "release-notes"},
		{existing: "release-notes"},
	} {
		result, err := importSkillsFromDir("codex", source, destination)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(result.Imported, ","); got != want.imported {
			t.Errorf("imported = %q, want %q", got, want.imported)
		}
		if got := strings.Join(result.Existing, ","); got != want.existing {
			t.Errorf("existing = %q, want %q", got, want.existing)
		}
		if len(result.Failures) != 1 || result.Failures[0].Name != "Bad_Name" {
			t.Errorf("failures = %v, want only Bad_Name", result.Failures)
		}
	}

	entries, err := os.ReadDir(destination)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "release-notes" {
		t.Errorf("destination = %v, want only release-notes", entries)
	}
}

func TestImportSkillsLeavesConflictsAndUnsafeSourcesUntouched(t *testing.T) {
	source := t.TempDir()
	destination := t.TempDir()
	writeCatalogSkill(t, source, "release-notes", "source instructions")
	writeCatalogSkill(t, destination, "release-notes", "existing instructions")
	writeCatalogSkill(t, source, "nested-link", "safe manifest")
	if err := os.Symlink(filepath.Join(source, "release-notes", skillFilename), filepath.Join(source, "nested-link", "reference")); err != nil {
		t.Skipf("symlink not supported: %v", err)
	}
	if err := os.Symlink(filepath.Join(source, "release-notes"), filepath.Join(source, "linked-skill")); err != nil {
		t.Skipf("symlink not supported: %v", err)
	}

	result, err := importSkillsFromDir("codex", source, destination)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Imported) != 0 || len(result.Existing) != 0 {
		t.Fatalf("unexpected successful import: %#v", result)
	}
	if got, err := os.ReadFile(filepath.Join(destination, "release-notes", skillFilename)); err != nil || !strings.Contains(string(got), "existing instructions") {
		t.Fatalf("conflicting destination changed: %q, %v", got, err)
	}
	failed := make(map[string]bool)
	for _, failure := range result.Failures {
		failed[failure.Name] = true
	}
	for _, name := range []string{"release-notes", "nested-link", "linked-skill"} {
		if !failed[name] {
			t.Fatalf("missing failure for %q: %#v", name, result.Failures)
		}
	}
}

func TestImportSkillsRejectsSymlinkedRoot(t *testing.T) {
	root := t.TempDir()
	source := filepath.Join(t.TempDir(), "codex-skills")
	if err := os.Symlink(root, source); err != nil {
		t.Skipf("symlink not supported: %v", err)
	}
	result, err := importSkillsFromDir("codex", source, t.TempDir())
	if err == nil || !strings.Contains(err.Error(), "symlinks are not supported") {
		t.Fatalf("symlinked root error = %v", err)
	}
	if len(result.Imported) != 0 || len(result.Existing) != 0 || len(result.Failures) != 0 {
		t.Fatalf("symlinked root result = %#v", result)
	}
}

func TestImportSkillsMissingRootAndConfiguredRoots(t *testing.T) {
	result, err := importSkillsFromDir("codex", filepath.Join(t.TempDir(), "missing"), t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Imported) != 0 || len(result.Existing) != 0 || len(result.Failures) != 0 {
		t.Fatalf("missing root result = %#v", result)
	}

	destination := t.TempDir()
	rootBase := t.TempDir()
	roots := map[string]string{
		"codex":  filepath.Join(rootBase, "codex"),
		"claude": filepath.Join(rootBase, "claude"),
	}
	for _, test := range []struct {
		source string
		root   string
		name   string
	}{
		{source: "codex", root: roots["codex"], name: "from-codex"},
		{source: "claude", root: roots["claude"], name: "from-claude"},
	} {
		t.Run(test.source, func(t *testing.T) {
			writeCatalogSkill(t, test.root, test.name, "from "+test.source)
			result, err = importSkillsFromRoots(test.source, roots, destination)
			if err != nil {
				t.Fatal(err)
			}
			if result.SourceDir != test.root {
				t.Fatalf("source dir = %q, want %q", result.SourceDir, test.root)
			}
			if _, err := os.Stat(filepath.Join(destination, test.name, skillFilename)); err != nil {
				t.Fatalf("conventional source was not imported: %v", err)
			}
		})
	}
	if _, err := importSkillsFromRoots("unknown", roots, destination); err == nil || !strings.Contains(err.Error(), "unknown skill source") {
		t.Fatalf("unknown source error = %v", err)
	}
}

func TestConventionalSkillImportRoots(t *testing.T) {
	home := t.TempDir()
	roots := conventionalSkillImportRoots(home)
	for source, want := range map[string]string{
		"codex":  filepath.Join(home, ".codex", "skills"),
		"claude": filepath.Join(home, ".claude", "skills"),
	} {
		if got := roots[source]; got != want {
			t.Fatalf("%s root = %q, want %q", source, got, want)
		}
	}
}

func TestImportSkillsRejectsUnreadableManifest(t *testing.T) {
	source := t.TempDir()
	writeCatalogSkill(t, source, "private", "do not read")
	manifest := filepath.Join(source, "private", skillFilename)
	if err := os.Chmod(manifest, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(manifest, 0o644) })
	if _, err := os.ReadFile(manifest); err == nil {
		t.Skip("test user can read a mode-000 file")
	}
	result, err := importSkillsFromDir("codex", source, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Failures) != 1 || result.Failures[0].Name != "private" {
		t.Fatalf("failures = %#v", result.Failures)
	}
}
