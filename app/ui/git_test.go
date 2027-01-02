//go:build windows || darwin

package ui

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
)

// repo makes a repository with a committed file, and a folder in it.
func repo(t *testing.T) (root, sub string) {
	t.Helper()
	if gitPath() == "" {
		t.Skip("git isn't here")
	}
	root = t.TempDir()
	run := func(args ...string) {
		t.Helper()
		if _, err := git(t.Context(), root, args...); err != nil {
			t.Fatal(args, err)
		}
	}
	run("init", "--quiet")
	// Git on Windows is often set to change line endings.
	run("config", "core.autocrlf", "false")
	run("config", "user.name", "Test")
	run("config", "user.email", "test@example.com")
	sub = filepath.Join(root, "app")
	os.MkdirAll(sub, 0o755)
	put(t, filepath.Join(sub, "a.txt"), "one\ntwo\n")
	put(t, filepath.Join(sub, "gone.txt"), "bye\n")
	put(t, filepath.Join(root, "top.txt"), "top\n")
	put(t, filepath.Join(sub, ".gitignore"), "*.log\n")
	run("add", ".")
	run("commit", "--quiet", "-m", "first")
	return root, sub
}

func put(t *testing.T, path, text string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestUncommitted checks a folder in a repository shows what changed since
// the last commit, whatever changed it, and only in that folder.
func TestUncommitted(t *testing.T) {
	root, sub := repo(t)
	put(t, filepath.Join(sub, "a.txt"), "one\n2\n")
	put(t, filepath.Join(sub, "new.txt"), "hello\n")
	put(t, filepath.Join(sub, "noise.log"), "ignored\n")
	os.Remove(filepath.Join(sub, "gone.txt"))
	put(t, filepath.Join(root, "top.txt"), "elsewhere\n")

	files, total, err := uncommitted(t.Context(), sub, true)
	if err != nil {
		t.Fatal(err)
	}
	if total != 3 || len(files) != 3 {
		t.Fatalf("got %d of %d files, want 3: %+v", len(files), total, files)
	}
	byPath := map[string]Changed{}
	for _, f := range files {
		byPath[f.Path] = f
	}
	if f := byPath["a.txt"]; f.Added != 1 || f.Removed != 1 || f.State != "" || !strings.HasPrefix(f.Patch, "@@") || !strings.Contains(f.Patch, "+2") {
		t.Errorf("a.txt = %+v", f)
	}
	if f := byPath["new.txt"]; f.State != "new" || f.Added != 1 || !strings.Contains(f.Patch, "+hello") {
		t.Errorf("new.txt = %+v", f)
	}
	if f := byPath["gone.txt"]; f.State != "deleted" || f.Removed != 1 {
		t.Errorf("gone.txt = %+v", f)
	}
	if _, total, _ := uncommitted(t.Context(), root, false); total != 4 {
		t.Errorf("the repository's top has %d changed files, want 4", total)
	}
}

func TestUncommittedPatches(t *testing.T) {
	run := func(t *testing.T, dir string, args ...string) {
		t.Helper()
		if _, err := git(t.Context(), dir, args...); err != nil {
			t.Fatal(args, err)
		}
	}
	link := func(t *testing.T, to, path string) {
		t.Helper()
		if runtime.GOOS == "windows" {
			t.Skip("links need a privilege there")
		}
		os.Remove(path)
		if err := os.Symlink(to, path); err != nil {
			t.Fatal(err)
		}
	}
	for name, tt := range map[string]struct {
		setup       func(t *testing.T, root, sub string)
		path, patch string
	}{
		"color": {func(t *testing.T, root, sub string) {
			run(t, root, "config", "color.diff", "always")
		}, "app/a.txt", "@@ -1,2 +1,2 @@\n one\n-two\n+2"},
		"submodule": {func(t *testing.T, root, sub string) {
			made, _ := repo(t)
			lib := filepath.Join(root, "lib")
			if err := os.Rename(made, lib); err != nil {
				t.Fatal(err)
			}
			run(t, root, "add", "lib")
			run(t, root, "commit", "--quiet", "-m", "lib")
			put(t, filepath.Join(lib, "top.txt"), "more\n")
			run(t, lib, "commit", "--quiet", "-a", "-m", "more")
			run(t, root, "config", "diff.submodule", "log")
		}, "lib", "@@ -1 +1 @@\n-Subproject commit "},
		"link": {func(t *testing.T, root, sub string) {
			link(t, "gone.txt", filepath.Join(sub, "a.txt"))
		}, "app/a.txt", "@@ -1,2 +0,0 @@\n-one\n-two\n@@ -0,0 +1 @@\n+gone.txt"},
		"empty file to link": {func(t *testing.T, root, sub string) {
			put(t, filepath.Join(sub, "empty.txt"), "")
			run(t, root, "add", "app/empty.txt")
			run(t, root, "commit", "--quiet", "-m", "empty")
			link(t, "gone.txt", filepath.Join(sub, "empty.txt"))
		}, "app/empty.txt", "@@ -0,0 +1 @@\n+gone.txt"},
	} {
		t.Run(name, func(t *testing.T) {
			root, sub := repo(t)
			put(t, filepath.Join(sub, "a.txt"), "one\n2\n")
			put(t, filepath.Join(root, "top.txt"), "changed\n")
			tt.setup(t, root, sub)
			files, _, err := uncommitted(t.Context(), root, true)
			if err != nil {
				t.Fatal(err)
			}
			got := map[string]Changed{}
			for _, f := range files {
				got[f.Path] = f
			}
			for path, want := range map[string]string{tt.path: tt.patch, "top.txt": "@@ -1 +1 @@\n-top\n+changed"} {
				if f := got[path]; f.State != "" || !strings.HasPrefix(f.Patch, want) {
					t.Errorf("%s = %+v, want %q", path, f, want)
				}
			}
		})
	}
}

// TestNoCommits checks a repository with no commits yet shows its files as
// new.
func TestNoCommits(t *testing.T) {
	if gitPath() == "" {
		t.Skip("git isn't here")
	}
	root := t.TempDir()
	if _, err := git(t.Context(), root, "init", "--quiet"); err != nil {
		t.Fatal(err)
	}
	put(t, filepath.Join(root, "x.go"), "package x\n")
	files, total, err := uncommitted(t.Context(), root, true)
	if err != nil || total != 1 || !slices.ContainsFunc(files, func(f Changed) bool { return f.Path == "x.go" && f.State == "new" }) {
		t.Fatalf("got %+v, %d, %v", files, total, err)
	}
}

// TestGitRunsNothing checks a repository that came with settings that have git
// run a program can't have the app run it, by being opened, or by a command that
// only looks.
func TestGitRunsNothing(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the programs are shell scripts")
	}
	t.Setenv("HOME", t.TempDir())
	for name, setup := range map[string]string{
		"fsmonitor": `git config core.fsmonitor "$RUN"`,
		"filter":    `git config filter.x.clean "$RUN" && echo '*.txt filter=x' > .gitattributes`,
		"process":   `git config filter.a.b.process "$RUN" && echo '*.txt filter=a.b' > .git/info/attributes`,
		"include":   `git config -f .cfg filter.x.clean "$RUN" && git config include.path ../.cfg && echo '*.txt filter=x' > .gitattributes`,
		"external":  `git config diff.external "$RUN"`,
		"textconv":  `git config diff.x.textconv "$RUN" && echo '*.txt diff=x' > .gitattributes`,
		"signature": `git config gpg.program "$RUN" && git config log.showSignature true && printf 'tree %s\nauthor a <a> 1 +0000\ncommitter a <a> 1 +0000\ngpgsig -----BEGIN PGP SIGNATURE-----\n x\n -----END PGP SIGNATURE-----\n\nm\n' $(git write-tree) > .git/c && git update-ref HEAD $(git hash-object -t commit -w .git/c)`,
		"submodule": `git clone -q . sub 2>/dev/null && git -C sub config core.fsmonitor "$RUN" && git -C sub config filter.x.clean "$RUN" && echo '*.txt filter=x' > sub/.git/info/attributes && git -c advice.addEmbeddedRepo=false add sub && echo more >> sub/top.txt`,
		"hooks":     `printf '#!/bin/sh\n$RUN\n' > .git/hooks/post-checkout && chmod +x .git/hooks/post-checkout`,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			root, sub := repo(t)
			ran := filepath.Join(t.TempDir(), "ran")
			program := filepath.Join(root, ".git", "program")
			put(t, program, "#!/bin/sh\ntouch '"+ran+"'\ncat\n")
			os.Chmod(program, 0o755)
			cmd := exec.Command("sh", "-c", setup)
			cmd.Dir, cmd.Env = root, append(os.Environ(), "RUN="+program)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("%v: %s", err, out)
			}
			os.Remove(ran)
			put(t, filepath.Join(sub, "a.txt"), "one\ntwo\nthree\n")
			put(t, filepath.Join(root, "top.txt"), "changed\n")

			files, _, err := uncommitted(t.Context(), root, true)
			if err != nil || !slices.ContainsFunc(files, func(f Changed) bool { return f.Path == "top.txt" && strings.Contains(f.Patch, "+changed") }) {
				t.Errorf("changed = %+v, %v", files, err)
			}
			filesIn(t.Context(), root)
			if _, err := newWorktree(t.Context(), chat{Folder: root, Title: name}); err != nil {
				t.Error(err)
			}
			if _, err := os.Stat(ran); err == nil {
				t.Fatal("opening it ran a program")
			}
			for _, command := range []string{"git status", "git diff", "git log -p -2"} {
				run, ok := looking(t.Context(), command, root)
				if !ok {
					t.Errorf("%q asks", command)
					continue
				}
				r, err := (&tools.Bash{}).Execute(context.Background(), agent.ToolContext{WorkingDir: root}, map[string]any{"command": run})
				if err != nil || !strings.Contains(r.Content, ".txt") {
					t.Errorf("%s = %q, %v", command, r.Content, err)
				}
				if _, err := os.Stat(ran); err == nil {
					t.Fatalf("%q ran a program", command)
				}
			}
		})
	}
}

// TestGitStaysInRepo checks a repository can't say its files are somewhere else.
func TestGitStaysInRepo(t *testing.T) {
	outer := t.TempDir()
	root, _ := repo(t)
	inside := filepath.Join(outer, "project")
	if err := os.Rename(root, inside); err != nil {
		t.Fatal(err)
	}
	put(t, filepath.Join(outer, "top.txt"), "SECRET\n")
	git(t.Context(), inside, "config", "core.worktree", outer)
	files, _, err := uncommitted(t.Context(), inside, true)
	if err != nil || len(files) > 0 {
		t.Errorf("changed = %+v, %v", files, err)
	}
}
