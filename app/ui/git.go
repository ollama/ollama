//go:build windows || darwin

package ui

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// A chat in a Git repository shows what's changed in its folder since the
// last commit, whatever changed it: the agent's edits, its commands, or the
// person.

// maxListed is how many of a folder's changed files show.
const maxListed = 300

var gitPath = sync.OnceValue(func() string {
	path, err := exec.LookPath("git")
	if err != nil {
		return ""
	}
	if path == "/usr/bin/git" {
		// On a Mac without the developer tools, it asks to install them.
		out, err := exec.Command("/usr/bin/xcode-select", "-p").Output()
		if err != nil || !isFile(filepath.Join(strings.TrimSpace(string(out)), "usr", "bin", "git")) {
			return ""
		}
	}
	return path
})

func isFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode().IsRegular()
}

// repoOf is the top folder of the Git repository a folder is in, or "" if
// it isn't in one. It reads no more than where .git is.
func repoOf(dir string) string {
	if !filepath.IsAbs(dir) {
		return ""
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, ".git")); err == nil {
			return dir
		}
		up := filepath.Dir(dir)
		if up == dir {
			return ""
		}
		dir = up
	}
}

// inRepo says a folder is in a repository that git, which is here, can
// read.
func inRepo(dir string) bool { return repoOf(dir) != "" && gitPath() != "" }

// A repository's own settings can name programs for git to run, even to say
// what's changed: to watch its files, to filter them, to check who signed a
// commit, or to fetch what's missing. One that came from somebody else would
// run theirs, and nobody has asked for that. So when git runs without the
// person having said so, gitEnv and gitSettings turn those off, and it's told
// which files are the repository's, as that's a setting too. The person's own
// settings, outside the repository, stay.

var gitEnv = []string{"GIT_TERMINAL_PROMPT=0", "GIT_OPTIONAL_LOCKS=0", "GIT_NO_LAZY_FETCH=1", "GIT_ALLOW_PROTOCOL=none"}

// gitSettings are the settings to run git with in a folder.
func gitSettings(ctx context.Context, dir string) ([]string, error) {
	settings := []string{
		"core.fsmonitor=false", "core.hooksPath=" + os.DevNull, "safe.bareRepository=explicit",
		"log.showSignature=false",
	}
	// The rest go by names the repository chose, so it's asked for them.
	cmd := exec.CommandContext(ctx, gitPath(), "-C", dir, "config", "--show-scope", "--null", "--name-only", "--get-regexp", `^(filter|gpg)\.`)
	cmd.Env = append(os.Environ(), gitEnv...)
	quiet(cmd)
	var out, said bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &said
	// It fails, saying nothing, when there are none.
	if err := cmd.Run(); err != nil && (said.Len() > 0 || ctx.Err() != nil) {
		return nil, cmp.Or(ctx.Err(), errors.New(strings.TrimSpace(said.String())))
	}
	fields := strings.Split(out.String(), "\x00")
	for i := 0; i+1 < len(fields); i += 2 {
		scope, key := fields[i], fields[i+1]
		if scope != "local" && scope != "worktree" {
			continue
		}
		at := strings.LastIndexByte(key, '.')
		switch name := key[:at]; {
		case strings.HasPrefix(key, "filter."):
			// One with neither leaves files as they are.
			settings = append(settings, name+".process=", name+".clean=", name+".smudge=", name+".required=false")
		case key[at+1:] == "program", key[at+1:] == "defaultkeycommand":
			settings = append(settings, key+"=false")
		}
	}
	return settings, nil
}

// git runs git in a folder, and returns what it printed. Its error is
// what git said went wrong.
func git(ctx context.Context, dir string, args ...string) (string, error) {
	settings, err := gitSettings(ctx, dir)
	if err != nil {
		return "", err
	}
	all := []string{"-C", dir}
	if repo := repoOf(dir); repo != "" && args[0] != "worktree" {
		all = append(all, "--work-tree="+repo)
	}
	for _, s := range append(settings, "core.quotepath=off", "color.ui=false", "core.bigFileThreshold=1m") {
		all = append(all, "-c", s)
	}
	cmd := exec.CommandContext(ctx, gitPath(), append(all, args...)...)
	cmd.Env = append(os.Environ(), gitEnv...)
	quiet(cmd)
	var out, said bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &said
	if err := cmd.Run(); err != nil {
		if msg := strings.TrimSpace(said.String()); msg != "" {
			return out.String(), errors.New(msg)
		}
		return out.String(), err
	}
	return out.String(), nil
}

// uncommitted are the files in a folder that changed since the last commit,
// or in a chat's worktree, since it left the branch it was made from,
// and how many there are, which may be more than are listed. With patches,
// each comes with its diff. Files Git ignores aren't there.
func uncommitted(ctx context.Context, folder string, patches bool) ([]Changed, int, error) {
	base := "HEAD"
	if _, err := git(ctx, folder, "rev-parse", "--verify", "--quiet", "HEAD"); err != nil {
		// A repository with no commits yet is compared with nothing.
		empty, err := git(ctx, folder, "hash-object", "-t", "tree", "--stdin")
		if err != nil {
			return nil, 0, err
		}
		base = strings.TrimSpace(empty)
	}
	if _, from := madeFrom(folder); from != "" {
		if head, err := git(ctx, from, "rev-parse", "HEAD"); err == nil {
			if left, err := git(ctx, folder, "merge-base", "HEAD", strings.TrimSpace(head)); err == nil {
				base = strings.TrimSpace(left)
			}
		}
	}
	cmd := []string{"diff", base, "--relative", "--no-color", "--no-renames", "--no-ext-diff", "--no-textconv", "--submodule=short", "--ignore-submodules=dirty"}
	stat, err := git(ctx, folder, append(cmd, "--numstat", "-z", "--")...)
	if err != nil {
		return nil, 0, err
	}
	var files []Changed
	for entry := range strings.SplitSeq(stat, "\x00") {
		added, rest, _ := strings.Cut(entry, "\t")
		removed, path, ok := strings.Cut(rest, "\t")
		if !ok || path == "" {
			continue
		}
		f := Changed{Path: path}
		f.Added, _ = strconv.Atoi(added)
		f.Removed, _ = strconv.Atoi(removed)
		files = append(files, f)
	}
	if patches && len(files) > 0 {
		out, err := git(ctx, folder, append(cmd, "-U3", "--")...)
		if err != nil {
			return nil, 0, err
		}
		// The diff has the files in the same order, but one that became a link,
		// or was one, is there twice: deleted, then new.
		i, last := -1, ""
		for _, p := range strings.Split("\n"+out, "\ndiff --git ")[1:] {
			name, _, _ := strings.Cut(p, "\n")
			state, patch := hunks(p)
			if name != last {
				i, last = i+1, name
			} else if state = ""; strings.HasPrefix(files[i].Patch, "@@") && strings.HasPrefix(patch, "@@") {
				patch = files[i].Patch + "\n" + patch
			}
			if i == len(files) {
				break
			}
			files[i].State, files[i].Patch = state, patch
		}
	}
	others, err := git(ctx, folder, "ls-files", "--others", "--exclude-standard", "-z")
	if err != nil {
		return nil, 0, err
	}
	total := len(files)
	for path := range strings.SplitSeq(others, "\x00") {
		if path == "" {
			continue
		}
		if total++; !patches || len(files) >= maxListed {
			continue
		}
		f := Changed{Path: path, State: "new", Patch: "This file is too big, or isn't text."}
		if after, err := readInFolder(folder, filepath.FromSlash(path)); err == nil {
			f.Patch, f.Added, _ = diff(nil, after)
		}
		files = append(files, f)
	}
	return files[:min(len(files), maxListed)], total, nil
}

// readInFolder reads a regular file under folder up to maxRead bytes, or
// returns nil if it isn't there.
func readInFolder(folder, path string) ([]byte, error) {
	root, err := os.OpenRoot(folder)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	file, err := root.Open(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > maxRead {
		return nil, fmt.Errorf("%s is too big, or isn't a file", path)
	}
	b, err := io.ReadAll(io.LimitReader(file, maxRead+1))
	if err != nil {
		return nil, err
	}
	if len(b) > maxRead {
		return nil, fmt.Errorf("%s is too big, or isn't a file", path)
	}
	return b, nil
}

// hunks are a file's lines in a diff from git, without its header, and
// whether git says it's new or deleted.
func hunks(p string) (state, patch string) {
	head, body, ok := strings.Cut(p, "\n@@")
	switch {
	case strings.Contains(head, "\nnew file mode"):
		state = "new"
	case strings.Contains(head, "\ndeleted file mode"):
		state = "deleted"
	}
	if !ok {
		if strings.Contains(head, "\nBinary files ") {
			return state, "This file is too big, or isn't text."
		}
		return state, "Only its permissions changed."
	}
	return state, "@@" + body
}

// The methods below are the page's operations on a chat's repository.

// look sees which branch a chat's folder is on, and counts the files
// changed there since the last commit, a moment after it's asked, away from
// the lock, and tells the page if that's different. The lock is held.
func (cs *chats) look(v *view) {
	if v.looking {
		return
	}
	v.looking = true
	time.AfterFunc(300*time.Millisecond, func() {
		cs.mu.Lock()
		v.looking = false
		folder := cmp.Or(v.info.Folder, ownFolder())
		cs.mu.Unlock()
		repo, n := inRepo(folder), 0
		if repo {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			_, total, err := uncommitted(ctx, folder, false)
			repo, n = err == nil, total
		}
		on, gone := branch(folder), folder != ownFolder() && !isFolder(folder)
		cs.mu.Lock()
		defer cs.mu.Unlock()
		if cs.views[v.info.ID] != v {
			return
		}
		if v.gone != gone {
			v.gone = gone
			cs.changed(v)
		}
		cs.counted(v, repo, n, on)
	})
}

// counted notes how many files changed in a chat's repository, and the
// branch it's on. The lock is held.
func (cs *chats) counted(v *view, repo bool, n int, on string) {
	if v.repo == repo && v.uncommitted == n && v.branch == on {
		return
	}
	v.repo, v.uncommitted, v.branch = repo, n, on
	if cs.views[v.info.ID] == v {
		cs.changed(v)
	}
}

// lookAt has a chat look at its repository again, as something other than
// the chat may have changed it.
func (cs *chats) lookAt(id string) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v := cs.views[id]; v != nil {
		cs.look(v)
	}
}
