//go:build windows || darwin

package ui

import (
	"bytes"
	"cmp"
	"context"
	"errors"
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

// git runs git in a folder, and returns what it printed. Its error is
// what git said went wrong.
func git(ctx context.Context, dir string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, gitPath(), append([]string{
		"-C", dir, "-c", "core.quotepath=off", "-c", "color.ui=false", "-c", "core.bigFileThreshold=1m",
	}, args...)...)
	cmd.Env = append(os.Environ(), "GIT_TERMINAL_PROMPT=0", "GIT_OPTIONAL_LOCKS=0")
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
	cmd := []string{"diff", base, "--relative", "--no-renames", "--no-ext-diff", "--no-textconv"}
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
		// The diff has the files in the same order.
		for i, p := range strings.Split(out, "\ndiff --git ") {
			if i < len(files) {
				files[i].State, files[i].Patch = hunks(p)
			}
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
		c := &change{folder: folder, path: filepath.FromSlash(path)}
		if c.read(&c.after) == nil {
			f.Patch, f.Added, _ = diff(path, nil, c.after)
		}
		files = append(files, f)
	}
	return files[:min(len(files), maxListed)], total, nil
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
