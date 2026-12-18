//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// A new chat in a Git repository can work in a worktree of its own: a copy of
// the last commit on a new branch, so what it does leaves the person's folder,
// and other chats', alone. It's made with the chat's first message. Once no
// chat has it, it goes when the app next starts, unless there's something in
// it that isn't committed; a branch with commits of its own always stays.

// branchPrefix begins the branches of chats' worktrees.
const branchPrefix = "ollama/"

// worktrees is where chats' worktrees are. Each has a file by it, with the
// same name and .json, that says which folder it was made from.
func worktrees() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".ollama", "worktrees")
}

type origin struct {
	Folder string `json:"folder"`
}

// madeFrom is the top of the chats' worktree a folder is in, and the folder
// that was made from, or "" if it isn't in one.
func madeFrom(folder string) (top, from string) {
	rel, err := filepath.Rel(worktrees(), folder)
	if err != nil || rel == "." || !filepath.IsLocal(rel) {
		return "", ""
	}
	name, _, _ := strings.Cut(rel, string(filepath.Separator))
	top = filepath.Join(worktrees(), name)
	var o origin
	if data, err := os.ReadFile(top + ".json"); err != nil || json.Unmarshal(data, &o) != nil {
		return "", ""
	}
	return top, o.Folder
}

// newWorktree makes a worktree of the repository a folder is in, named for
// what it's for, and returns the same folder in it.
func newWorktree(ctx context.Context, folder, title string) (string, error) {
	repo := repoOf(folder)
	if repo == "" || gitPath() == "" {
		return "", errors.New("this folder isn't in a Git repository")
	}
	if _, err := git(ctx, repo, "rev-parse", "--verify", "--quiet", "HEAD"); err != nil {
		return "", errors.New("a worktree is a copy of the last commit, and this repository has none yet")
	}
	if err := os.MkdirAll(worktrees(), 0o755); err != nil {
		return "", err
	}
	var top, branch string
	for n := 1; ; n++ {
		name := slug(title)
		if n > 1 {
			name = fmt.Sprintf("%s-%d", name, n)
		}
		top, branch = filepath.Join(worktrees(), filepath.Base(repo)+"-"+name), branchPrefix+name
		_, taken := os.Lstat(top)
		_, unknown := git(ctx, repo, "show-ref", "--verify", "--quiet", "refs/heads/"+branch)
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		if taken != nil && unknown != nil {
			break
		}
	}
	data, err := json.Marshal(origin{Folder: folder})
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(top+".json", data, 0o644); err != nil {
		return "", err
	}
	if _, err := git(ctx, repo, "worktree", "add", "--quiet", "-b", branch, top, "HEAD"); err != nil {
		// What there is of it goes: neither it nor its branch was there before.
		ctx := context.WithoutCancel(ctx)
		os.RemoveAll(top)
		os.Remove(top + ".json")
		git(ctx, repo, "worktree", "prune")
		git(ctx, repo, "branch", "--quiet", "-D", branch)
		return "", err
	}
	if rel, err := filepath.Rel(repo, folder); err == nil && isFolder(filepath.Join(top, rel)) {
		return filepath.Join(top, rel), nil
	}
	return top, nil
}

// slug is a title's first few words, for the name of a branch.
func slug(title string) string {
	words := strings.FieldsFunc(strings.ToLower(title), func(r rune) bool { return (r < 'a' || r > 'z') && (r < '0' || r > '9') })
	s := strings.Join(words[:min(len(words), 5)], "-")
	return cmp.Or(strings.TrimRight(s[:min(len(s), 40)], "-"), "chat")
}

// sweep removes the worktrees no chat has anymore. Git keeps one with
// anything uncommitted in it, and a branch whose commits are nowhere else.
func sweep(ctx context.Context, folders func() ([]string, error)) {
	// The worktrees come first: one made meanwhile has a chat that's not in
	// folders yet.
	made, _ := filepath.Glob(filepath.Join(worktrees(), "*.json"))
	if len(made) == 0 || gitPath() == "" {
		return
	}
	used, err := folders()
	if err != nil {
		return
	}
	for _, file := range made {
		top, from := madeFrom(strings.TrimSuffix(file, ".json"))
		if from == "" || slices.ContainsFunc(used, func(f string) bool { t, _ := madeFrom(f); return t == top }) {
			continue
		}
		repo, on := repoOf(from), branch(top)
		if repo == "" {
			continue
		}
		if isFolder(top) {
			if _, err := git(ctx, repo, "worktree", "remove", top); err != nil {
				slog.Debug("kept a worktree", "path", top, "error", err)
				continue
			}
		}
		git(ctx, repo, "worktree", "prune")
		if strings.HasPrefix(on, branchPrefix) {
			git(ctx, repo, "branch", "--quiet", "-d", on)
		}
		os.Remove(file)
	}
}

// setWorktree has a new chat work in a worktree of its own, or not.
func (cs *chats) setWorktree(id string, on bool) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return fmt.Errorf("no chat %q", id)
	}
	if len(v.blocks) > 0 {
		return errors.New("the chat has already begun")
	}
	if on && !inRepo(v.info.Folder) {
		return errors.New("this folder isn't in a Git repository")
	}
	v.worktree = on
	cs.changed(v)
	return nil
}

// branchOff makes the worktree a chat that's beginning is to work in, if it
// is, and returns the chat there.
func (cs *chats) branchOff(ctx context.Context, v *view, t *turn, c chat) (chat, error) {
	cs.mu.Lock()
	if !v.worktree {
		cs.mu.Unlock()
		return c, nil
	}
	v.note = "Making a worktree"
	cs.changed(v)
	cs.mu.Unlock()
	folder, err := newWorktree(ctx, c.Folder, c.Title)
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v.note = ""
	if err == nil {
		v.worktree, v.from = false, c.Folder
		v.info.Folder, c.Folder = folder, folder
		cs.look(v)
		cs.dirty(v)
	}
	if v.turn == t {
		cs.changed(v)
	}
	return c, err
}

// aboutWorktree tells the model its folder is a worktree.
func aboutWorktree(folder string) string {
	_, from := madeFrom(folder)
	if from == "" {
		return ""
	}
	on := branch(folder)
	return fmt.Sprintf("\nThis folder is a Git worktree made for this conversation, on the branch %s. It's a copy of the last commit of the user's own folder, %s, which your work here doesn't change. When the user asks for the work there, commit it here, then run: git -C %q merge %s", on, from, from, on)
}
