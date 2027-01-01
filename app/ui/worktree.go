//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

// A new chat in a Git repository can work in a worktree of its own: a copy of
// the last commit on a new branch, so what it does leaves the person's folder,
// and other chats', alone. It's made with the chat's first message. Only
// deleting that chat can remove it, once the chance to undo has passed.

// branchPrefix begins the branches of chats' worktrees.
const branchPrefix = "ollama/"

// worktrees is where chats' worktrees are. Each has a file by it, with the
// same name and .json, that says which chat made it and from which folder.
func worktrees() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".ollama", "worktrees")
}

type origin struct {
	Folder string `json:"folder"`
	Chat   string `json:"chat"`
}

// madeFrom is the top of the chats' worktree a folder is in, and the folder
// that was made from, or "" if it isn't in one.
func madeFrom(folder string) (top, from string) {
	top, o := worktreeOf(folder)
	return top, o.Folder
}

func worktreeOf(folder string) (string, origin) {
	rel, err := filepath.Rel(worktrees(), folder)
	if err != nil || rel == "." || !filepath.IsLocal(rel) {
		return "", origin{}
	}
	name, _, _ := strings.Cut(rel, string(filepath.Separator))
	top := filepath.Join(worktrees(), name)
	var o origin
	if data, err := os.ReadFile(top + ".json"); err != nil || json.Unmarshal(data, &o) != nil {
		return "", origin{}
	}
	return top, o
}

// worktreesMu is held while git adds or removes a worktree. Git fails if it reads one
// that another git is still writing.
var worktreesMu sync.Mutex

// newWorktree makes a worktree of the repository a folder is in, named for
// what it's for, and returns the same folder in it.
func newWorktree(ctx context.Context, c chat) (string, error) {
	repo, err := branchable(ctx, c.Folder)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(worktrees(), 0o755); err != nil {
		return "", err
	}
	data, err := json.Marshal(origin{Folder: c.Folder, Chat: c.ID})
	if err != nil {
		return "", err
	}
	var top, branch string
	for n := 1; ; n++ {
		name := slug(c.Title)
		if n > 1 {
			name = fmt.Sprintf("%s-%d", name, n)
		}
		top, branch = filepath.Join(worktrees(), filepath.Base(repo)+"-"+name), branchPrefix+name
		// The file by it comes first, and only once: two chats that begin
		// together don't get the same name.
		if err := create(top+".json", data); errors.Is(err, fs.ErrExist) {
			continue
		} else if err != nil {
			return "", err
		}
		_, taken := os.Lstat(top)
		if taken != nil && !errors.Is(taken, fs.ErrNotExist) {
			os.Remove(top + ".json")
			return "", taken
		}
		_, unknown := git(ctx, repo, "show-ref", "--verify", "--quiet", "refs/heads/"+branch)
		if taken != nil && unknown != nil {
			break
		}
		os.Remove(top + ".json")
	}
	if _, err := git(ctx, repo, "branch", "--quiet", "--no-track", branch, "HEAD"); err != nil {
		os.Remove(top + ".json")
		return "", err
	}
	worktreesMu.Lock()
	defer worktreesMu.Unlock()
	if _, err := git(ctx, repo, "worktree", "add", "--quiet", top, branch); err != nil {
		// Leave a failed checkout to Git. Something else may have taken the
		// path since we checked it.
		git(context.WithoutCancel(ctx), repo, "branch", "--quiet", "-d", branch)
		os.Remove(top + ".json")
		return "", err
	}
	if rel, err := filepath.Rel(repo, c.Folder); err == nil && isFolder(filepath.Join(top, rel)) {
		return filepath.Join(top, rel), nil
	}
	return top, nil
}

// branchable is the repository a folder is in, if it can have a worktree.
func branchable(ctx context.Context, folder string) (string, error) {
	repo := repoOf(folder)
	if repo == "" || gitPath() == "" {
		return "", errors.New("this folder isn't in a Git repository")
	}
	if _, err := git(ctx, repo, "rev-parse", "--verify", "--quiet", "HEAD"); err != nil {
		return "", errors.New("this repository has no commits yet")
	}
	return repo, nil
}

// create writes a file that isn't there yet.
func create(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	return errors.Join(err, f.Close())
}

// slug is a title's first few words, for the name of a branch.
func slug(title string) string {
	words := strings.FieldsFunc(strings.ToLower(title), func(r rune) bool { return (r < 'a' || r > 'z') && (r < '0' || r > '9') })
	s := strings.Join(words[:min(len(words), 5)], "-")
	return cmp.Or(strings.TrimRight(s[:min(len(s), 40)], "-"), "chat")
}

// removeWorktree only removes a deleted chat's own clean worktree. Another
// chat may have picked a folder in it, even without sending a message yet.
func (s *Server) removeWorktree(ctx context.Context, v *view) {
	s.chats.mu.Lock()
	c := v.info
	busy := len(v.jobs) > 0
	if v.turn != nil {
		select {
		case <-v.turn.done:
		default:
			busy = true
		}
	}
	s.chats.mu.Unlock()
	top, o := worktreeOf(c.Folder)
	if busy || o.Chat == "" || o.Chat != c.ID || gitPath() == "" {
		return
	}
	if info, err := os.Lstat(top); err != nil || !info.IsDir() {
		return
	}
	if info, err := os.Lstat(filepath.Join(top, ".git")); err != nil || !info.Mode().IsRegular() {
		return
	}
	repo, on := repoOf(o.Folder), branch(top)
	name, ok := strings.CutPrefix(on, branchPrefix)
	if repo == "" || !ok || filepath.Base(top) != filepath.Base(repo)+"-"+name {
		return
	}
	// Git will happily remove ignored files along with the worktree.
	status, err := git(ctx, top, "status", "--porcelain", "--ignored", "--untracked-files=normal", "--ignore-submodules=dirty")
	if err != nil || status != "" || s.worktreeInUse(top) {
		return
	}
	worktreesMu.Lock()
	defer worktreesMu.Unlock()
	if _, err := git(ctx, repo, "worktree", "remove", top); err != nil {
		slog.Debug("kept a worktree", "path", top, "error", err)
		return
	}
	// -d keeps a branch with unmerged commits. Never prune other worktrees.
	git(ctx, repo, "branch", "--quiet", "-d", on)
	os.Remove(top + ".json")
}

func (s *Server) worktreeInUse(top string) bool {
	inside := func(folder string) bool {
		rel, err := filepath.Rel(top, folder)
		return err == nil && filepath.IsLocal(rel)
	}
	kept, err := s.Store.Chats()
	if err != nil {
		return true
	}
	for _, c := range kept {
		if inside(c.Folder) {
			return true
		}
	}
	s.chats.mu.Lock()
	defer s.chats.mu.Unlock()
	for _, v := range s.chats.views {
		if inside(v.info.Folder) {
			return true
		}
	}
	for _, v := range s.chats.deleted {
		if inside(v.info.Folder) {
			return true
		}
	}
	return false
}

// setWorktree has a new chat work in a worktree of its own, or not.
func (cs *chats) setWorktree(ctx context.Context, id string, on bool) error {
	if on {
		c, _ := cs.summary(id)
		if _, err := branchable(ctx, c.Folder); err != nil {
			return err
		}
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return fmt.Errorf("no chat %q", id)
	}
	if len(v.blocks) > 0 {
		return errors.New("the chat has already begun")
	}
	v.worktree = on
	cs.changed(v)
	return nil
}

// branchOff makes the worktree a chat is to work in, once it works in agent
// mode, and returns the chat there.
func (cs *chats) branchOff(ctx context.Context, v *view, t *turn, c chat) (chat, error) {
	cs.mu.Lock()
	if !v.worktree || !t.p.Agent {
		cs.mu.Unlock()
		return c, nil
	}
	v.note = "Making a worktree"
	cs.changed(v)
	cs.mu.Unlock()
	folder, err := newWorktree(ctx, c)
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v.note = ""
	if err == nil {
		v.worktree, v.from = false, c.Folder
		v.info.Folder, c.Folder = folder, folder
		cs.look(v)
		cs.save(v, false)
	}
	if v.turn == t {
		cs.changed(v)
	}
	return c, err
}
