//go:build windows || darwin

package ui

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/pmezard/go-difflib/difflib"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/agent/tools"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
)

// Before the agent edits or writes a file, the chat keeps a copy, so the
// person can see what a reply changed and put it back. What commands change
// isn't kept, except in files the agent also edited: in a Git repository,
// Git shows it (git.go).

// said is one of the person's messages: what the model saw before it, so
// the chat can go back to it, and the files changed since, up to the next.
type said struct {
	block string
	// before is nil and known false in a chat from history, where the
	// blocks say what there is to say.
	before        []api.Message
	known, whited bool
	changes       []*change
}

// change is a file a reply changed. before or after is nil if the file
// wasn't there.
type change struct {
	folder, path  string
	before, after []byte
	mode          fs.FileMode
	undone        bool

	patch          string
	added, removed int
}

// maxKept is the biggest file kept, and maxDiff the biggest one compared.
const (
	maxKept = 4 << 20
	maxDiff = 1 << 20
)

// Changed is a file a reply changed, as the page shows it.
type Changed struct {
	Path    string `json:"path"`
	Added   int    `json:"added"`
	Removed int    `json:"removed"`
	// State is new, deleted, or empty for a file that was there before and
	// still is.
	State string `json:"state,omitempty"`
	Patch string `json:"patch,omitempty"`
}

// Changes are the files a reply changed. Undone says they were put back.
// Repo says they're what changed in a Git repository since the last
// commit.
type Changes struct {
	Files  []Changed `json:"files"`
	Undone bool      `json:"undone,omitempty"`
	Repo   bool      `json:"repo,omitempty"`
}

// PutBack says how putting files back went: how many were, and the ones
// left alone as they've changed since.
type PutBack struct {
	Files   int      `json:"files"`
	Skipped []string `json:"skipped,omitempty"`
}

// keeper keeps files before a turn's edits.
type keeper struct {
	cs *chats
	v  *view
	t  *turn
}

type editTool struct {
	tools.Edit
	keeper
}

func (e *editTool) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	return e.keep(tc, args, func() (agent.ToolResult, error) { return e.Edit.Execute(ctx, tc, args) })
}

type writeTool struct {
	tools.Write
	keeper
}

func (w *writeTool) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	return w.keep(tc, args, func() (agent.ToolResult, error) { return w.Write.Execute(ctx, tc, args) })
}

// ApprovalScopeIn has always allowing an edit allow the chat's edits to
// every file in its folder, but Git's own files and secrets, which each ask
// on their own.
func (e *editTool) ApprovalScopeIn(args map[string]any, folder string) string {
	return editScope(e.Edit.ApprovalScopeIn(args, folder), args, folder)
}

func (w *writeTool) ApprovalScopeIn(args map[string]any, folder string) string {
	return editScope(w.Write.ApprovalScopeIn(args, folder), args, folder)
}

// editsScope begins the scope of every edit in a folder.
const editsScope = "edits\x00"

func editScope(scope string, args map[string]any, folder string) string {
	path, _ := args["path"].(string)
	path = filepath.Clean(strings.TrimSpace(path))
	if scope == "" || !filepath.IsLocal(path) || private(path) {
		return scope
	}
	// A link can lead to them by another name.
	root := leadsTo(folder)
	if rel, err := filepath.Rel(root, leadsTo(filepath.Join(folder, path))); err != nil || !filepath.IsLocal(rel) || private(rel) {
		return scope
	}
	return editsScope + folder
}

// leadsTo is where a path leads, past any links in it, though what's at its
// end may not be there yet.
func leadsTo(path string) string {
	for at, rest := filepath.Clean(path), ""; ; {
		if real, err := filepath.EvalSymlinks(at); err == nil {
			return filepath.Join(real, rest)
		}
		up := filepath.Dir(at)
		if up == at {
			return path
		}
		at, rest = up, filepath.Join(filepath.Base(at), rest)
	}
}

var (
	privateNames = []string{
		".env", ".env.*", ".envrc", ".netrc", ".npmrc", ".pypirc", ".git-credentials", "*.pem", "*.key", "*.p12",
		"*.pfx", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "credentials", "credentials.*", "*.kdbx",
	}
	privateFolders = []string{".git", ".ssh", ".aws", ".gnupg", ".kube", ".docker"}
)

// private says a path is in Git's own files, or is a secret.
func private(path string) bool {
	parts := strings.Split(strings.ToLower(filepath.ToSlash(path)), "/")
	for _, part := range parts {
		if slices.Contains(privateFolders, part) {
			return true
		}
	}
	for _, pattern := range privateNames {
		if ok, _ := filepath.Match(pattern, parts[len(parts)-1]); ok {
			return true
		}
	}
	return false
}

// keep runs a call that changes a file, and keeps the file as it was.
func (k keeper) keep(tc agent.ToolContext, args map[string]any, run func() (agent.ToolResult, error)) (agent.ToolResult, error) {
	path, _ := args["path"].(string)
	c := &change{folder: tc.WorkingDir, path: filepath.Clean(strings.TrimSpace(path))}
	err := c.read(&c.before)
	result, ran := run()
	if err != nil {
		slog.Debug("couldn't keep a file", "path", c.path, "error", err)
		return result, ran
	}
	if ran != nil || c.read(&c.after) != nil {
		return result, ran
	}
	k.cs.mu.Lock()
	defer k.cs.mu.Unlock()
	if k.v.turn == k.t && len(k.v.said) > 0 {
		s := k.v.said[len(k.v.said)-1]
		if i := slices.IndexFunc(s.changes, func(o *change) bool { return o.folder == c.folder && o.path == c.path }); i >= 0 {
			s.changes[i].after = c.after
		} else {
			s.changes = append(s.changes, c)
		}
		k.v.unsaved = true
		k.cs.changed(k.v)
	}
	return result, ran
}

// read reads the change's file into data, or nil if there isn't one. Like
// the agent's tools, it stays in the folder.
func (c *change) read(data *[]byte) error {
	root, err := os.OpenRoot(c.folder)
	if err != nil {
		return err
	}
	defer root.Close()
	info, err := root.Stat(c.path)
	if errors.Is(err, fs.ErrNotExist) {
		*data = nil
		return nil
	}
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() > maxKept {
		return fmt.Errorf("%s can't be kept", c.path)
	}
	if c.mode == 0 {
		c.mode = info.Mode().Perm()
	}
	b, err := root.ReadFile(c.path)
	if err != nil {
		return err
	}
	*data = append([]byte{}, b...)
	return nil
}

// put has the change's file go from one state to another. It reports false
// if the file isn't as it was in the first.
func (c *change) put(from, to []byte) (bool, error) {
	var now []byte
	if err := c.read(&now); err != nil || !same(now, from) {
		return false, nil
	}
	root, err := os.OpenRoot(c.folder)
	if err != nil {
		return false, err
	}
	defer root.Close()
	if to == nil {
		return true, root.Remove(c.path)
	}
	if from == nil {
		if err := root.MkdirAll(filepath.Dir(c.path), 0o755); err != nil {
			return false, err
		}
	}
	return true, root.WriteFile(c.path, to, cmp.Or(c.mode, 0o600))
}

func same(a, b []byte) bool { return (a == nil) == (b == nil) && bytes.Equal(a, b) }

// putBack puts files back as they were before their changes, the last one
// first, or, with redo, as they were after. It returns the changes it
// undid or redid.
func putBack(changes []*change, redo bool) ([]*change, PutBack) {
	var out []*change
	done, skipped := map[string]bool{}, map[string]bool{}
	for i := range changes {
		c := changes[i]
		if !redo {
			c = changes[len(changes)-1-i]
		}
		if c.undone != redo {
			continue
		}
		from, to := c.after, c.before
		if redo {
			from, to = to, from
		}
		name := filepath.Join(c.folder, c.path)
		if ok, err := c.put(from, to); err != nil || !ok {
			slog.Debug("left a file alone", "path", name, "error", err)
			skipped[name] = true
			continue
		}
		c.undone = !redo
		out = append(out, c)
		done[name] = true
	}
	r := PutBack{Files: len(done)}
	for _, c := range changes {
		if name := filepath.Join(c.folder, c.path); skipped[name] {
			r.Skipped = append(r.Skipped, c.path)
			delete(skipped, name)
		}
	}
	return out, r
}

// settle notes how a reply left the files it changed, which commands may
// have changed after it, and forgets those that are as they were.
func (s *said) settle() {
	s.changes = slices.DeleteFunc(s.changes, func(c *change) bool {
		if c.undone {
			return false
		}
		if err := c.read(&c.after); err != nil {
			slog.Debug("couldn't read a changed file", "path", c.path, "error", err)
		}
		c.patch = ""
		return same(c.before, c.after)
	})
}

// shown is the change as the page shows it, without its patch.
func (c *change) shown() Changed {
	if c.patch == "" {
		c.patch, c.added, c.removed = diff(c.path, c.before, c.after)
	}
	f := Changed{Path: filepath.ToSlash(c.path), Added: c.added, Removed: c.removed}
	switch {
	case c.before == nil:
		f.State = "new"
	case c.after == nil:
		f.State = "deleted"
	}
	return f
}

// shown is what a reply changed, or nil if it changed nothing.
func (s *said) shown() *Changes {
	if len(s.changes) == 0 {
		return nil
	}
	cs := &Changes{Undone: true}
	for _, c := range s.changes {
		cs.Files = append(cs.Files, c.shown())
		cs.Undone = cs.Undone && c.undone
	}
	return cs
}

// diff is a file's unified diff, and how many lines it adds and removes.
func diff(path string, before, after []byte) (patch string, added, removed int) {
	path = filepath.ToSlash(path)
	if len(before) > maxDiff || len(after) > maxDiff || bytes.IndexByte(before, 0) >= 0 || bytes.IndexByte(after, 0) >= 0 {
		return "This file is too big, or isn't text.", 0, 0
	}
	lines := func(b []byte) []string {
		if len(b) == 0 {
			return nil
		}
		l := strings.SplitAfter(string(b), "\n")
		if last := len(l) - 1; l[last] == "" {
			return l[:last]
		}
		l[len(l)-1] += "\n"
		return l
	}
	a, b := lines(before), lines(after)
	patch, err := difflib.GetUnifiedDiffString(difflib.UnifiedDiff{A: a, B: b, FromFile: "a/" + path, ToFile: "b/" + path, Context: 3})
	if err != nil {
		return "", 0, 0
	}
	for i, line := range strings.Split(patch, "\n") {
		switch {
		case i < 2:
		case strings.HasPrefix(line, "+"):
			added++
		case strings.HasPrefix(line, "-"):
			removed++
		}
	}
	return patch, added, removed
}

// The methods below are the page's operations on changes.

var errWorking = errors.New("wait for the reply, or stop it")

// changesIn returns the files changed in a chat, with their diffs: by the
// reply that block ends, or with no block, by every reply together, or in
// a Git repository, since the last commit.
func (cs *chats) changesIn(ctx context.Context, id, block string) (Changes, error) {
	cs.mu.Lock()
	v := cs.views[id]
	if v == nil {
		cs.mu.Unlock()
		return Changes{}, fmt.Errorf("no chat %q", id)
	}
	folder := cmp.Or(v.info.Folder, ownFolder())
	cs.mu.Unlock()
	if block == "" && inRepo(folder) {
		files, total, err := uncommitted(ctx, folder, true)
		if err != nil {
			return Changes{}, err
		}
		cs.mu.Lock()
		cs.counted(v, true, total, branch(folder))
		cs.mu.Unlock()
		return Changes{Files: append([]Changed{}, files...), Repo: true}, nil
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	out := Changes{Files: []Changed{}}
	var list []*change
	if block != "" {
		s := v.saidBy(block)
		if s == nil {
			return out, nil
		}
		list = s.changes
		if shown := s.shown(); shown != nil {
			out.Undone = shown.Undone
		}
	} else {
		list = v.together()
	}
	for _, c := range list {
		f := c.shown()
		f.Patch = c.patch
		out.Files = append(out.Files, f)
	}
	return out, nil
}

// together is every change in a chat that stands, one for each file: how it
// was before the first, and after the last.
func (v *view) together() []*change {
	var list []*change
	for _, s := range v.said {
		for _, c := range s.changes {
			if c.undone {
				continue
			}
			if i := slices.IndexFunc(list, func(o *change) bool { return o.folder == c.folder && o.path == c.path }); i >= 0 {
				list[i].after, list[i].patch = c.after, ""
				continue
			}
			list = append(list, &change{folder: c.folder, path: c.path, before: c.before, after: c.after})
		}
	}
	return slices.DeleteFunc(list, func(c *change) bool { return same(c.before, c.after) })
}

// undo puts back the files that a reply changed, named by its end block,
// or with redo, changes them again. The model hears so with the next
// message.
func (cs *chats) undo(id, block string, redo bool) (PutBack, error) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	v := cs.views[id]
	if v == nil {
		return PutBack{}, fmt.Errorf("no chat %q", id)
	}
	if v.turn != nil {
		return PutBack{}, errWorking
	}
	s := v.saidBy(block)
	if s == nil {
		return PutBack{}, errors.New("that reply changed no files")
	}
	done, r := putBack(s.changes, redo)
	if len(done) == 0 {
		return r, nil
	}
	var names []string
	for _, c := range done {
		names = append(names, filepath.ToSlash(c.path))
	}
	what := "undid your changes to"
	if redo {
		what = "put back your changes to"
	}
	v.news = append(v.news, "The user "+what+" "+strings.Join(names, ", ")+".")
	v.unsaved = true
	if b := v.block(block); b != nil {
		b.Changes = s.shown()
		cs.emit(v, b)
	}
	cs.changed(v)
	return r, nil
}

// since counts the files changed by the replies to a message and after it,
// which going back to it could put back.
func (cs *chats) since(id, block string) int {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if v := cs.views[id]; v != nil {
		if at := slices.IndexFunc(v.said, func(s *said) bool { return s.block == block }); at >= 0 {
			return v.since(at)
		}
	}
	return 0
}

func (v *view) since(at int) int {
	files := map[string]bool{}
	for _, s := range v.said[min(at, len(v.said)):] {
		for _, c := range s.changes {
			if !c.undone {
				files[filepath.Join(c.folder, c.path)] = true
			}
		}
	}
	return len(files)
}

// saidBy finds the message whose reply has a block in it, or nil.
func (v *view) saidBy(block string) *said {
	var found *said
	at := 0
	for _, b := range v.blocks {
		if b.Kind == "user" && at < len(v.said) {
			found = v.said[at]
			at++
		}
		if b.ID == block {
			return found
		}
	}
	return nil
}

// keptChanges is what history keeps of the files a chat changed.
func (v *view) keptChanges() []store.Change {
	list := []store.Change{}
	for i, s := range v.said {
		for _, c := range s.changes {
			list = append(list, store.Change{
				Message: i, Folder: c.folder, Path: c.path, Before: c.before, After: c.after, Mode: uint32(c.mode), Undone: c.undone,
			})
		}
	}
	return list
}

// listen sets up the messages of a chat from history, with the files their
// replies changed.
func (v *view) listen(changes []store.Change) {
	for _, b := range v.blocks {
		if b.Kind == "user" {
			v.said = append(v.said, &said{block: b.ID})
		}
	}
	for _, c := range changes {
		if c.Message < len(v.said) {
			s := v.said[c.Message]
			s.changes = append(s.changes, &change{
				folder: c.Folder, path: c.Path, before: c.Before, after: c.After, mode: fs.FileMode(c.Mode), undone: c.Undone,
			})
		}
	}
	for i := range v.blocks {
		if b := &v.blocks[i]; b.Kind == "end" {
			if s := v.saidBy(b.ID); s != nil {
				b.Changes = s.shown()
			}
		}
	}
}
