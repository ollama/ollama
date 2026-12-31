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
)

// A reply that edits or writes files ends with what changed in them. What
// commands change isn't there, except in files the agent also edited: in a Git
// repository, Git shows it (git.go).

// change is a file the reply going on changed. before or after is nil if the
// file wasn't there.
type change struct {
	folder, path  string
	before, after []byte
	// For absolute and ../ paths, readFile keeps the agent's resolved target.
	readFile func(int) ([]byte, error)
}

// maxRead is the biggest file read to see how it changed, and maxDiff the biggest
// one compared.
const (
	maxRead = 4 << 20
	maxDiff = 1 << 20
)

// Changed is a file that changed: by a reply, or in a Git repository, since the
// last commit.
type Changed struct {
	// Path is relative to Folder for a reply, or absolute for a file
	// outside the chat's folder.
	Folder  string `json:"folder,omitempty"`
	Path    string `json:"path"`
	Added   int    `json:"added"`
	Removed int    `json:"removed"`
	// State is new, deleted, or empty for a file that was there before and
	// still is.
	State string `json:"state,omitempty"`
	Patch string `json:"patch,omitempty"`
}

// keeper notes the files a turn's edits change.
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
	return e.keep(ctx, tc, args, &e.Edit)
}

type writeTool struct {
	tools.Write
	keeper
}

func (w *writeTool) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	return w.keep(ctx, tc, args, &w.Write)
}

// ApprovalScopeIn has always allowing an edit allow the chat's edits to
// ordinary files in its folder, while secrets and files that affect how
// other programs run each ask on their own.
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
	path = filepath.Clean(path)
	if scope == "" || !filepath.IsLocal(path) || private(path) || tools.ProtectedEdit(path) {
		return scope
	}
	base, err := filepath.Abs(folder)
	if err != nil {
		return scope
	}
	// A link can lead to them by another name.
	root := leadsTo(base)
	target := leadsTo(filepath.Join(base, path))
	if rel, err := filepath.Rel(root, target); err != nil || !filepath.IsLocal(rel) || private(target) || tools.ProtectedEdit(target) {
		return scope
	}
	return editsScope + root
}

// editContext narrows a folder-wide edit grant to the underlying file tool's
// per-target scope if the target still falls under that grant.
func editContext(tc agent.ToolContext, scope string, args map[string]any) agent.ToolContext {
	if strings.HasPrefix(tc.ApprovedScope, editsScope) && editScope(scope, args, tc.WorkingDir) == tc.ApprovedScope {
		tc.ApprovedScope = scope
	}
	return tc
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

// keep runs a call that changes a file, and notes how it was before and after.
func (k keeper) keep(ctx context.Context, tc agent.ToolContext, args map[string]any, tool agent.Tool) (agent.ToolResult, error) {
	path, _ := args["path"].(string)
	c := &change{folder: tc.WorkingDir, path: filepath.Clean(path)}
	var err error
	if !filepath.IsLocal(path) {
		c.path, c.readFile, err = tools.FileForDiff(tc, tool.Name(), path)
		if filepath.IsAbs(c.path) {
			c.folder = ""
		}
	}
	if err == nil {
		err = c.read(&c.before)
	}
	tc = editContext(tc, tool.ApprovalScopeIn(args, tc.WorkingDir), args)
	result, ran := tool.Execute(ctx, tc, args)
	if err != nil {
		slog.Debug("couldn't read a file before a change", "path", path, "error", err)
		return result, ran
	}
	if ran != nil || c.read(&c.after) != nil {
		return result, ran
	}
	k.cs.mu.Lock()
	defer k.cs.mu.Unlock()
	if k.v.turn == k.t {
		if i := slices.IndexFunc(k.v.changes, func(o *change) bool { return o.folder == c.folder && o.path == c.path }); i >= 0 {
			k.v.changes[i].after = c.after
		} else {
			k.v.changes = append(k.v.changes, c)
		}
		k.cs.changed(k.v)
	}
	return result, ran
}

// read reads the change's file into data, or nil if there isn't one.
func (c *change) read(data *[]byte) error {
	if c.readFile != nil {
		b, err := c.readFile(maxRead)
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		*data = b
		return nil
	}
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
	if !info.Mode().IsRegular() || info.Size() > maxRead {
		return fmt.Errorf("%s is too big, or isn't a file", c.path)
	}
	b, err := root.ReadFile(c.path)
	if err != nil {
		return err
	}
	*data = append([]byte{}, b...)
	return nil
}

func same(a, b []byte) bool { return (a == nil) == (b == nil) && bytes.Equal(a, b) }

// settled are the files the reply going on changed, as it leaves them: commands
// may have changed them after it did. Those that are as they were aren't there.
func (v *view) settled() []Changed {
	var files []Changed
	for _, c := range v.changes {
		if err := c.read(&c.after); err != nil {
			slog.Debug("couldn't read a changed file", "path", c.path, "error", err)
		}
		if !same(c.before, c.after) {
			files = append(files, c.shown())
		}
	}
	v.changes = nil
	return files
}

// shown is the change as the page shows it.
func (c *change) shown() Changed {
	f := Changed{Folder: c.folder, Path: filepath.ToSlash(c.path)}
	f.Patch, f.Added, f.Removed = diff(c.before, c.after)
	switch {
	case c.before == nil:
		f.State = "new"
	case c.after == nil:
		f.State = "deleted"
	}
	return f
}

// diff is the lines that differ in a file, as in a unified diff, and how many are
// added and removed.
func diff(before, after []byte) (patch string, added, removed int) {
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
	patch, err := difflib.GetUnifiedDiffString(difflib.UnifiedDiff{A: a, B: b, Context: 3})
	if err != nil {
		return "", 0, 0
	}
	for line := range strings.Lines(patch) {
		switch line[0] {
		case '+':
			added++
		case '-':
			removed++
		}
	}
	return patch, added, removed
}

var errWorking = errors.New("wait for the reply to finish, or stop it")

// changesIn returns the files changed in a chat, with their diffs: by its replies
// so far, or in a Git repository, since the last commit.
func (cs *chats) changesIn(ctx context.Context, id string) ([]Changed, error) {
	cs.mu.Lock()
	v := cs.views[id]
	if v == nil {
		cs.mu.Unlock()
		return nil, fmt.Errorf("no chat %q", id)
	}
	folder := cmp.Or(v.info.Folder, ownFolder())
	cs.mu.Unlock()
	if inRepo(folder) {
		files, total, err := uncommitted(ctx, folder, true)
		if err != nil {
			return nil, err
		}
		cs.mu.Lock()
		cs.counted(v, true, total, branch(folder))
		cs.mu.Unlock()
		return append([]Changed{}, files...), nil
	}
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return v.together(), nil
}

// together are the files a chat's replies changed, each once, with what one reply
// did to it after what those before did.
func (v *view) together() []Changed {
	var each []Changed
	for _, b := range v.blocks {
		each = append(each, b.Changes...)
	}
	for _, c := range v.changes {
		if !same(c.before, c.after) {
			each = append(each, c.shown())
		}
	}
	files := []Changed{}
	for _, f := range each {
		i := slices.IndexFunc(files, func(o Changed) bool { return o.Folder == f.Folder && o.Path == f.Path })
		if i < 0 {
			files = append(files, f)
			continue
		}
		was := &files[i]
		switch {
		case was.State == "new" && f.State == "deleted":
			files = slices.Delete(files, i, i+1)
			continue
		case was.State == "deleted":
			was.State = ""
		case f.State == "deleted":
			was.State = f.State
		}
		was.Added, was.Removed = was.Added+f.Added, was.Removed+f.Removed
		if strings.HasPrefix(was.Patch, "@@") && strings.HasPrefix(f.Patch, "@@") {
			was.Patch += f.Patch
		} else {
			was.Patch = f.Patch
		}
	}
	return files
}

// filesChanged counts the files a chat's replies changed.
func (v *view) filesChanged() int {
	files := map[string]bool{}
	for _, b := range v.blocks {
		for _, f := range b.Changes {
			files[filepath.Join(f.Folder, f.Path)] = true
		}
	}
	for _, c := range v.changes {
		files[filepath.Join(c.folder, c.path)] = true
	}
	return len(files)
}
