//go:build windows || darwin

package ui

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/agent/tools"
)

// homeRead reads files for a chat that works in the person's home folder.
// The agent reads its folder without asking, but home holds everything
// they have, so here reading asks. They can allow it for the whole chat,
// except for private files, which ask one at a time.
type homeRead struct{ tools.Read }

const homeScope = "read home"

func (*homeRead) RequiresApproval(map[string]any, string) bool { return true }

func (r *homeRead) ApprovalScopeIn(args map[string]any, dir string) string {
	if path, _ := args["path"].(string); r.Read.RequiresApproval(args, dir) || private(path, dir) {
		return r.Read.ApprovalScopeIn(args, dir)
	}
	return homeScope
}

// private says whether a file in dir is hidden or in a folder where apps
// keep their own data, which is where tokens, cookies and history are.
func private(path, dir string) bool {
	if path = strings.TrimSpace(path); !filepath.IsAbs(path) {
		path = filepath.Join(dir, path)
	}
	path, err := filepath.EvalSymlinks(path)
	if err != nil {
		return true
	}
	if dir, err = filepath.EvalSymlinks(dir); err != nil {
		return true
	}
	rel, err := filepath.Rel(dir, path)
	if err != nil {
		return true
	}
	for _, name := range strings.Split(rel, string(filepath.Separator)) {
		if strings.HasPrefix(name, ".") || strings.EqualFold(name, "Library") || strings.EqualFold(name, "AppData") {
			return true
		}
	}
	return false
}

// holdsHome says whether dir is the person's home folder, or has it inside.
func holdsHome(dir string) bool {
	home, err := os.UserHomeDir()
	if err != nil {
		return false
	}
	info, err := os.Stat(dir)
	if err != nil {
		return false
	}
	for {
		if h, err := os.Stat(home); err == nil && os.SameFile(h, info) {
			return true
		}
		up := filepath.Dir(home)
		if up == home {
			return false
		}
		home = up
	}
}

// eachFetch asks about every web page: opening one can send data in its
// address, so allowing one page doesn't allow the next.
type eachFetch struct{ tools.WebFetch }

func (*eachFetch) ApprovalScopeIn(map[string]any, string) string { return "" }
