//go:build windows || darwin

package tools

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/google/uuid"
)

// Workspace is shared by the native folder picker and the desktop chat handler.
// A chat request can reference a selection, never supply a filesystem root.
type Workspace struct {
	mu      sync.Mutex
	root    *os.Root
	id      string
	pending map[string]chan bool
}

type Project struct {
	ID string `json:"id"`
	ProjectPreview
}

// ProjectPreview contains only names the model is allowed to see. Never put
// the native path or the selection token in the model's context.
type ProjectPreview struct {
	Name      string   `json:"name"`
	Entries   []string `json:"entries"`
	Truncated bool     `json:"truncated"`
}

type Edit struct {
	ID     string `json:"id"`
	Path   string `json:"path"`
	Before string `json:"before"`
	After  string `json:"after"`
	Create bool   `json:"create"`
}

func (w *Workspace) Select(dir string) (Project, error) {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return Project{}, err
	}
	preview, err := previewProject(root)
	if err != nil {
		root.Close()
		return Project{}, err
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.clear()
	w.root = root
	w.id = uuid.NewString()
	w.pending = make(map[string]chan bool)
	return Project{w.id, preview}, nil
}

func (w *Workspace) Preview(id string) (ProjectPreview, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.root == nil || w.id != id {
		return ProjectPreview{}, errors.New("select the project folder again")
	}
	return previewProject(w.root)
}

func (w *Workspace) clear() {
	if w.root != nil {
		w.root.Close()
	}
	for _, reply := range w.pending {
		close(reply)
	}
	w.id, w.root, w.pending = "", nil, nil
}

// Reset releases the folder and declines pending edits when its window closes.
func (w *Workspace) Reset() {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.clear()
}

func (w *Workspace) Disconnect(id string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.id == id {
		w.clear()
	}
}

// Only the native webview can answer a review. Neither path nor contents
// are accepted from the caller at approval time.
func (w *Workspace) Decide(id string, allow bool) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	reply := w.pending[id]
	if reply == nil {
		return false
	}
	delete(w.pending, id)
	reply <- allow
	return true
}

const maxFile = 64 << 10

func allowedName(name string) bool {
	lower := strings.ToLower(name)
	if name == "" || strings.HasPrefix(name, ".") || strings.ContainsAny(name, ":\\") || strings.IndexFunc(name, unicode.IsControl) >= 0 {
		return false
	}
	switch lower {
	case "node_modules", "vendor", "id_rsa", "id_ed25519", "credentials", "credentials.json", "secrets.json", "target":
		return false
	}
	switch filepath.Ext(lower) {
	case ".key", ".pem", ".p12", ".pfx", ".env", ".keystore":
		return false
	}
	return true
}

func projectPath(root *os.Root, path string, listing bool) (string, error) {
	path = strings.TrimPrefix(path, "./")
	if listing {
		path = strings.TrimSuffix(path, "/")
	}
	if listing && (path == "" || path == ".") {
		return ".", nil
	}
	if !filepath.IsLocal(path) {
		return "", errors.New("use a relative project path")
	}
	parts := strings.Split(path, "/")
	name := ""
	for i, part := range parts {
		if !allowedName(part) {
			return "", errors.New("hidden, sensitive or invalid path")
		}
		name = filepath.Join(name, part)
		info, err := root.Lstat(name)
		if errors.Is(err, os.ErrNotExist) && !listing && i == len(parts)-1 {
			break
		}
		if err != nil {
			return "", err
		}
		if info.Mode()&os.ModeSymlink != 0 || (i < len(parts)-1 || listing) && !info.IsDir() || i == len(parts)-1 && !listing && !info.Mode().IsRegular() {
			return "", errors.New("only ordinary files and folders are supported")
		}
	}
	return name, nil
}

func readText(root *os.Root, name string) (string, os.FileMode, error) {
	f, err := root.Open(name)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() > maxFile {
		return "", 0, errors.New("expected a text file up to 64 KiB")
	}
	b, err := io.ReadAll(io.LimitReader(f, maxFile+1))
	if err != nil || len(b) > maxFile || !utf8.Valid(b) || strings.IndexByte(string(b), 0) >= 0 {
		return "", 0, errors.New("expected UTF-8 text up to 64 KiB")
	}
	return string(b), info.Mode().Perm(), nil
}

func projectEntries(root *os.Root, name string) ([]string, bool, error) {
	dir, err := root.Open(name)
	if err != nil {
		return nil, false, err
	}
	defer dir.Close()
	entries, err := dir.ReadDir(201)
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, false, err
	}
	names := []string{}
	for _, entry := range entries[:min(len(entries), 200)] {
		if !allowedName(entry.Name()) || (!entry.IsDir() && !entry.Type().IsRegular()) {
			continue
		}
		label := entry.Name()
		if entry.IsDir() {
			label += "/"
		}
		names = append(names, label)
	}
	slices.Sort(names)
	return names, len(entries) > 200, nil
}

func previewProject(root *os.Root) (ProjectPreview, error) {
	names, truncated, err := projectEntries(root, ".")
	if err != nil {
		return ProjectPreview{}, errors.New("cannot list this folder, check its permissions or choose another folder")
	}
	// Bound the context added on every turn, even for long filenames.
	budget := 3072
	for i, name := range names {
		budget -= len(name) + 3
		if budget < 0 {
			names, truncated = names[:i], true
			break
		}
	}
	label := filepath.Base(root.Name())
	if !allowedName(label) {
		label = "Project"
	}
	return ProjectPreview{Name: label, Entries: names, Truncated: truncated}, nil
}

func saveEdit(root *os.Root, edit Edit) error {
	name, err := projectPath(root, edit.Path, false)
	if err != nil {
		return err
	}
	current, mode, err := readText(root, name)
	if edit.Create {
		if !errors.Is(err, os.ErrNotExist) {
			return errors.New("file already exists")
		}
		mode = 0o644
	} else if err != nil || current != edit.Before {
		return errors.New("file changed during review, read it again")
	}
	// Write alongside the destination so a partial write never replaces it.
	temp := filepath.Join(filepath.Dir(name), ".ollama-"+uuid.NewString())
	f, err := root.OpenFile(temp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, mode)
	if err != nil {
		return err
	}
	defer root.Remove(temp)
	_, err = f.WriteString(edit.After)
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if edit.Create {
		return root.Link(temp, name)
	}
	return root.Rename(temp, name)
}

type projectTool struct {
	name, description string
	workspace         *Workspace
	projectID         string
	review            func(Edit) error
}

func (w *Workspace) Register(reg *Registry, id string, review func(Edit) error) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.root == nil || w.id != id {
		return errors.New("select the project folder again")
	}
	add := func(name, description string) { reg.Register(&projectTool{name, description, w, id, review}) }
	add("list_files", "List project files. Use . for the root or a relative directory path.")
	add("read_file", "Read one UTF-8 project file up to 64 KiB using a relative path.")
	if review != nil {
		add("write_file", "Propose creating or replacing a text file. Read existing files first. The user must approve each change. Supply complete content and a relative path.")
	}
	return nil
}

func (t *projectTool) Name() string        { return t.name }
func (t *projectTool) Description() string { return t.description }
func (t *projectTool) Prompt() string      { return t.description }
func (t *projectTool) Schema() map[string]any {
	props := map[string]any{"path": map[string]any{"type": "string", "description": "Relative path using /"}}
	required := []string{"path"}
	if t.name == "write_file" {
		props["content"] = map[string]any{"type": "string", "description": "Complete new file contents"}
		required = append(required, "content")
	}
	return map[string]any{"type": "object", "properties": props, "required": required}
}

func (t *projectTool) Execute(ctx context.Context, args map[string]any) (any, string, error) {
	w := t.workspace
	w.mu.Lock()
	defer w.mu.Unlock()
	if ctx.Err() != nil {
		return nil, "", ctx.Err()
	}
	if w.id != t.projectID {
		return nil, "", errors.New("project disconnected")
	}
	path, ok := args["path"].(string)
	if !ok && args["path"] == nil && t.name == "list_files" {
		path, ok = ".", true
	}
	if !ok {
		return nil, "", errors.New("path required")
	}
	name, err := projectPath(w.root, path, t.name == "list_files")
	if err != nil {
		return nil, "", err
	}
	if t.name == "list_files" {
		names, truncated, err := projectEntries(w.root, name)
		if err != nil {
			return nil, "", err
		}
		if truncated {
			names = append(names, "(listing truncated)")
		}
		if len(names) == 0 {
			return nil, "(no visible entries)", nil
		}
		return nil, strings.Join(names, "\n"), nil
	}
	before, _, err := readText(w.root, name)
	if t.name == "read_file" {
		return nil, before, err
	}
	create := errors.Is(err, os.ErrNotExist)
	if err != nil && !create {
		return nil, "", err
	}
	after, ok := args["content"].(string)
	if !ok || len(after) > maxFile || strings.IndexByte(after, 0) >= 0 {
		return nil, "", errors.New("expected text content up to 64 KiB")
	}
	if !create && before == after {
		return nil, "File already matches.", nil
	}
	edit := Edit{uuid.NewString(), path, before, after, create}
	reply := make(chan bool, 1)
	w.pending[edit.ID] = reply
	w.mu.Unlock()
	err = t.review(edit)
	approved := false
	if err == nil {
		select {
		case approved = <-reply:
		case <-ctx.Done():
			err = ctx.Err()
		case <-time.After(5 * time.Minute):
			err = errors.New("edit review expired")
		}
	}
	w.mu.Lock()
	delete(w.pending, edit.ID)
	if err != nil {
		return nil, "", err
	}
	if !approved || w.id != t.projectID || ctx.Err() != nil {
		return nil, "Edit declined. Do not retry.", nil
	}
	if err = saveEdit(w.root, edit); err != nil {
		return nil, "", err
	}
	return nil, fmt.Sprintf("Saved %s", path), nil
}
