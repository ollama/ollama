package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/internal/fileedit"
)

// Editor hooks use absolute paths. A failed client operation must never be
// retried against disk, where the user may have a different version.
type Editor struct {
	ReadText    func(context.Context, string) (string, error)
	WriteText   func(context.Context, string, string) error
	BeforeWrite func(string, TextChange) error
}

type TextChange struct {
	Path             string
	Exists           bool
	OldText, NewText string
}

func (change TextChange) Protected() bool { return sensitivePath(change.Path) }

// Client methods take paths rather than os.Root handles. Refuse symlinks in
// any component before handing the path to another process.
func editorPath(dir, path string, absolute bool) (string, bool, error) {
	rel, err := resolveToolPath(dir, path, absolute)
	if err != nil {
		return "", false, err
	}
	if !filepath.IsLocal(rel) || rel == "." {
		return "", false, errors.New("invalid project path")
	}
	root, err := openWorkingRoot(dir)
	if err != nil {
		return "", false, err
	}
	defer root.Close()
	name := filepath.Join(dir, rel)
	var part string
	for _, component := range strings.Split(rel, string(filepath.Separator)) {
		part = filepath.Join(part, component)
		info, err := root.Lstat(part)
		if errors.Is(err, os.ErrNotExist) {
			return name, false, nil
		}
		if err != nil {
			return "", false, err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return "", false, fmt.Errorf("%s is a symlink", part)
		}
		if part == rel {
			if err := rejectNonRegularFile(path, info); err != nil {
				return "", false, err
			}
		} else if !info.IsDir() {
			return "", false, fmt.Errorf("%s is not a directory", part)
		}
	}
	return name, true, nil
}

func (e *Editor) read(ctx context.Context, name, path string, args map[string]any) (agent.ToolResult, error) {
	content, err := e.ReadText(ctx, name)
	if err != nil {
		return agent.ToolResult{}, err
	}
	return readText(ctx, strings.NewReader(content), path, int64(len(content)), args)
}

func readOriginal(dir, path string) (string, error) {
	f, _, err := openRegularFile(dir, path, false)
	if err != nil {
		return "", err
	}
	defer f.Close()
	data, err := readAllWithinLimit(f, maxReadBytes)
	return string(data), err
}

// Preview may run before approval. Never use it to read a protected file.
func (e *Editor) Preview(ctx context.Context, dir, tool string, args map[string]any) (TextChange, error) {
	change, _, err := e.plan(ctx, dir, tool, args, true)
	return change, err
}

func (e *Editor) plan(ctx context.Context, dir, tool string, args map[string]any, preview bool) (TextChange, agent.ToolResult, error) {
	var change TextChange
	var result agent.ToolResult
	path, err := agent.RequiredStringArg(args, "path")
	if err != nil {
		return change, result, err
	}
	change.Path, change.Exists, err = editorPath(dir, path, false)
	if err != nil {
		return change, result, err
	}
	if preview && (change.Protected() || (change.Exists || tool == "edit") && (&Read{}).RequiresApproval(args, dir)) {
		return change, result, errors.New("protected file")
	}
	needOriginal := tool == "edit" || !change.Protected()
	if needOriginal && (change.Exists || tool == "edit" && e.ReadText != nil) {
		if e.ReadText != nil {
			change.OldText, err = e.ReadText(ctx, change.Path)
			change.Exists = true
		} else {
			change.OldText, err = readOriginal(dir, path)
		}
		if err != nil {
			return change, result, err
		}
		if len(change.OldText) > maxReadBytes || !utf8.ValidString(change.OldText) || strings.ContainsRune(change.OldText, 0) {
			return change, result, errors.New("expected a small text file")
		}
	}
	switch tool {
	case "write":
		var ok bool
		change.NewText, ok = args["content"].(string)
		if !ok {
			return change, result, errors.New("content must be a string")
		}
		result.Content = fmt.Sprintf("Wrote %d bytes to %s", len(change.NewText), path)
	case "edit":
		if !change.Exists {
			return change, result, os.ErrNotExist
		}
		plan, err := fileedit.Parse(args)
		if err != nil {
			return change, result, err
		}
		change.NewText, result, err = applyEdits(path, change.OldText, plan)
		if err != nil {
			return change, result, err
		}
	default:
		return change, result, errors.New("expected an edit or write")
	}
	return change, result, nil
}

func (e *Editor) apply(ctx context.Context, tc agent.ToolContext, tool string, args map[string]any) (agent.ToolResult, error) {
	change, result, err := e.plan(ctx, tc.WorkingDir, tool, args, false)
	if err != nil {
		return agent.ToolResult{}, err
	}
	if e.BeforeWrite != nil {
		if err := e.BeforeWrite(tc.ToolCallID, change); err != nil {
			return agent.ToolResult{}, err
		}
	}
	if err := ctx.Err(); err != nil {
		return agent.ToolResult{}, err
	}
	if e.WriteText != nil {
		path, _ := args["path"].(string)
		if _, _, err := editorPath(tc.WorkingDir, path, false); err != nil {
			return agent.ToolResult{}, err
		}
		if err := e.WriteText(ctx, change.Path, change.NewText); err != nil {
			return agent.ToolResult{}, err
		}
	} else {
		path, _ := args["path"].(string)
		if change.Exists && e.ReadText != nil && !(change.Protected() && tool == "write") {
			onDisk, err := readOriginal(tc.WorkingDir, path)
			if err != nil || onDisk != change.OldText {
				return agent.ToolResult{}, errors.New("save the editor buffer before editing on disk")
			}
		}
		if _, err := (&Write{}).Execute(ctx, tc, map[string]any{"path": path, "content": change.NewText}); err != nil {
			return agent.ToolResult{}, err
		}
	}
	return result, nil
}
