package tools

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"unicode/utf8"

	"github.com/ollama/ollama/agent"
	"github.com/ollama/ollama/api"
)

type Write struct{ Versions FileVersions }

func (*Write) Name() string { return "write" }

func (*Write) Description() string {
	return "Create or replace a text file in the working directory. Read existing files first. Supply the complete content. Prefer edit for small changes."
}

func (w *Write) Schema() api.ToolFunction {
	props := api.NewToolPropertiesMap()
	props.Set("path", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "Relative file path."})
	props.Set("content", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "Full text to write."})
	return api.ToolFunction{Name: w.Name(), Description: w.Description(), Parameters: api.ToolFunctionParameters{Type: "object", Properties: props, Required: []string{"path", "content"}}}
}

func (*Write) RequiresApproval(map[string]any, string) bool { return true }

func (w *Write) ApprovalScopeIn(args map[string]any, wd string) string {
	path, _ := args["path"].(string)
	return fileApprovalScope(w.Name(), wd, path, false)
}

func (w *Write) Execute(ctx context.Context, tc agent.ToolContext, args map[string]any) (agent.ToolResult, error) {
	var result agent.ToolResult
	path, _ := args["path"].(string)
	rel, err := cleanRelativePath(path)
	if err != nil {
		return result, err
	}
	content, ok := args["content"].(string)
	if !ok {
		return result, errors.New("content must be a string")
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	root, err := openWorkingRoot(tc.WorkingDir)
	if err != nil {
		return result, err
	}
	defer root.Close()
	var diff string
	info, err := regularRootFileInfo(root, rel, path)
	switch {
	case errors.Is(err, os.ErrNotExist):
		if err = root.MkdirAll(filepath.Dir(rel), 0o755); err != nil {
			return result, err
		}
	case err != nil:
		return result, err
	}
	if err := w.Versions.check(root, rel, info); err != nil {
		return result, err
	}
	if info != nil && !sensitivePath(rel) && info.Size() <= editDiffMaxBytes && len(content) <= editDiffMaxBytes {
		file, err := root.Open(rel)
		if err != nil {
			return result, err
		}
		original, err := readAllWithinLimit(file, editDiffMaxBytes)
		file.Close()
		if err != nil {
			return result, err
		}
		if utf8.Valid(original) && !bytes.ContainsRune(original, 0) {
			diff = editUnifiedDiff(rel, string(original), content)
		}
	}
	if err := w.Versions.writeAtomic(root, rel, []byte(content), info); err != nil {
		return result, err
	}
	result.Content = fmt.Sprintf("Wrote %d bytes to %s", len(content), rel)
	if diff != "" {
		result.Content += "\n" + diff
	}
	return result, nil
}
