package chat

import (
	"fmt"
	"os"
	"os/exec"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
)

type externalClosedMsg struct{ err error }

var diffViewerLookPath = exec.LookPath

// buildDiffViewerCmd returns the process that opens the user's nvim diff
// viewer. Default: `nvim -c DiffviewOpen` in the working directory; OLLAMA_DIFF
// overrides the whole command (run through the shell).
func buildDiffViewerCmd(workingDir string) (*exec.Cmd, error) {
	if override := strings.TrimSpace(os.Getenv("OLLAMA_DIFF")); override != "" {
		cmd := exec.Command("sh", "-c", override)
		cmd.Dir = workingDir
		return cmd, nil
	}
	if _, err := diffViewerLookPath("nvim"); err != nil {
		return nil, fmt.Errorf("nvim not found (set OLLAMA_DIFF to override the diff command): %w", err)
	}
	cmd := exec.Command("nvim", "-c", "DiffviewOpen")
	cmd.Dir = workingDir
	return cmd, nil
}

var editorLookPath = exec.LookPath

// buildEditorCmd returns the process that opens a plain nvim session (no
// DiffviewOpen) in the working directory; OLLAMA_EDITOR overrides the whole command
// (run through the shell), mirroring OLLAMA_DIFF for the diff viewer.
func buildEditorCmd(workingDir string) (*exec.Cmd, error) {
	if override := strings.TrimSpace(os.Getenv("OLLAMA_EDITOR")); override != "" {
		cmd := exec.Command("sh", "-c", override)
		cmd.Dir = workingDir
		return cmd, nil
	}
	if _, err := editorLookPath("nvim"); err != nil {
		return nil, fmt.Errorf("nvim not found (set OLLAMA_EDITOR to override the editor command): %w", err)
	}
	cmd := exec.Command("nvim", ".")
	cmd.Dir = workingDir
	return cmd, nil
}

func openExternal(key, dir string) (tea.Cmd, string) {
	name, build := "editor", buildEditorCmd
	if key == "ctrl+g" {
		name, build = "diffview", buildDiffViewerCmd
	}
	if strings.TrimSpace(dir) == "" {
		var err error
		dir, err = os.Getwd()
		if err != nil {
			return nil, name + " failed: " + err.Error()
		}
	}
	command, err := build(dir)
	if err != nil {
		return nil, name + " failed: " + err.Error()
	}
	return tea.ExecProcess(command, func(err error) tea.Msg { return externalClosedMsg{err} }), name
}
