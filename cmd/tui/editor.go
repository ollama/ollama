package tui

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"

	"github.com/ollama/ollama/envconfig"
)

// EditorCommand opens a file in the person's editor.
func EditorCommand(path string) (*exec.Cmd, error) {
	editor := envconfig.Editor()
	for _, name := range []string{"VISUAL", "EDITOR"} {
		if editor == "" {
			editor = os.Getenv(name)
		}
	}
	if editor == "" {
		editor = "vi"
		if runtime.GOOS == "windows" {
			editor = "edit"
		}
	}
	args := strings.Fields(editor)
	if len(args) == 0 {
		return nil, errors.New("no editor configured, set OLLAMA_EDITOR to the path of your preferred editor")
	}
	if _, err := exec.LookPath(args[0]); err != nil {
		return nil, fmt.Errorf("editor %q not found, set OLLAMA_EDITOR to the path of your preferred editor", args[0])
	}
	return exec.Command(args[0], append(args[1:], path)...), nil
}
