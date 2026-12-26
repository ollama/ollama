package chat

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"os/exec"
	"runtime"
	"strings"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/ollama/ollama/cmd/internal/filedata"
)

type chatClipboardErrorMsg struct {
	err error
}

type chatClipboardCopiedMsg struct {
	chars int
}

func copyCountedCmd(ctx context.Context, text string) tea.Cmd {
	return func() tea.Msg {
		if err := writeClipboard(ctx, text); err != nil {
			return chatClipboardErrorMsg{err: err}
		}
		return chatClipboardCopiedMsg{chars: len([]rune(text))}
	}
}

var writeClipboard = writeSystemClipboard

func writeSystemClipboard(ctx context.Context, text string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	switch runtime.GOOS {
	case "darwin":
		return runClipboardCommand(ctx, text, "pbcopy")
	case "windows":
		return runClipboardCommand(ctx, text, "clip")
	default:
		for _, candidate := range []struct {
			name string
			args []string
		}{
			{name: "wl-copy"},
			{name: "xclip", args: []string{"-selection", "clipboard"}},
			{name: "xsel", args: []string{"--clipboard", "--input"}},
		} {
			if _, err := exec.LookPath(candidate.name); err != nil {
				continue
			}
			return runClipboardCommand(ctx, text, candidate.name, candidate.args...)
		}
		return errors.New("no clipboard command found")
	}
}

func runClipboardCommand(ctx context.Context, text, name string, args ...string) error {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Stdin = strings.NewReader(text)
	if output, err := cmd.CombinedOutput(); err != nil {
		if len(output) > 0 {
			return fmt.Errorf("%s: %w: %s", name, err, strings.TrimSpace(string(output)))
		}
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

type imageMsg struct {
	data []byte
	err  error
}

var errNoClipboardImage = errors.New("no image to paste")

func clipboardImageCmd(ctx context.Context) tea.Cmd {
	return func() tea.Msg {
		data, err := clipboardImage(ctx)
		return imageMsg{data, err}
	}
}

// A file copied in Finder comes back as its path, and a picture as PNG bytes in hex.
const macClipboardImage = `if (clipboard info for «class furl») is not {} then return POSIX path of (the clipboard as «class furl»)
return the clipboard as «class PNGf»`

const windowsClipboardImage = `Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$image = [Windows.Forms.Clipboard]::GetImage()
if ($image) {
  $bytes = New-Object IO.MemoryStream
  $image.Save($bytes, [Drawing.Imaging.ImageFormat]::Png)
  [Console]::OpenStandardOutput().Write($bytes.ToArray(), 0, $bytes.Length)
}`

func clipboardImage(ctx context.Context) ([]byte, error) {
	var commands [][]string
	switch runtime.GOOS {
	case "darwin":
		commands = [][]string{{"osascript", "-e", macClipboardImage}}
	case "windows":
		commands = [][]string{{"powershell", "-NoProfile", "-STA", "-Command", windowsClipboardImage}}
	default:
		commands = [][]string{{"wl-paste", "--type", "image/png"}, {"xclip", "-selection", "clipboard", "-target", "image/png", "-out"}}
	}
	for _, command := range commands {
		if _, err := exec.LookPath(command[0]); err != nil {
			continue
		}
		out, err := exec.CommandContext(ctx, command[0], command[1:]...).Output()
		if err != nil || len(out) == 0 {
			continue
		}
		if runtime.GOOS != "darwin" {
			return out, nil
		}
		text := strings.TrimSpace(string(out))
		if picture, ok := strings.CutPrefix(text, "«data PNGf"); ok {
			return hex.DecodeString(strings.TrimSuffix(picture, "»"))
		}
		return filedata.GetData(text)
	}
	return nil, errNoClipboardImage
}
