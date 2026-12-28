package chat

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"os/exec"
	"runtime"
	"slices"
	"strings"
	"time"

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
	placeholder string
	data        []byte
	err         error
}

var errNoClipboardImage = errors.New("no image to paste")

const pastingImage = "Pasting image…"

func (c *composer) pasting() bool {
	for _, a := range c.inputAttachments {
		if a.pending && strings.Contains(string(c.input), a.placeholder) {
			return true
		}
	}
	return false
}

// Reserve the cursor position now. The clipboard can take long enough for
// the person to keep typing, switch drafts or delete the attachment.
func (c *composer) pasteImage(ctx context.Context) tea.Cmd {
	placeholder := c.nextInputAttachmentPlaceholder("image")
	c.inputAttachments = append(c.inputAttachments, chatInputAttachment{placeholder: placeholder, kind: "image", pending: true})
	c.insertInputRunes([]rune(placeholder))
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
		defer cancel()
		data, err := clipboardImage(ctx)
		return imageMsg{placeholder: placeholder, data: data, err: err}
	}
}

// finishPaste reports whether the result belongs to the visible draft.
func (c *composer) finishPaste(msg imageMsg) bool {
	for _, d := range []*draft{&c.draft, &c.promptDraft, &c.dropped} {
		for i, a := range d.inputAttachments {
			if !a.pending || a.placeholder != msg.placeholder {
				continue
			}
			if msg.err == nil {
				d.inputAttachments[i].data = msg.data
				d.inputAttachments[i].pending = false
			} else {
				d.inputAttachments = slices.Delete(d.inputAttachments, i, i+1)
				if start, end, ok := inputPlaceholderRuneRange(string(d.input), a.placeholder); ok {
					d.input = slices.Delete(d.input, start, end)
					d.inputCursor -= clamp(d.inputCursor-start, 0, end-start)
				}
			}
			return d == &c.draft
		}
	}
	return false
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
