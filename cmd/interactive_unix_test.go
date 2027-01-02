//go:build darwin || linux

package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"unsafe"

	"github.com/google/go-cmp/cmp"
	"github.com/spf13/cobra"
	"golang.org/x/sys/unix"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/readline"
)

// openTerminal returns both ends of a new pseudo-terminal in raw mode.
func openTerminal(t *testing.T) (input, terminal *os.File) {
	t.Helper()
	input, err := os.OpenFile("/dev/ptmx", os.O_RDWR|unix.O_NOCTTY, 0)
	if err != nil {
		t.Skipf("pseudo-terminals are not available: %v", err)
	}
	t.Cleanup(func() { input.Close() })

	ioctl := func(req uintptr, arg unsafe.Pointer) {
		t.Helper()
		if _, _, errno := unix.Syscall(unix.SYS_IOCTL, input.Fd(), req, uintptr(arg)); errno != 0 {
			t.Fatalf("ioctl %#x: %v", req, errno)
		}
	}
	var name string
	if runtime.GOOS == "darwin" {
		var buf [128]byte
		ioctl(0x20007454, nil)                     // TIOCPTYGRANT
		ioctl(0x20007452, nil)                     // TIOCPTYUNLK
		ioctl(0x40807453, unsafe.Pointer(&buf[0])) // TIOCPTYGNAME
		name = unix.ByteSliceToString(buf[:])
	} else {
		var unlock, number int32
		ioctl(0x40045431, unsafe.Pointer(&unlock)) // TIOCSPTLCK
		ioctl(0x80045430, unsafe.Pointer(&number)) // TIOCGPTN
		name = fmt.Sprintf("/dev/pts/%d", number)
	}

	terminal, err = os.OpenFile(name, os.O_RDWR|unix.O_NOCTTY, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { terminal.Close() })
	if _, err := readline.SetRawMode(terminal.Fd()); err != nil {
		t.Fatal(err)
	}
	return input, terminal
}

func TestGenerateInteractiveContinuesAfterUnreadableImage(t *testing.T) {
	var requests [][]api.Message
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		requests = append(requests, req.Messages)
		if err := json.NewEncoder(w).Encode(api.ChatResponse{
			Message: api.Message{Role: "assistant", Content: "reply"},
			Done:    true,
		}); err != nil {
			t.Error(err)
		}
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	t.Setenv("HOME", t.TempDir())

	// An iPhone photo saved with the wrong extension.
	image := filepath.Join(t.TempDir(), "photo.jpg")
	heic := append([]byte("\x00\x00\x00\x18ftypheic"), bytes.Repeat([]byte{0}, 600)...)
	if err := os.WriteFile(image, heic, 0o600); err != nil {
		t.Fatal(err)
	}

	input, terminal := openTerminal(t)
	oldStdin := os.Stdin
	os.Stdin = terminal
	defer func() { os.Stdin = oldStdin }()
	if _, err := fmt.Fprintf(input, "first\rdescribe %s\rsecond\r/bye\r", image); err != nil {
		t.Fatal(err)
	}

	cmd := &cobra.Command{}
	cmd.Flags().Bool("verbose", false, "")
	cmd.SetContext(t.Context())
	if err := generateInteractive(cmd, runOptions{Model: "test", MultiModal: true}); err != nil {
		t.Fatalf("session ended: %v", err)
	}

	want := [][]api.Message{
		{{Role: "user", Content: "first"}},
		{{Role: "user", Content: "first"}, {Role: "assistant", Content: "reply"}, {Role: "user", Content: "second"}},
	}
	if diff := cmp.Diff(want, requests); diff != "" {
		t.Errorf("chat requests mismatch (-want +got):\n%s", diff)
	}
}
