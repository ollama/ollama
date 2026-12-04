package launch

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"

	"github.com/muesli/cancelreader"
	"golang.org/x/term"
)

const openCodeReadyEnv = "OLLAMA_OPENCODE_READY"

func runOpenCodeWithReadyCheck(ctx context.Context, cmd *exec.Cmd, configureOnly bool) error {
	dir, err := os.MkdirTemp("", "ollama-opencode-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	readyFile := filepath.Join(dir, "ready")
	cmd.Env = append(cmd.Environ(), openCodeReadyEnv+"="+readyFile)

	// Do not give OpenCode access to terminal input until its TUI has installed
	// the startup guard and checked the server connected to that TUI.
	cmd.Stdin = nil
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	defer stdin.Close()
	terminalInput := term.IsTerminal(int(os.Stdin.Fd()))
	if configureOnly {
		cmd.Stdout, cmd.Stderr = io.Discard, io.Discard
	} else if terminalInput {
		fd := int(os.Stdin.Fd())
		state, err := term.MakeRaw(fd)
		if err != nil {
			return fmt.Errorf("prepare terminal for OpenCode: %w", err)
		}
		defer term.Restore(fd, state)
	}

	cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	cmd.WaitDelay = time.Second
	if err := cmd.Start(); err != nil {
		return err
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	exited := false
	defer func() {
		if !exited {
			stopOpenCode(cmd, done)
		}
	}()

	var chunks <-chan []byte
	if !configureOnly {
		var reader io.Reader = os.Stdin
		if !terminalInput {
			// Redirected files and /dev/null cannot be registered with epoll.
			reader = struct{ io.Reader }{reader}
		}
		input, err := cancelreader.NewReader(reader)
		if err != nil {
			return fmt.Errorf("prepare OpenCode input: %w", err)
		}
		queue := make(chan []byte)
		stop := make(chan struct{})
		go func() {
			defer close(queue)
			buf := make([]byte, 4096)
			for {
				n, err := input.Read(buf)
				if n > 0 {
					select {
					case queue <- bytes.Clone(buf[:n]):
					case <-stop:
						return
					}
				}
				if err != nil {
					return
				}
			}
		}()
		chunks = queue
		defer func() {
			close(stop)
			if input.Cancel() {
				for range queue {
				}
			}
			input.Close()
		}()
	}

	var pending bytes.Buffer
	ticker := time.NewTicker(25 * time.Millisecond)
	defer ticker.Stop()
	timer := time.NewTimer(12 * time.Second)
	defer timer.Stop()
	for {
		ready, err := os.ReadFile(readyFile)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("check OpenCode TUI readiness: %w", err)
		}
		switch string(ready) {
		case "server-failed":
			return errors.New("Ollama plugin did not load on the OpenCode server")
		case "ready":
			if configureOnly {
				return nil
			}
			go func() {
				defer stdin.Close()
				if _, err := pending.WriteTo(stdin); err != nil {
					return
				}
				if chunks != nil {
					for chunk := range chunks {
						if _, err := stdin.Write(chunk); err != nil {
							return
						}
					}
				}
			}()
			err := <-done
			exited = true
			return err
		}

		select {
		case err := <-done:
			exited = true
			if data, _ := os.ReadFile(readyFile); string(data) == "ready" {
				return err
			}
			if err != nil {
				return fmt.Errorf("Ollama TUI plugin did not load before OpenCode exited: %w", err)
			}
			return errors.New("Ollama TUI plugin did not report readiness before OpenCode exited")
		case <-ctx.Done():
			return ctx.Err()
		case <-timer.C:
			return errors.New("Ollama TUI plugin did not report readiness. Check the OpenCode plugin logs and update the Ollama plugin if needed")
		case chunk, ok := <-chunks:
			if !ok {
				chunks = nil
				continue
			}
			// Before readiness, keep drafts out of OpenCode and out of the
			// shell if startup fails. Ctrl+C can still cancel the launch.
			if bytes.IndexByte(chunk, 3) >= 0 {
				return ErrCancelled
			}
			if pending.Len()+len(chunk) > 1<<20 {
				return errors.New("too much terminal input while waiting for OpenCode to start")
			}
			pending.Write(chunk)
		case <-ticker.C:
		}
	}
}

func stopOpenCode(cmd *exec.Cmd, done <-chan error) {
	if cmd.Process.Signal(syscall.SIGTERM) == nil {
		timer := time.NewTimer(time.Second)
		defer timer.Stop()
		select {
		case <-done:
			return
		case <-timer.C:
		}
	}
	_ = cmd.Process.Kill()
	<-done
	if cmd.Stdout == os.Stdout && term.IsTerminal(int(os.Stdout.Fd())) {
		// A forced exit may skip OpenCode's terminal cleanup.
		fmt.Fprint(os.Stdout, "\x1b[?1049l\x1b[?25h\x1b[?2004l\x1b[?1006l\x1b[?1003l\x1b[?1002l\x1b[?1000l\x1b[0m")
	}
}
