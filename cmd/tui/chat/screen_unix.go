//go:build unix

package chat

import (
	"context"
	"os"
	"os/signal"
	"syscall"
	"time"

	"golang.org/x/term"
)

// rawTerminal sends keys as they're typed. The function it returns undoes that.
func rawTerminal() (func(), error) {
	in := int(os.Stdin.Fd())
	if !term.IsTerminal(in) {
		return func() {}, nil
	}
	before, err := term.MakeRaw(in)
	if err != nil {
		return nil, err
	}
	return func() { _ = term.Restore(in, before) }, nil
}

func watchSize(ctx context.Context, _ *consoleInput, changed func()) {
	resized := make(chan os.Signal, 1)
	signal.Notify(resized, syscall.SIGWINCH)
	go func() {
		defer signal.Stop(resized)
		for {
			select {
			case <-resized:
				changed()
			case <-ctx.Done():
				return
			}
		}
	}()
}

// suspend stops the program until the shell brings it back.
func suspend() error {
	resumed := make(chan os.Signal, 1)
	signal.Notify(resumed, syscall.SIGCONT)
	defer signal.Stop(resumed)
	if err := syscall.Kill(0, syscall.SIGTSTP); err != nil {
		return err
	}
	<-resumed
	return nil
}

var endSignals = []os.Signal{syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP}

// endBy ends the program the way the signal would have.
func endBy(sig os.Signal) {
	signal.Reset(sig)
	_ = syscall.Kill(syscall.Getpid(), sig.(syscall.Signal))
	time.Sleep(time.Second)
	os.Exit(1) // It was ignored when the program started.
}
