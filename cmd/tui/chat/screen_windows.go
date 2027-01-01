package chat

import (
	"context"
	"os"

	"golang.org/x/sys/windows"
	"golang.org/x/term"
)

// rawTerminal sends keys as they're typed and lets the console draw. The
// function it returns undoes both.
func rawTerminal() (func(), error) {
	in, out := int(os.Stdin.Fd()), windows.Handle(os.Stdout.Fd())
	if !term.IsTerminal(in) {
		return func() {}, nil
	}
	before, err := term.MakeRaw(in)
	if err != nil {
		return nil, err
	}
	undo := func() { _ = term.Restore(in, before) }
	// Special keys and pastes come as text, the way they do on Unix.
	if err := windows.SetConsoleMode(windows.Handle(in), windows.ENABLE_WINDOW_INPUT|windows.ENABLE_EXTENDED_FLAGS|windows.ENABLE_VIRTUAL_TERMINAL_INPUT); err != nil {
		undo()
		return nil, err
	}
	if !term.IsTerminal(int(out)) {
		return undo, nil
	}
	var mode uint32
	if err := windows.GetConsoleMode(out, &mode); err != nil {
		undo()
		return nil, err
	}
	_ = windows.SetConsoleMode(out, mode|windows.ENABLE_PROCESSED_OUTPUT|windows.ENABLE_VIRTUAL_TERMINAL_PROCESSING|windows.DISABLE_NEWLINE_AUTO_RETURN)
	return func() {
		_ = windows.SetConsoleMode(out, mode)
		undo()
	}, nil
}

// On Windows a new size comes with the keys.
func watchSize(_ context.Context, in *consoleInput, changed func()) {
	if in != nil {
		in.resized = changed
	}
}

func suspend() error { return nil } // There's no shell job to come back from.

var endSignals = []os.Signal{os.Interrupt}

func endBy(os.Signal) { os.Exit(1) }
