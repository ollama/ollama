// Package termquery keeps Bubble Tea from querying the terminal when a command starts.
//
// Bubble Tea v1 asks for the background color in its init function. A terminal
// that does not answer stalls every command for 5 seconds, even "ollama --help".
//
// This package must only import os. Go initializes packages in import path
// order once their imports are ready, so it then runs before Bubble Tea, which
// has to wait for golang.org/x/sys.
//
// This can be removed with Bubble Tea v2, which has no such init function.
package termquery

import "os"

var term, termSet = os.LookupEnv("TERM")

func init() {
	// termenv does not query a dumb terminal.
	os.Setenv("TERM", "dumb")
}

// Restore puts back the TERM the process was started with.
func Restore() {
	if termSet {
		os.Setenv("TERM", term)
	} else {
		os.Unsetenv("TERM")
	}
}
