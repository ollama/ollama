//go:build darwin || linux

package qwen4_exp

import (
	"log/slog"

	"golang.org/x/sys/unix"
)

// raiseOpenFileLimit lifts the soft open-file limit to the hard limit, as Go's
// runtime does at startup, in case the limit was lowered since: each streamed
// PLE shard holds a descriptor for the model's life, on top of every
// descriptor the process already has. It is best-effort; a shard open that
// still exceeds the limit returns the system's error.
func raiseOpenFileLimit() {
	var limit unix.Rlimit
	if err := unix.Getrlimit(unix.RLIMIT_NOFILE, &limit); err != nil {
		return
	}
	ceiling := openFileCeiling(limit.Max)
	if limit.Cur >= ceiling {
		return
	}
	raised := unix.Rlimit{Cur: ceiling, Max: limit.Max}
	if err := unix.Setrlimit(unix.RLIMIT_NOFILE, &raised); err != nil {
		slog.Debug("Qwen PLE open-file limit left unchanged", "soft", limit.Cur, "hard", limit.Max, "error", err)
	}
}
