//go:build darwin || linux

package qwen4_exp

import (
	"log/slog"

	"golang.org/x/sys/unix"
)

// raiseOpenFileLimit makes room for one descriptor per PLE shard: the table
// streams its rows from files held open for the model's life. It is
// best-effort; a limit that cannot rise fails the shard's open with the
// system's error.
func raiseOpenFileLimit(shards int) {
	var limit unix.Rlimit
	if err := unix.Getrlimit(unix.RLIMIT_NOFILE, &limit); err != nil {
		return
	}
	if limit.Cur >= limit.Max || limit.Cur >= uint64(shards) {
		return
	}
	raised := unix.Rlimit{Cur: min(limit.Max, max(limit.Cur, uint64(shards))), Max: limit.Max}
	if err := unix.Setrlimit(unix.RLIMIT_NOFILE, &raised); err != nil {
		slog.Debug("Qwen PLE open-file limit left unchanged", "shards", shards, "error", err)
	}
}
