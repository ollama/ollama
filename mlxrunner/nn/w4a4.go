package nn

import (
	"log/slog"
	"sync/atomic"
)

// Measured on Blackwell: smaller products keep the established QMM path.
const w4a4MinM = 128

var w4a4Logged atomic.Bool

// ResetW4A4Log lets the next model load report its first W4A4 dispatch.
func ResetW4A4Log() {
	w4a4Logged.Store(false)
}

// logW4A4Engaged reports the first W4A4 dispatch after a load. Logging on use
// rather than at load keeps fusion temporaries from claiming engagement.
func logW4A4Engaged() {
	if w4a4Logged.Load() || !w4a4Logged.CompareAndSwap(false, true) {
		return
	}
	slog.Info("MLX W4A4 enabled")
}
