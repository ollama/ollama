//go:build linux

package server

import "log/slog"

// reapServers is a no-op on Linux. The app only starts its own child when no
// other Ollama server answers on the endpoint, so a bind failure here is not
// proof that another `ollama serve` is ours to stop. Killing every matching
// process could interrupt an unrelated server (another port, another user
// service or a container). Leftovers from a previous run are handled by the
// pid file in cleanup.
func reapServers() bool {
	slog.Debug("not reaping other ollama processes on linux")
	return false
}
