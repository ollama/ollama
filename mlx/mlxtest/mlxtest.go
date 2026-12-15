// Package mlxtest provides shared scaffolding for tests that exercise MLX
// through the cgo wrapper in mlx.
package mlxtest

import (
	"runtime/debug"
	"sync"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

var testThread = sync.OnceValues(func() (*mlxthreadtest.Thread, error) {
	return mlxthreadtest.Start("mlx-test", func() error {
		if err := mlx.CheckInit(); err != nil {
			return err
		}
		if mlx.GPUIsAvailable() {
			mlx.SetDefaultDeviceGPU()
		}
		return nil
	})
})

// T is the test state available to callbacks running on the MLX thread.
type T = mlxthreadtest.T

// Worker returns the shared worker for handlers that dispatch their own MLX
// jobs. Call them outside Run; the shared worker must not be stopped by a test.
func Worker(t testing.TB) *mlxthread.Thread {
	t.Helper()
	thread, err := testThread()
	if err != nil {
		t.Skipf("MLX not available: %v", err)
	}
	return thread.Worker()
}

// SkipIfUnavailable skips the test when the MLX dynamic library cannot be
// loaded (e.g. no MLX backend built for this platform).
func SkipIfUnavailable(t *testing.T) {
	t.Helper()
	if _, err := testThread(); err != nil {
		t.Skipf("MLX not available: %v", err)
	}
}

// SkipHeavy skips a test dominated by MLX computation when that would run
// on the CPU under the race detector, which dominates the race job on CI's
// GPU-less macOS runners. The test still runs without -race and on GPUs.
func SkipHeavy(t testing.TB) {
	t.Helper()
	if !raceEnabled() {
		return
	}
	if _, err := testThread(); err != nil {
		t.Skipf("MLX not available: %v", err)
	}
	if !mlx.GPUIsAvailable() {
		t.Skip("skipping compute-heavy MLX test on CPU under the race detector")
	}
}

// raceEnabled reports whether the test binary was built with -race.
func raceEnabled() bool {
	build, ok := debug.ReadBuildInfo()
	if !ok {
		return false
	}
	for _, setting := range build.Settings {
		if setting.Key == "-race" {
			return true
		}
	}
	return false
}

// Run executes fn on the MLX thread shared by the package's test binary.
func Run(t *testing.T, fn func(*T)) {
	t.Helper()

	thread, err := testThread()
	if err != nil {
		t.Skipf("MLX not available: %v", err)
	}

	mlxthreadtest.Run(t, thread, fn)
}

// RunSubtest runs a named subtest on the shared MLX test thread.
func RunSubtest(t *testing.T, name string, fn func(*T)) {
	t.Helper()
	t.Run(name, func(t *testing.T) { Run(t, fn) })
}
