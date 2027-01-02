package mlx

import (
	"errors"
	"testing"
	"unsafe"
)

// A Metal watchdog failure as mlx-c reports it.
const watchdogMessage = "[METAL] Command buffer execution failed: Impacting Interactivity " +
	"(0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity). " +
	"at /Users/runner/work/ollama/ollama/build/darwin-sources/_deps/mlx-c-src/mlx/c/transforms.cpp:73"

// setLastError stands in for MLX's error handler.
func setLastError(msg string) {
	buf := unsafe.Slice((*byte)(unsafe.Pointer(errBuf)), 1024)
	n := copy(buf[:len(buf)-1], msg)
	buf[n] = 0
}

func TestCommandBufferFailureIsTyped(t *testing.T) {
	setLastError(watchdogMessage)
	err := lastError()
	var failure *CommandBufferError
	if !errors.As(err, &failure) {
		t.Fatalf("lastError() = %T %v, want *CommandBufferError", err, err)
	}
	if got, want := err.Error(), "mlx: "+watchdogMessage; got != want {
		t.Fatalf("message = %q, want %q", got, want)
	}
	if err := lastError(); err != nil {
		t.Fatalf("error not consumed: %v", err)
	}

	// mlxError wraps a message left by an earlier unchecked call.
	if !errors.As(errors.Join(errors.New("context"), newError(watchdogMessage)), &failure) {
		t.Fatal("wrapped command buffer failure is not recognized")
	}
}

func TestOtherErrorsAreNotCommandBufferFailures(t *testing.T) {
	setLastError("[metal::Device] Unable to load kernel foo")
	err := lastError()
	var failure *CommandBufferError
	if err == nil || errors.As(err, &failure) {
		t.Fatalf("lastError() = %T %v, want a plain error", err, err)
	}
}
