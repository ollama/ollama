package llm

import (
	"bytes"
	"errors"
	"io"
	"strings"
	"sync/atomic"
)

// StatusWriter is a writer that captures error messages from the llama runner process
type StatusWriter struct {
	out io.Writer
	// Subprocess wrappers may wire both stdout and stderr to the same
	// StatusWriter, and os/exec serializes Write calls in that case.
	lastErrMsg atomic.Value

	// outOfMemory counts the out-of-memory messages logged. A request compares
	// it with the count when it started, so parallel requests can't hide each
	// other's.
	outOfMemory atomic.Int64

	// gpuFailed is set when a GPU command runs out of memory on a Mac. Every
	// later request to that process fails too, so it stays set.
	gpuFailed atomic.Bool
}

// metalOutOfMemory is logged when a GPU command runs out of memory on a Mac.
const metalOutOfMemory = "kIOGPUCommandBufferCallbackErrorOutOfMemory"

const maxCapturedErrorBytes = 8 * 1024

func NewStatusWriter(out io.Writer) *StatusWriter {
	return &StatusWriter{
		out: out,
	}
}

func (w *StatusWriter) LastError() string {
	if w == nil {
		return ""
	}
	if v := w.lastErrMsg.Load(); v != nil {
		return v.(string)
	}
	return ""
}

// gpuError returns an error once the GPU has failed for good.
func (w *StatusWriter) gpuError() error {
	if w == nil || !w.gpuFailed.Load() {
		return nil
	}
	return errors.New("the GPU ran out of memory: " + metalOutOfMemory)
}

func (w *StatusWriter) outOfMemoryCount() int64 {
	if w == nil {
		return 0
	}
	return w.outOfMemory.Load()
}

// A previous allocation failure only affects later requests if the GPU failed for good.
func (w *StatusWriter) outOfMemorySince(count int64) bool {
	return w.outOfMemoryCount() > count || w.gpuError() != nil
}

// reset forgets earlier errors, for a new process.
func (w *StatusWriter) reset() {
	if w == nil {
		return
	}
	w.lastErrMsg.Store("")
	w.gpuFailed.Store(false)
}

func (w *StatusWriter) SetLastError(msg string) {
	if w == nil {
		return
	}
	w.lastErrMsg.Store(msg)
}

func (w *StatusWriter) AppendError(msg string) {
	if w == nil || msg == "" {
		return
	}

	if current := w.LastError(); current != "" {
		msg = current + "\n" + msg
	}

	if len(msg) > maxCapturedErrorBytes {
		msg = msg[len(msg)-maxCapturedErrorBytes:]
		if i := strings.IndexByte(msg, '\n'); i >= 0 {
			msg = msg[i+1:]
		}
	}

	w.SetLastError(msg)
}

// TODO - regex matching to detect errors like
// libcublasLt.so.11: cannot open shared object file: No such file or directory
// TODO - if we later see error lines split across multiple Write calls in real
// logs, add a small rolling buffer here to capture those fragments.

var errorPrefixes = []string{
	"mlx:",
	"MLX:",
	"panic:",
	"fatal error:",
	"error:",
	"Error:",
	"CUDA error",
	"ROCm error",
	"cudaMalloc failed",
	"\"ERR\"",
	"error loading model",
	"GGML_ASSERT",
	"Deepseek2 does not support K-shift",
	"signal arrived during cgo execution",
	"llama_init_from_model:",
}

var outOfMemorySubstrings = []string{
	"out of memory",
	"out of device memory",
	"cudaMalloc failed",
	"hipMalloc failed",
	"failed to allocate",
	"allocation failed",
	"[malloc] unable to allocate", // MLX
	"not enough memory",
	"insufficient memory",
	"vk_error_out_of_device_memory",
	"erroroutofmemory",
	"erroroutofdevicememory",
	// CUDA loads kernels on first use, which fails when Windows is out of memory
	"shared object initialization failed",
	// graph buffer reservation failures are memory exhaustion (llama.cpp
	// ggml_backend_sched_alloc_splits and the llama_context probe checks);
	// older llama.cpp surfaced these as "failed to allocate graph"
	"failed to reserve graph",
}

var recoverableOutOfMemorySubstrings = []string{
	"retrying without pipeline parallelism",
}

func IsOutOfMemory(err error) bool {
	if err == nil {
		return false
	}
	return IsOutOfMemoryMessage(err.Error())
}

func isRecoverableOutOfMemory(err error) bool {
	if err == nil {
		return false
	}
	return isRecoverableOutOfMemoryMessage(err.Error())
}

func IsOutOfMemoryMessage(msg string) bool {
	msg = strings.ToLower(msg)
	for _, needle := range outOfMemorySubstrings {
		if strings.Contains(msg, strings.ToLower(needle)) {
			return true
		}
	}
	return false
}

func isRecoverableOutOfMemoryMessage(msg string) bool {
	lastLine := lastNonEmptyLine(msg)
	if !IsOutOfMemoryMessage(lastLine) {
		return false
	}

	lastLine = strings.ToLower(lastLine)
	for _, needle := range recoverableOutOfMemorySubstrings {
		if strings.Contains(lastLine, strings.ToLower(needle)) {
			return true
		}
	}
	return false
}

func lastNonEmptyLine(msg string) string {
	lines := strings.Split(strings.TrimSpace(msg), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if line := strings.TrimSpace(lines[i]); line != "" {
			return line
		}
	}
	return ""
}

func (w *StatusWriter) Write(b []byte) (int, error) {
	for _, raw := range bytes.Split(b, []byte{'\n'}) {
		line := strings.TrimRight(string(raw), " \t\r")
		if line == "" {
			continue
		}

		if errMsg := statusErrorLine(line); errMsg != "" {
			w.AppendError(errMsg)
		}
		if IsOutOfMemoryMessage(line) {
			w.outOfMemory.Add(1)
		}
		if strings.Contains(line, metalOutOfMemory) {
			w.gpuFailed.Store(true)
		}
	}

	if w.out == nil {
		return len(b), nil
	}

	return w.out.Write(b)
}

func statusErrorLine(line string) string {
	errStart := -1
	errPrefix := ""
	for _, prefix := range errorPrefixes {
		if i := strings.Index(line, prefix); i >= 0 && (errStart < 0 || i < errStart) {
			errStart = i
			errPrefix = prefix
		}
	}

	if errStart >= 0 {
		return errPrefix + strings.TrimRight(line[errStart+len(errPrefix):], " \t\r")
	}

	if IsOutOfMemoryMessage(line) {
		return line
	}

	return ""
}
