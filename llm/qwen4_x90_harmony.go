//go:build harmonyos

package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/ml"
)

// Only the two ordered, digest-verified blobs installed by the model store are
// eligible. A new model tag, alias or a file in the working directory cannot
// select an arbitrary executable.
const (
	x90First   = "sha256-d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433"
	x90Second  = "sha256-419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
	x90Short   = 32768
	x90Long    = 262144
	x90MaxLine = 16 << 20
)

func x90Pair(first string, shards []string) bool {
	dir := filepath.Join(envconfig.Models(), "blobs")
	return len(shards) == 1 && first == filepath.Join(dir, x90First) && shards[0] == filepath.Join(dir, x90Second)
}

// IsQwen4X90 identifies the exact split checkpoint on HarmonyOS arm64.
func IsQwen4X90(first string, shards []string) bool {
	return runtime.GOARCH == "arm64" && len(shards) == 1 && x90Pair(first, shards) && !isEnvDisabled(os.Getenv("LLAMA_KIRIN_NPU"))
}

func x90Executable(numCtx int) (string, int, error) {
	self, err := os.Executable()
	if err != nil {
		return "", 0, err
	}
	return x90BundledExecutable(self, numCtx)
}

func x90BundledExecutable(self string, numCtx int) (string, int, error) {
	name, capacity := "ollama-qwen4-x90", x90Short
	if numCtx > x90Short {
		name, capacity = "ollama-qwen4-x90-long", x90Long
	}
	// Use only the sibling from the installed payload. Do not search PATH,
	// the model store or development builds under the working directory.
	exe := filepath.Join(filepath.Dir(self), "..", "lib", "ollama", name)
	st, err := os.Lstat(exe)
	if err != nil || !st.Mode().IsRegular() || st.Mode().Perm()&0111 == 0 {
		return "", 0, fmt.Errorf("required HarmonyOS runner %s is unavailable", name)
	}
	return exe, capacity, nil
}

func HasQwen4X90Runner() bool {
	if runtime.GOARCH != "arm64" {
		return false
	}
	_, _, err := x90Executable(x90Short)
	return err == nil
}

func NewQwen4X90(first string, shards []string, numCtx int) (LlamaServer, error) {
	if !IsQwen4X90(first, shards) {
		return nil, errors.New("unsupported Qwen4 X90 checkpoint")
	}
	for i, part := range []string{first, shards[0]} {
		st, err := os.Lstat(part)
		if err != nil || !st.Mode().IsRegular() || st.Size() != [2]int64{23664328800, 11520258240}[i] {
			return nil, fmt.Errorf("invalid Qwen4 X90 model shard %d", i+1)
		}
	}
	exe, capacity, err := x90Executable(numCtx)
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(exe, "--model", first, "--split", shards[0])
	// Inherit the core's process group for service shutdown. The runner only
	// needs its runtime libraries and local process environment.
	dir := filepath.Dir(exe)
	cmd.Env = []string{"LD_LIBRARY_PATH=" + strings.Join([]string{dir, filepath.Dir(dir)}, ":")}
	for _, k := range []string{"HOME", "TMPDIR", "LANG", "LC_ALL"} {
		if v, ok := os.LookupEnv(k); ok {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
	}
	return startX90(first, capacity, cmd)
}

type x90Server struct {
	path      string
	capacity  int
	cmd       *exec.Cmd
	in        io.WriteCloser
	out       *os.File
	lines     *bufio.Scanner
	slot      chan struct{}
	done      chan struct{}
	ready     atomic.Bool
	stopped   atomic.Bool
	closeOnce sync.Once
	closeErr  error
	memory    uint64
}

var _ LlamaServer = (*x90Server)(nil)

var (
	errX90Exited   = errors.New("Qwen4 X90 runner is unavailable")
	errX90Protocol = errors.New("unexpected Qwen4 X90 runner response")
)

func startX90(path string, capacity int, cmd *exec.Cmd) (*x90Server, error) {
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	// Own the read end independently of Wait so the child's last complete
	// reply is readable even if the child exits immediately after writing it.
	out, childOut, err := os.Pipe()
	if err != nil {
		in.Close()
		return nil, err
	}
	defer childOut.Close()
	cmd.Stdout = childOut
	if err := cmd.Start(); err != nil {
		in.Close()
		out.Close()
		return nil, fmt.Errorf("starting Qwen4 X90: %w", err)
	}
	s := &x90Server{
		path: path, capacity: capacity, cmd: cmd, in: in, out: out,
		lines: bufio.NewScanner(out), slot: make(chan struct{}, 1), done: make(chan struct{}),
	}
	s.lines.Buffer(make([]byte, 64<<10), 32<<20)
	go func() {
		_ = cmd.Wait()
		close(s.done)
	}()
	return s, nil
}

func (s *x90Server) ModelPath() string                              { return s.path }
func (s *x90Server) ContextLength() int                             { return s.capacity }
func (s *x90Server) Pid() int                                       { return s.cmd.Process.Pid }
func (s *x90Server) GetPort() int                                   { return 0 }
func (s *x90Server) GetDeviceInfos(context.Context) []ml.DeviceInfo { return nil }
func (s *x90Server) VRAMByGPU(ml.DeviceID) uint64                   { return 0 }
func (s *x90Server) MemorySize() (uint64, uint64)                   { return s.memory, 0 }

func (s *x90Server) HasExited() bool {
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}

func (s *x90Server) Ping(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.stopped.Load() || !s.ready.Load() || s.HasExited() {
		return errX90Exited
	}
	return nil
}

func (s *x90Server) WaitUntilRunning(ctx context.Context) error { return s.Ping(ctx) }

func (s *x90Server) Load(ctx context.Context, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	ctx, cancel := context.WithTimeout(ctx, envconfig.LoadTimeout())
	defer cancel()
	err := s.exchange(ctx, nil, func(r x90Reply) (bool, error) {
		if r.Type != "ready" || r.Protocol != 1 || r.Context != s.capacity {
			return false, errX90Protocol
		}
		s.memory = r.MemoryBytes
		if s.memory == 0 {
			// Count resident pages, not both files' combined sizes.
			if b, err := os.ReadFile(fmt.Sprintf("/proc/%d/statm", s.Pid())); err == nil {
				if fields := strings.Fields(string(b)); len(fields) >= 2 {
					pages, _ := strconv.ParseUint(fields[1], 10, 64)
					s.memory = pages * uint64(os.Getpagesize())
				}
			}
		}
		s.ready.Store(true)
		return true, nil
	})
	return nil, err
}

// Protocol 1 has no request IDs or cancel frame. A partially consumed exchange
// must never be reused by another request.
func (s *x90Server) abort() {
	s.stopped.Store(true)
	_ = s.cmd.Process.Kill()
	_ = s.out.Close()
}

func (s *x90Server) Close() error {
	s.closeOnce.Do(func() {
		s.stopped.Store(true)
		select {
		case <-s.done:
		case s.slot <- struct{}{}:
			if s.ready.Load() {
				_, _ = io.WriteString(s.in, "{\"type\":\"quit\"}\n")
			}
			<-s.slot
		default:
			s.abort()
		}
		_ = s.in.Close()
		select {
		case <-s.done:
		case <-time.After(3 * time.Second):
			s.abort()
			select {
			case <-s.done:
			case <-time.After(3 * time.Second):
				s.closeErr = errors.New("Qwen4 X90 runner did not exit")
			}
		}
		_ = s.out.Close()
	})
	return s.closeErr
}

type x90Reply struct {
	Type             string  `json:"type"`
	Protocol         int     `json:"protocol"`
	Context          int     `json:"context"`
	MemoryBytes      uint64  `json:"memory_bytes"`
	ID               *int    `json:"id"`
	Hex              *string `json:"hex"`
	Reason           string  `json:"reason"`
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	PromptNS         int64   `json:"prompt_ns"`
	DecodeNS         int64   `json:"decode_ns"`
	Tokens           []int   `json:"tokens"`
	Text             *string `json:"text"`
	Message          string  `json:"message"`
}

func (s *x90Server) exchange(ctx context.Context, request any, consume func(x90Reply) (bool, error)) (err error) {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-s.done:
		return errX90Exited
	case s.slot <- struct{}{}:
	}
	defer func() { <-s.slot }()
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.stopped.Load() || s.HasExited() || s.ready.Load() != (request != nil) {
		return errX90Exited
	}
	var body bytes.Buffer
	if request != nil {
		enc := json.NewEncoder(&body)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(request); err != nil {
			return err
		}
		// A partial oversized line would terminate the worker's input loop.
		if body.Len() > x90MaxLine {
			return api.StatusError{StatusCode: http.StatusRequestEntityTooLarge, ErrorMessage: "Qwen4 X90 request exceeds 16 MiB"}
		}
	}
	stopped := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		s.abort()
		close(stopped)
	})
	defer func() {
		if !stop() {
			<-stopped
			err = ctx.Err()
		}
	}()
	if request != nil {
		if _, err := body.WriteTo(s.in); err != nil {
			s.abort()
			return errX90Exited
		}
	}
	for s.lines.Scan() {
		var reply x90Reply
		if json.Unmarshal(s.lines.Bytes(), &reply) != nil {
			s.abort()
			return errX90Protocol
		}
		// Never log or forward raw runner output, diagnostics or prompt text.
		if reply.Type == "error" {
			switch reply.Message {
			case "Prompt outside supported context":
				return api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: fmt.Sprintf("Qwen4 X90 requires a nonempty prompt of at most %d tokens", s.capacity)}
			case "Malformed request", "Unsupported input":
				return api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "Qwen4 X90 requires valid text messages or token IDs"}
			case "Unable to initialize or run Qwen4 X90", "Expected the two Qwen4 35B UD-Q4_K_M shards":
				s.abort()
				return errX90Exited
			}
			return errors.New("Qwen4 X90 runner rejected the request")
		}
		finished, err := consume(reply)
		if err != nil {
			s.abort()
			return err
		}
		if finished {
			return nil
		}
	}
	s.abort()
	return errX90Exited
}

func x90Unsupported(feature string) error {
	return api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "Qwen4 X90 does not support " + feature}
}

func (s *x90Server) Embedding(context.Context, string) ([]float32, int, error) {
	return nil, 0, x90Unsupported("embeddings")
}

func (s *x90Server) Tokenize(ctx context.Context, content string) ([]int, error) {
	var tokens []int
	err := s.exchange(ctx, map[string]any{"type": "tokenize", "text": content}, func(r x90Reply) (bool, error) {
		if r.Type != "tokens" || r.Tokens == nil {
			return false, errX90Protocol
		}
		tokens = r.Tokens
		return true, nil
	})
	return tokens, err
}

func (s *x90Server) text(ctx context.Context, req any) (string, error) {
	var text string
	err := s.exchange(ctx, req, func(r x90Reply) (bool, error) {
		if r.Type != "text" || r.Text == nil {
			return false, errX90Protocol
		}
		text = *r.Text
		return true, nil
	})
	return text, err
}

func (s *x90Server) Detokenize(ctx context.Context, tokens []int) (string, error) {
	if tokens == nil {
		tokens = []int{}
	}
	return s.text(ctx, map[string]any{"type": "detokenize", "tokens": tokens})
}

type x90Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func x90Messages(req ChatRequest) ([]x90Message, error) {
	if len(req.Tools) > 0 {
		return nil, x90Unsupported("tools")
	}
	messages := make([]x90Message, len(req.Messages))
	for i, m := range req.Messages {
		if len(m.Images) > 0 || len(m.ToolCalls) > 0 || m.ToolCallID != "" || m.Role == "tool" {
			return nil, x90Unsupported("media or tool messages")
		}
		messages[i] = x90Message{Role: m.Role, Content: m.Content}
	}
	return messages, nil
}

func (s *x90Server) ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error) {
	msgs, err := x90Messages(req)
	if err != nil {
		return "", err
	}
	return s.text(ctx, map[string]any{"type": "template", "messages": msgs})
}

func (s *x90Server) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	msgs, err := x90Messages(req)
	if err != nil {
		return err
	}
	return s.generate(ctx, map[string]any{"type": "chat", "messages": msgs}, req.Options, req.Format, req.Logprobs, func(r CompletionResponse) {
		fn(ChatResponse{
			Message: api.Message{Role: "assistant", Content: r.Content}, Done: r.Done, DoneReason: r.DoneReason,
			PromptEvalCount: r.PromptEvalCount, PromptEvalDuration: r.PromptEvalDuration,
			EvalCount: r.EvalCount, EvalDuration: r.EvalDuration,
		})
	})
}

func (s *x90Server) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	if len(req.Media) > 0 {
		return x90Unsupported("media")
	}
	return s.generate(ctx, map[string]any{"type": "generate", "prompt": req.Prompt}, req.Options, req.Format, req.Logprobs, fn)
}

func (s *x90Server) generate(ctx context.Context, req map[string]any, opts *api.Options, format json.RawMessage, logprobs bool, fn func(CompletionResponse)) error {
	if logprobs || len(format) != 0 && string(format) != "null" && string(format) != `""` {
		return x90Unsupported("log probabilities or structured output")
	}
	var stops []string
	// Desktop chat leaves num_predict unset. Allow a document answer to
	// finish at EOS while keeping a finite ceiling on unattended generation.
	limit := 4096
	if opts != nil {
		if opts.NumPredict > 0 {
			limit = min(opts.NumPredict, s.capacity)
		}
		stops = opts.Stop
	}
	req["max_tokens"] = limit
	req["mode"] = 3
	if isEnvDisabled(os.Getenv("OLLAMA_QWEN4_MTP")) {
		req["mode"] = 0
	}
	var pending []byte
	var matched bool
	var done CompletionResponse
	err := s.exchange(ctx, req, func(r x90Reply) (bool, error) {
		switch r.Type {
		case "token":
			if r.ID == nil || *r.ID < 0 || r.Hex == nil {
				return false, errX90Protocol
			}
			part, err := hex.DecodeString(*r.Hex)
			if err != nil {
				return false, errX90Protocol
			}
			if !matched {
				pending = append(pending, part...)
				var chunk string
				chunk, pending, matched = x90Chunk(pending, stops)
				if chunk != "" {
					fn(CompletionResponse{Content: chunk})
				}
			}
			return false, nil
		case "done":
			if r.Reason != "stop" && r.Reason != "length" || r.PromptTokens < 0 || r.CompletionTokens < 0 || r.PromptNS < 0 || r.DecodeNS < 0 {
				return false, errX90Protocol
			}
			done = CompletionResponse{
				Content: strings.ToValidUTF8(string(pending), "\uFFFD"), Done: true,
				PromptEvalCount: r.PromptTokens, PromptEvalDuration: time.Duration(r.PromptNS),
				EvalCount: r.CompletionTokens, EvalDuration: time.Duration(r.DecodeNS),
			}
			if !matched && r.Reason == "length" {
				done.DoneReason = DoneReasonLength
			}
			return true, nil
		default:
			return false, errX90Protocol
		}
	})
	if err != nil {
		return err
	}
	// The generate handler calls Tokenize from its final callback. Release
	// the exchange slot before allowing this reentrant request.
	fn(done)
	return nil
}

// Hold partial UTF-8 and stop strings across token boundaries. After matching
// a stop, drain to the terminal frame so the same process remains usable.
func x90Chunk(buf []byte, stops []string) (string, []byte, bool) {
	cut, keep := len(buf), 0
	for _, stop := range stops {
		if stop == "" {
			continue
		}
		if i := bytes.Index(buf, []byte(stop)); i >= 0 {
			cut = min(cut, i)
		}
		for n := min(len(stop)-1, len(buf)); n > keep; n-- {
			if bytes.HasSuffix(buf, []byte(stop[:n])) {
				keep = n
				break
			}
		}
	}
	if cut != len(buf) {
		return strings.ToValidUTF8(string(buf[:cut]), "\uFFFD"), nil, true
	}
	end := 0
	for end < cut-keep && utf8.FullRune(buf[end:cut-keep]) {
		_, n := utf8.DecodeRune(buf[end : cut-keep])
		end += n
	}
	return strings.ToValidUTF8(string(buf[:end]), "\uFFFD"), buf[end:], false
}
