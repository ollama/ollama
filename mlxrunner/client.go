package mlxrunner

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"net"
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

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/types/model"
)

// Client wraps an MLX runner subprocess to implement llm.LlamaServer for LLM models.
type Client struct {
	port                int
	modelName           string
	contextLength       atomic.Int64
	softContextLength   int // recommended limit to avoid poor performance
	numCtxAuto          bool
	memory              atomic.Uint64
	embeddingDimensions atomic.Value // []int
	done                chan struct{}
	doneErr             error // valid after done is closed
	client              *http.Client
	status              *llm.StatusWriter
	mu                  sync.Mutex
	cmd                 *exec.Cmd
	stdin               io.WriteCloser
	closed              bool

	toolGrammarMu sync.Mutex
	// Most recently used source first.
	toolGrammars [4]toolGrammarSource
}

type toolGrammarSource struct {
	tag, text string
}

var runnerShutdownTimeout = 5 * time.Second

var ErrRuntimeUnavailable = errors.New("MLX runtime is not available")

// NewClient prepares a new MLX runner client for LLM models.
// The subprocess is not started until Load() is called.
func NewClient(modelName string, softContextLength int, numCtxAuto bool) (*Client, error) {
	if err := CheckRuntime(); err != nil {
		return nil, err
	}

	c := &Client{
		modelName:         modelName,
		softContextLength: softContextLength,
		numCtxAuto:        numCtxAuto,
		done:              make(chan struct{}),
		client:            http.DefaultClient,
	}

	modelManifest, err := manifest.ParseNamedManifest(model.ParseName(modelName))
	if err != nil {
		return nil, err
	}
	tensorBytes, err := modelGPUBytes(modelManifest)
	if err != nil {
		return nil, err
	}
	c.memory.Store(tensorBytes)

	return c, nil
}

// CheckRuntime reports whether an MLX dynamic library was loaded successfully.
func CheckRuntime() error {
	if _, err := mlx.LoadedLibraryPath(); err != nil {
		return fmt.Errorf("%w: %v", ErrRuntimeUnavailable, err)
	}
	return nil
}

// WaitUntilRunning waits for the subprocess to be ready.
func (c *Client) WaitUntilRunning(ctx context.Context) error {
	timeout := time.After(envconfig.LoadTimeout())
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-c.done:
			if msg := c.status.LastError(); msg != "" {
				return fmt.Errorf("mlx runner failed: %s (exit: %v)", msg, c.doneErr)
			}
			return fmt.Errorf("mlx runner exited unexpectedly: %w", c.doneErr)
		case <-timeout:
			if msg := c.status.LastError(); msg != "" {
				return fmt.Errorf("timeout waiting for mlx runner: %s", msg)
			}
			return errors.New("timeout waiting for mlx runner to start")
		case <-ticker.C:
			if err := c.Ping(ctx); err == nil {
				slog.Info("mlx runner is ready", "port", c.port)
				return nil
			}
		}
	}
}

type toolGrammarRequest struct {
	Model         string
	Layout        string
	Count         int
	Frames        *model.ToolCallFrames `json:",omitempty"`
	ThinkingClose []string              `json:",omitempty"`
}

type CompletionRequest struct {
	Prompt string
	Media  []llm.MediaData
	Format json.RawMessage
	// Grammar is a plain GBNF grammar.
	Grammar      string `json:"grammar,omitempty"`
	Options      api.Options
	Logprobs     bool
	TopLogprobs  int
	JSONDocument bool
	ToolGrammar  *toolGrammarRequest `json:",omitempty"`
}

type CompletionResponse struct {
	Content    string
	Done       bool
	DoneReason int

	PromptEvalCount       int
	PromptEvalCachedCount *int
	PromptEvalDuration    time.Duration
	EvalCount             int
	EvalDuration          time.Duration

	Logprobs []llm.Logprob

	ConstrainedToolCalls bool `json:",omitempty"`

	Error *api.StatusError
}

// Close asks the subprocess to stop, with a deadline for unresponsive runners.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.closed = true
	if c.cmd != nil && c.cmd.Process != nil {
		slog.Info("stopping mlx runner subprocess", "pid", c.cmd.Process.Pid)
		// EOF is a portable stop signal, including for Windows processes with
		// no console. It also notifies the runner when its parent exits.
		if c.stdin != nil {
			c.stdin.Close()
			c.stdin = nil
		}
		select {
		case <-c.done:
		case <-time.After(runnerShutdownTimeout):
			slog.Warn("mlx runner did not stop before deadline", "pid", c.cmd.Process.Pid)
			c.cmd.Process.Kill()
		}
		<-c.done
		c.cmd = nil
	}
	return nil
}

// requestGrammar returns the structural tag the runner decodes under: the
// API's format as a json_schema tag, behind the free thinking the response
// begins with when there is any.
func requestGrammar(req llm.CompletionRequest) json.RawMessage {
	if req.JSONDocument {
		return nil
	}
	schema := req.Format
	switch string(schema) {
	case ``, `null`, `""`:
		return nil
	case `"json"`:
		// The API documents "json" as producing a JSON object.
		schema = json.RawMessage(`{"type":"object"}`)
	}
	format := `{"type":"json_schema","json_schema":` + string(schema) + `}`
	if frames := req.FormatFrames; frames != nil {
		var elements []string
		if frames.ThinkingClose != "" {
			excludes := make([]string, len(frames.ThinkingExcludes))
			for i, marker := range frames.ThinkingExcludes {
				excludes[i] = jsonString(marker)
			}
			body := `{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]}`
			close := grammarLiteral(frames.ThinkingClose)
			if frames.ThinkingOpen == "" {
				elements = append(elements, body, close)
			} else {
				thought := grammarSequence(grammarLiteral(frames.ThinkingOpen), body, close)
				elements = append(elements, `{"type":"optional","content":`+thought+`}`)
			}
		}
		format = grammarSequence(append(elements, grammarLiteral(frames.ContentOpen), format)...)
	} else if len(req.ThinkingClose) > 0 {
		excludes := make([]string, len(req.ThinkingClose))
		closings := make([]string, len(req.ThinkingClose))
		for i, closing := range req.ThinkingClose {
			excludes[i] = jsonString(closing)
			closings[i] = `{"type":"const_string","value":` + excludes[i] + `}`
		}
		closing := closings[0]
		if len(closings) > 1 {
			closing = `{"type":"or","elements":[` + strings.Join(closings, ",") + `]}`
		}
		// The tail is optional so EOS stays legal mid-thinking.
		format = `{"type":"sequence","elements":[{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]},` +
			`{"type":"optional","content":{"type":"sequence","elements":[` + closing + `,` + format + `]}}]}`
	}
	return json.RawMessage(`{"type":"structural_tag","format":` + format + `}`)
}

func grammarLiteral(text string) string {
	return `{"type":"const_string","value":` + jsonString(text) + `}`
}

func grammarSequence(elements ...string) string {
	return `{"type":"sequence","elements":[` + strings.Join(elements, ",") + `]}`
}

// jsonString quotes s without escaping the HTML characters tags carry.
func jsonString(s string) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(s)
	return strings.TrimSuffix(b.String(), "\n")
}

// prepareToolGBNF caches the format for the request's wire layout and thinking
// mode. The complete tool catalog never participates in this cache.
func (c *Client) prepareToolGBNF(ctx context.Context, tag json.RawMessage, tools *toolGrammarRequest) (string, error) {
	c.toolGrammarMu.Lock()
	defer c.toolGrammarMu.Unlock()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	source := string(tag)
	for i, entry := range c.toolGrammars {
		if entry.text != "" && entry.tag == source {
			copy(c.toolGrammars[1:i+1], c.toolGrammars[:i])
			c.toolGrammars[0] = entry
			return entry.text, nil
		}
	}
	source, err := parseGrammarInput(tag, true)
	if err != nil || source == "" {
		slog.Debug("tool call grammar validation failed", "model", tools.Model, "layout", tools.Layout, "error", err)
		return "", nil
	}
	library, err := mlx.LoadedLibraryPath()
	if err != nil {
		slog.Warn("tool calls cannot be constrained because xgrammar is unavailable")
		return "", nil
	}
	text, err := xgrammar.ToolCallGBNF(filepath.Dir(library), source, maxGrammarBytes)
	if errors.Is(err, xgrammar.ErrToolGrammarUnavailable) {
		slog.Warn("tool calls cannot be constrained because xgrammar is unavailable")
		return "", nil
	}
	if err != nil || text == "" {
		slog.Debug("tool call grammar conversion failed", "model", tools.Model, "layout", tools.Layout, "error", err)
		return "", nil
	}
	copy(c.toolGrammars[1:], c.toolGrammars[:])
	c.toolGrammars[0] = toolGrammarSource{tag: source, text: text}
	return text, nil
}

func (c *Client) prepareToolFormat(ctx context.Context, tools *toolGrammarRequest) (string, error) {
	frames := tools.Frames
	if len(frames.Calls) == 0 || frames.Open == "" {
		return "", nil
	}
	if frames.Calls[0].Style != "gemma" {
		return c.prepareToolGBNF(ctx, toolFormatGrammar(frames, tools.ThinkingClose), tools)
	}
	text, err := gemmaToolFormatGBNF(frames, tools.ThinkingClose)
	if err != nil {
		slog.Debug("tool call grammar conversion failed", "model", tools.Model, "layout", tools.Layout, "error", err)
		return "", nil
	}
	return text, nil
}

func (c *Client) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	creq := CompletionRequest{
		Prompt:       req.Prompt,
		Media:        req.Media,
		Format:       requestGrammar(req),
		Logprobs:     req.Logprobs,
		TopLogprobs:  req.TopLogprobs,
		JSONDocument: req.JSONDocument,
	}
	if grammar := req.ToolGrammar; grammar != nil && grammar.Frames != nil && !req.JSONDocument && creq.Format == nil {
		metadata := &toolGrammarRequest{
			Model: c.modelName, Layout: grammar.Layout, Count: len(grammar.Frames.Calls),
			Frames: grammar.Frames, ThinkingClose: req.ThinkingClose,
		}
		var err error
		creq.Grammar, err = c.prepareToolFormat(ctx, metadata)
		if err != nil {
			return err
		}
		if creq.Grammar != "" {
			creq.ToolGrammar = metadata
		}
	}
	if req.Options != nil {
		creq.Options = *req.Options
	}

	body, err := json.Marshal(creq)
	if err != nil {
		return err
	}

	httpURL := fmt.Sprintf("http://127.0.0.1:%d/completion", c.port)
	httpReq, err := http.NewRequestWithContext(ctx, "POST", httpURL, strings.NewReader(string(body)))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(httpReq)
	if err != nil {
		if errMsg := c.status.LastError(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: strings.TrimSpace(string(respBody))}
	}

	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		var raw CompletionResponse
		if err := json.Unmarshal(scanner.Bytes(), &raw); err != nil {
			slog.Debug("mlx response parse error", "error", err, "line", string(scanner.Bytes()))
			continue
		}

		if raw.Error != nil {
			return *raw.Error
		}

		cresp := llm.CompletionResponse{
			Content:               raw.Content,
			Done:                  raw.Done,
			DoneReason:            llm.DoneReason(raw.DoneReason),
			PromptEvalCount:       raw.PromptEvalCount,
			PromptEvalCachedCount: raw.PromptEvalCachedCount,
			PromptEvalDuration:    raw.PromptEvalDuration,
			EvalCount:             raw.EvalCount,
			EvalDuration:          raw.EvalDuration,
			Logprobs:              raw.Logprobs,
			ConstrainedToolCalls:  raw.ConstrainedToolCalls,
		}

		fn(cresp)
		if cresp.Done {
			return nil
		}
	}

	if err := ctx.Err(); err != nil {
		return err
	}
	if err := scanner.Err(); err != nil {
		if errMsg := c.status.LastError(); errMsg != "" {
			return fmt.Errorf("mlx runner failed: %s", errMsg)
		}
		return err
	}
	return fmt.Errorf("mlx runner stream ended without a final response: %w", io.ErrUnexpectedEOF)
}

func (c *Client) Chat(ctx context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
	return errors.New("MLX runner does not support native llama-server chat")
}

func (c *Client) ApplyChatTemplate(ctx context.Context, req llm.ChatRequest) (string, error) {
	return "", errors.New("MLX runner does not support native llama-server chat templates")
}

func (c *Client) ContextLength() int {
	return int(c.contextLength.Load())
}

func (c *Client) reportedContextLength(modelContextLength int) int {
	if c.softContextLength > 0 && (modelContextLength == 0 || c.softContextLength < modelContextLength) {
		return c.softContextLength
	}
	return modelContextLength
}

func (c *Client) parallelContextHint() int {
	// The VRAM-tier default is a soft limit. Only an explicitly configured
	// context should reduce the per-slot memory projection.
	if c.numCtxAuto {
		return 0
	}
	return c.softContextLength
}

// Detokenize implements llm.LlamaServer.
func (c *Client) Detokenize(ctx context.Context, tokens []int) (string, error) {
	ids32 := make([]int32, len(tokens))
	for i, t := range tokens {
		ids32[i] = int32(t)
	}
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(ids32); err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, "POST",
		fmt.Sprintf("http://127.0.0.1:%d/v1/detokenize", c.port), &buf)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return "", api.StatusError{
			StatusCode:   resp.StatusCode,
			ErrorMessage: strings.TrimSpace(string(body)),
		}
	}

	var s string
	if err := json.NewDecoder(resp.Body).Decode(&s); err != nil {
		return "", err
	}
	return s, nil
}

func (c *Client) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	wire := embedWireRequest{Content: input}
	for _, blob := range media {
		wire.Media = append(wire.Media, base64.StdEncoding.EncodeToString(blob))
	}

	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(wire); err != nil {
		return nil, 0, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST",
		fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", c.port), &buf)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, 0, api.StatusError{
			StatusCode:   resp.StatusCode,
			ErrorMessage: strings.TrimSpace(string(body)),
		}
	}

	var er embedWireResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		return nil, 0, err
	}
	return er.Embedding, er.PromptEvalCount, nil
}

// GetDeviceInfos implements llm.LlamaServer.
func (c *Client) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	return nil
}

// GetPort implements llm.LlamaServer.
func (c *Client) GetPort() int {
	return c.port
}

// HasExited implements llm.LlamaServer.
func (c *Client) HasExited() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// Load checks whether the model fits in GPU memory and starts the subprocess.
func (c *Client) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	if len(gpus) > 0 {
		modelSize := c.memory.Load()
		// We currently only use the first GPU with MLX
		available := gpus[0].FreeMemory
		if requireFull && gpus[0].Integrated && systemInfo.FreeMemory > 0 && systemInfo.FreeMemory < available {
			available = systemInfo.FreeMemory
		}
		overhead := gpus[0].MinimumMemory() + envconfig.GpuOverhead()
		if available > overhead {
			available -= overhead
		} else {
			available = 0
		}

		if modelSize > available {
			if requireFull {
				return nil, llm.ErrLoadRequiredFull
			}
			return nil, fmt.Errorf("model requires %s but only %s are available (after %s overhead)", format.HumanBytes2(modelSize), format.HumanBytes2(available), format.HumanBytes2(overhead))
		}
	}

	// Find a free port
	port := 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		if l, err := net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		port = rand.Intn(65535-49152) + 49152
	}
	c.port = port

	// Get the current executable path
	exe, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("unable to lookup executable path: %w", err)
	}
	if eval, err := filepath.EvalSymlinks(exe); err == nil {
		exe = eval
	}

	// Spawn subprocess: ollama runner --model <name> --port <port>
	cmd := exec.Command(exe, "runner", "--model", c.modelName, "--port", strconv.Itoa(port), "--ctx-size", strconv.Itoa(c.parallelContextHint()), "--parent-pipe")
	cmd.Env = os.Environ()
	loadedLibraryPath, err := mlx.LoadedLibraryPath()
	if err != nil {
		return nil, fmt.Errorf("unable to determine loaded MLX library path: %w", err)
	}

	// Keep Metal weights resident between requests until MLX fixes idle eviction.
	if runtime.GOOS == "darwin" {
		if _, ok := os.LookupEnv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"); !ok {
			setEnv(cmd, "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
		}
	}

	// Cache JIT-compiled custom CUDA kernels on disk so later runner processes
	// skip recompiling them. MLX reads this through its config layer, which
	// consults the environment, so the runner subprocess must carry it.
	if runtime.GOOS != "darwin" {
		if _, ok := os.LookupEnv("MLX_CUDA_CACHE_CUSTOM_KERNELS"); !ok {
			setEnv(cmd, "MLX_CUDA_CACHE_CUSTOM_KERNELS", "1")
		}
	}

	// Set library path environment variable for MLX libraries
	// Linux: LD_LIBRARY_PATH, Windows: PATH
	var libPathEnvVar string
	switch runtime.GOOS {
	case "linux":
		libPathEnvVar = "LD_LIBRARY_PATH"
	case "windows":
		libPathEnvVar = "PATH"
	}

	if libPathEnvVar != "" {
		libraryPaths := mlx.LibraryPathsForLoadedLibrary(loadedLibraryPath)
		pathEnvVal := libraryPathEnv(libraryPaths, os.Getenv(libPathEnvVar))

		found := false
		for i := range cmd.Env {
			envName := cmd.Env[i]
			if runtime.GOOS == "windows" {
				envName = strings.ToUpper(envName)
			}
			if strings.HasPrefix(envName, libPathEnvVar+"=") {
				cmd.Env[i] = libPathEnvVar + "=" + pathEnvVal
				found = true
				break
			}
		}
		if !found {
			cmd.Env = append(cmd.Env, libPathEnvVar+"="+pathEnvVal)
		}
		slog.Debug("mlx subprocess library path", libPathEnvVar, pathEnvVal)
	}

	// Point MLX's JIT compiler at our bundled CUDA runtime headers.
	// MLX resolves headers via $CUDA_PATH/include/*.h (and checks CUDA_HOME first).
	// Always use bundled headers to avoid version mismatches with any
	// system-installed CUDA toolkit.
	if cudaPath, ok := mlx.CUDAToolkitDirForLoadedLibrary(loadedLibraryPath); ok {
		setEnv(cmd, "CUDA_PATH", cudaPath)
		setEnv(cmd, "CUDA_HOME", cudaPath)
		slog.Debug("mlx subprocess CUDA headers", "CUDA_PATH", cudaPath)
	}

	status := llm.NewStatusWriter(os.Stderr)
	// os/exec serializes Write calls when shared, which keeps the status writer
	// from seeing concurrent stdout/stderr fragments.
	cmd.Stdout = status
	cmd.Stderr = status

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, errors.New("mlx runner client is closed")
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("create mlx runner control pipe: %w", err)
	}

	c.status = status
	slog.Info("starting mlx runner subprocess", "model", c.modelName, "port", c.port)
	if err := cmd.Start(); err != nil {
		stdin.Close()
		return nil, fmt.Errorf("failed to start mlx runner: %w", err)
	}
	if err := llm.AddRunnerToJob(cmd.Process.Pid); err != nil {
		stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("assign mlx runner to runner job: %w", err)
	}
	c.cmd = cmd
	c.stdin = stdin

	// Reap subprocess when it exits
	go func() {
		c.doneErr = cmd.Wait()
		close(c.done)
	}()

	return nil, nil
}

// ModelPath implements llm.LlamaServer.
func (c *Client) ModelPath() string {
	return c.modelName
}

// Pid implements llm.LlamaServer.
func (c *Client) Pid() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd != nil && c.cmd.Process != nil {
		return c.cmd.Process.Pid
	}
	return -1
}

type statusResponse struct {
	Status        int
	Progress      int
	ContextLength int
	Memory        uint64

	// EmbeddingDimensions lists the model's trained matryoshka truncation
	// sizes, when it declares any.
	EmbeddingDimensions []int
}

// EmbeddingDimensions returns the runner's declared matryoshka set, cached
// from the last successful status response. Empty when the runner doesn't
// advertise one.
func (c *Client) EmbeddingDimensions() []int {
	if v := c.embeddingDimensions.Load(); v != nil {
		return v.([]int)
	}
	return nil
}

// Ping implements llm.LlamaServer.
func (c *Client) Ping(ctx context.Context) error {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/status", c.port)
	req, err := http.NewRequestWithContext(ctx, "GET", reqURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health check failed: %d", resp.StatusCode)
	}

	var status statusResponse
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		return err
	}

	c.contextLength.Store(int64(c.reportedContextLength(status.ContextLength)))
	c.memory.Store(status.Memory)
	c.embeddingDimensions.Store(status.EmbeddingDimensions)

	return nil
}

// Tokenize implements llm.LlamaServer.
func (c *Client) Tokenize(ctx context.Context, content string) ([]int, error) {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/tokenize", c.port)
	req, err := http.NewRequestWithContext(ctx, "POST", reqURL, strings.NewReader(content))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "text/plain")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, err
		}
		return nil, api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: strings.TrimSpace(string(body))}
	}

	var tokens []int
	if err := json.NewDecoder(resp.Body).Decode(&tokens); err != nil {
		return nil, err
	}

	return tokens, nil
}

func (c *Client) currentMemory() uint64 {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	c.Ping(ctx) //nolint:errcheck
	return c.memory.Load()
}

// MemorySize implements llm.LlamaServer.
func (c *Client) MemorySize() (total, vram uint64) {
	mem := c.currentMemory()
	return mem, mem
}

// VRAMByGPU implements llm.LlamaServer.
func (c *Client) VRAMByGPU(id ml.DeviceID) uint64 {
	return c.currentMemory()
}

var _ llm.LlamaServer = (*Client)(nil)

// setEnv sets or replaces an environment variable in cmd.Env.
func setEnv(cmd *exec.Cmd, key, value string) {
	entry := key + "=" + value
	prefix := strings.ToUpper(key + "=")
	for i, e := range cmd.Env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			cmd.Env[i] = entry
			return
		}
	}
	cmd.Env = append(cmd.Env, entry)
}

func libraryPathEnv(preferred []string, existing string) string {
	var paths []string
	seen := map[string]bool{}
	add := func(path string) {
		if path == "" {
			return
		}
		path = filepath.Clean(path)
		key := path
		if runtime.GOOS == "windows" {
			key = strings.ToUpper(key)
		}
		if !seen[key] {
			seen[key] = true
			paths = append(paths, path)
		}
	}

	for _, path := range preferred {
		add(path)
	}
	for _, path := range filepath.SplitList(existing) {
		add(path)
	}

	return strings.Join(paths, string(filepath.ListSeparator))
}
