// llama_server.go wraps the llama-server binary as a subprocess
//
// Ollama uses two chat paths with llama-server. Models with explicit Ollama
// renderers/parsers, Harmony handling, MLX, or an enabled Go TEMPLATE layer
// still render prompts in Go and call /completion. Other GGUF chat models use
// llama-server's chat_template handling through /v1/chat/completions.
//
// For structured output, a JSON schema is passed to llama-server via its
// json_schema field and the "json" format as a builtin grammar via the grammar
// field. A format that applies after a response's thinking is sent as a
// grammar built around the GBNF llama-server itself derives from the schema.
//
// llama-server auto-detects GPU layers (-ngl), thread count (-t), and flash
// attention (--flash-attn).
package llm

import (
	"bufio"
	"bytes"
	"container/list"
	"context"
	crand "crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"log/slog"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/image/webp"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/internal/metrics"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/errtypes"
)

var grammarJSON = `
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::=
  "{" ws (
         string ":" ws value
    ("," ws string ":" ws value)*
  )? ws "}"
array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? ws "]"
string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) # escapes
  )* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
# Optional space: by convention, applied in this grammar after literal chars when allowed
ws ::= ([ \t\n] ws)?
`

// DefaultEmbeddingNumBatch is the default NumBatch used for embedding models
// when neither the model nor the request specifies num_batch.
const (
	DefaultEmbeddingNumBatch             = 2048
	openEndedGenerationContextMultiplier = 10
)

const (
	llamaArgFitTargetEnv = "LLAMA_ARG_FIT_TARGET"
	bytesPerMiB          = 1 << 20

	// mmprojOffloadHeadroom leaves 1 GiB for backend buffers beyond projector weights.
	mmprojOffloadHeadroom = 1 << 30
)

// LlamaServerBatch resolves the batch size and extra memory allowance used
// when deciding whether to load a model alongside other models.
func LlamaServerBatch(f *gguf.Model, opts api.Options, completion bool) (int, uint64) {
	batch := opts.NumBatch
	// These decision heads read the whole prompt without a KV cache, so the
	// physical batch must hold the entire effective context.
	wholePrompt := f.KV().Uint("decision.block_count") > 0
	if wholePrompt {
		batch = opts.NumCtx
		if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 {
			batch = min(batch, trainCtx)
		}
	}
	if !completion && !wholePrompt {
		return batch, 0
	}
	return batch, LlamaServerBatchMemory(batch)
}

// LlamaServerBatchMemory is the conservative extra memory allowance for a
// generation or whole-prompt decision batch above the default batch size.
func LlamaServerBatchMemory(batch int) uint64 {
	switch {
	case batch >= 2048:
		return 2 << 30
	case batch >= 1024:
		return 768 << 20
	default:
		return 0
	}
}

func boundedNumPredict(numPredict, numCtx int) int {
	if numCtx <= 0 {
		return numPredict
	}
	// Ollama's default num_predict=-1 means "generate until a stop condition".
	// llama-server still needs a finite request budget, so keep open-ended
	// generations bounded while allowing several full context windows.
	limit := openEndedGenerationContextMultiplier * numCtx
	if numPredict < 0 || numPredict > limit {
		return limit
	}
	return numPredict
}

// llamaServerRepeatLastN maps Ollama's repeat_last_n=-1 (the whole context)
// to the context size; llama-server rejects negative values.
func llamaServerRepeatLastN(repeatLastN, numCtx int) int {
	if repeatLastN < 0 {
		return numCtx
	}
	return repeatLastN
}

// llamaServerRunner wraps an upstream llama-server process and implements the LlamaServer interface.
// It communicates with llama-server over HTTP.
type llamaServerRunner struct {
	port               int
	cmd                *exec.Cmd
	done               chan struct{}
	doneErr            error
	client             *http.Client
	memoryMu           sync.RWMutex
	memTotal           uint64 // actual total buffer size parsed from llama-server logs (bytes)
	memGPU             uint64 // actual GPU buffer size parsed from llama-server logs (bytes)
	memAuxCPU          uint64 // CPU draft and projector allocations independent of text layer placement
	memModelFileBacked uint64 // model weight bytes whose buffers mirror the on-disk file (mmap views + direct device copies); excludes repacked copies like CPU_REPACK
	memCPUMappedModel  uint64 // model weight bytes in mmap-backed CPU buffers (e.g. CPU_Mapped), parsed from llama-server logs
	gpuLayers          uint64 // model layers loaded on GPU, parsed from llama-server logs
	gpuLayerOverflow   int    // number of GPU-selected layers partially overflowed to CPU
	status             *StatusWriter
	options            api.Options
	modelPath          string
	// mediaMarker must match the LLAMA_MEDIA_MARKER value passed to llama-server.
	// llama.cpp randomizes this by default; Ollama renders stable [img-N] markers
	// and rewrites them before forwarding the request.
	mediaMarker string

	// Per-device VRAM tracking, populated from llama-server log parsing.
	// Keys are device names from llama-server output (e.g., "CUDA0", "ROCm0", "MTL0").
	vramByDevice map[string]uint64

	// System-reported free VRAM per device at model load time, parsed from
	// "using device CUDA0 ... - 15221 MiB free" log lines. This reflects
	// real system state including external VRAM consumers (on platforms where
	// the GPU driver reports accurately). Keys match vramByDevice (e.g., "CUDA0").
	systemFreeAtLoad map[string]uint64

	// gpus is the list of GPU devices assigned to this runner at creation time,
	// used to map DeviceIDs to device names for VRAMByGPU lookups.
	gpus []ml.DeviceInfo

	metadata      *gguf.Model
	totalLayers   uint64 // maximum offloadable model layers
	loadStart     time.Time
	loadActivity  atomic.Int64
	loadTracking  atomic.Bool
	rawEmbeddings bool
	splitDirs     []string

	sem *semaphore.Weighted

	launch                  llamaServerLaunchConfig
	mmprojOffloadOOMRetried bool

	specialOnce sync.Once
	special     *specialTokens
}

type llamaServerLaunchConfig struct {
	modelPath            string
	modelArch            string
	draftType            string
	projectors           []string
	mmprojMemory         uint64
	modelLayers          uint64
	adapters             []string
	opts                 api.Options
	numParallel          int
	kvCacheType          string
	embedding            bool
	decision             bool
	config               LlamaServerConfig
	gpus                 []ml.DeviceInfo
	gpuLibs              []string
	extraEnvs            map[string]string
	forceNoMMProjOffload bool
}

func newLlamaServerHTTPClient() *http.Client {
	return &http.Client{
		Transport: &http.Transport{
			DisableKeepAlives: true,
			Proxy:             nil,
		},
	}
}

var defaultLlamaServerHTTPClient = newLlamaServerHTTPClient()

func (s *llamaServerRunner) httpClient() *http.Client {
	if s.client != nil {
		return s.client
	}
	return defaultLlamaServerHTTPClient
}

func (s *llamaServerRunner) ModelPath() string {
	return s.modelPath
}

func (s *llamaServerRunner) Pid() int {
	if s.cmd != nil && s.cmd.Process != nil {
		return s.cmd.Process.Pid
	}
	return 0
}

func (s *llamaServerRunner) GetPort() int {
	return s.port
}

func (s *llamaServerRunner) HasExited() bool {
	return s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0
}

func (s *llamaServerRunner) llamaServerMediaMarker() string {
	if s.mediaMarker != "" {
		return s.mediaMarker
	}
	return "<__media__>"
}

func newLlamaServerMediaMarker() string {
	var b [16]byte
	if _, err := crand.Read(b[:]); err == nil {
		return fmt.Sprintf("<__ollama_media_%x__>", b)
	}

	return fmt.Sprintf("<__ollama_media_%d_%d__>", time.Now().UnixNano(), rand.Int63())
}

func (s *llamaServerRunner) completionPrompt(prompt, leadingBOS string) string {
	if s.tokenizerAddsBOS() {
		if leadingBOS != "" && strings.HasPrefix(prompt, leadingBOS) {
			return strings.TrimPrefix(prompt, leadingBOS)
		}

		if strings.HasPrefix(prompt, "<bos>") {
			return strings.TrimPrefix(prompt, "<bos>")
		}
	}

	return prompt
}

func (s *llamaServerRunner) tokenizerAddsBOS() bool {
	if s.metadata == nil {
		return false
	}

	kv := s.metadata.KV()

	// llama.cpp forces add_bos on for Gemma4 at load time, even for GGUFs
	// whose tokenizer.ggml.add_bos_token metadata is explicitly false. Some
	// GGUFs omit tokenizer.ggml.pre and are still treated as Gemma4 from
	// tokenizer.ggml.model.
	if kv.String("tokenizer.ggml.pre") == "gemma4" || kv.String("tokenizer.ggml.model") == "gemma4" {
		return true
	}

	// Elsewhere an explicit add_bos_token wins; the lfm2 pre-tokenizer only
	// changes llama.cpp's default when the GGUF does not set it.
	if kv.Has("tokenizer.ggml.add_bos_token") {
		return kv.Bool("tokenizer.ggml.add_bos_token")
	}
	return kv.String("tokenizer.ggml.pre") == "lfm2"
}

func (s *llamaServerRunner) completionPromptForRequest(ctx context.Context, req CompletionRequest) (any, error) {
	text := s.completionPrompt(req.Prompt, req.LeadingBOS)
	var prompt any = text
	if len(req.Media) == 0 {
		segmented, err := s.segmentedPrompt(ctx, req.Prompt, req.Segments, len(req.Prompt)-len(text))
		if err != nil {
			return nil, err
		}
		if segmented != nil {
			prompt = segmented
		}
	}
	noShift := s.requestDisablesShift(req.Shift)
	if !noShift && (!req.Truncate || len(req.Media) > 0 || s.options.NumCtx <= 1 || len(text) < s.options.NumCtx) {
		return prompt, nil
	}

	tokens, err := s.tokenize(ctx, prompt, true)
	if err != nil {
		return nil, err
	}

	if noShift {
		req.Options.NumPredict, err = noShiftNumPredict(req.Options.NumPredict, s.options.NumCtx, len(tokens))
		return tokens, err
	}

	fullPromptLimit := s.options.NumCtx - 1
	if len(tokens) <= fullPromptLimit {
		return prompt, nil
	}

	if !s.launch.config.ContextShift || !req.Shift {
		return nil, errtypes.PromptTooLongError{PromptTokens: len(tokens), ContextLength: s.options.NumCtx, Message: promptTooLongMessage}
	}

	nKeep := req.Options.NumKeep
	if nKeep < 0 {
		nKeep = len(tokens)
	}
	if s.tokenizerAddsBOS() {
		nKeep++
	}
	nKeep = min(nKeep, fullPromptLimit)

	limit := contextShiftPromptLimit(s.options.NumCtx, nKeep)
	discard := len(tokens) - limit
	truncated := make([]int, 0, limit)
	truncated = append(truncated, tokens[:nKeep]...)
	truncated = append(truncated, tokens[nKeep+discard:]...)

	slog.Warn("truncating input prompt", "limit", limit, "prompt", len(tokens), "keep", nKeep, "new", len(truncated))
	return truncated, nil
}

// segmentedPrompt returns the prompt as llama-server's mixed list: markup as
// text, content as the token IDs of its plain text. skip is the number of
// leading bytes completionPrompt dropped. It returns nil if no segment is
// content or the segments don't join to full.
func (s *llamaServerRunner) segmentedPrompt(ctx context.Context, full string, segments []PromptSegment, skip int) ([]any, error) {
	if !slices.ContainsFunc(segments, func(seg PromptSegment) bool { return seg.Content || seg.Tokens != nil }) {
		return nil, nil
	}
	var joined strings.Builder
	for _, seg := range segments {
		joined.WriteString(seg.Text)
	}
	if joined.String() != full {
		slog.Warn("prompt segments do not match the prompt; tokenizing it whole")
		return nil, nil
	}
	// Message text that spells no special token tokenizes the same either way.
	hasTokens := slices.ContainsFunc(segments, func(seg PromptSegment) bool { return seg.Tokens != nil })
	if special := s.specials(); !hasTokens && special != nil && !special.overlapsContent(segments) {
		return nil, nil
	}
	cut := make([]PromptSegment, 0, len(segments))
	var texts []string
	// Given IDs that cover the leading BOS text already hold the BOS.
	givenBOS := false
	for _, seg := range segments {
		n := min(skip, len(seg.Text))
		if n > 0 && seg.Tokens != nil {
			if n != skip {
				slog.Warn("leading BOS falls in prompt token IDs; tokenizing the prompt whole")
				return nil, nil
			}
			givenBOS = true
		}
		skip -= n
		if seg.Text = seg.Text[n:]; seg.Text == "" && seg.Tokens == nil {
			continue
		}
		cut = append(cut, seg)
		if seg.Content && seg.Tokens == nil {
			texts = append(texts, seg.Text)
		}
	}
	ids, err := s.tokenizeTexts(ctx, texts)
	if err != nil {
		return nil, err
	}
	var prompt []any
	for _, seg := range cut {
		if seg.Tokens != nil {
			for _, id := range seg.Tokens {
				prompt = append(prompt, id)
			}
			continue
		}
		if !seg.Content {
			prompt = append(prompt, seg.Text)
			continue
		}
		for _, id := range ids[0] {
			prompt = append(prompt, id)
		}
		ids = ids[1:]
	}
	// llama-server adds BOS only to a prompt that starts with text.
	if len(prompt) > 0 && !givenBOS {
		if _, ok := prompt[0].(string); !ok {
			prompt = append([]any{""}, prompt...)
		}
	}
	return prompt, nil
}

// requestDisablesShift reports whether a shift:false request must be enforced
// here because the runner was launched with context shift. llama-server
// disables context shift whenever a projector is loaded, so those runners
// (and the media prompts only they accept) never need it.
func (s *llamaServerRunner) requestDisablesShift(shift bool) bool {
	return s.launch.config.ContextShift && len(s.launch.projectors) == 0 && !shift && s.options.NumCtx > 1
}

// noShiftNumPredict caps numPredict so generation stops when the context is
// full, before llama-server would shift.
func noShiftNumPredict(numPredict, numCtx, promptTokens int) (int, error) {
	remaining := numCtx - promptTokens
	if remaining <= 0 {
		return 0, errtypes.PromptTooLongError{PromptTokens: promptTokens, ContextLength: numCtx, Message: promptTooLongMessage}
	}
	if numPredict < 0 || numPredict > remaining {
		return remaining, nil
	}
	return numPredict, nil
}

func contextShiftPromptLimit(numCtx, numKeep int) int {
	if numCtx <= 1 {
		return 0
	}

	numKeep = max(0, min(numKeep, numCtx-1))

	// Match the old runners' first context shift: preserve num_keep, then free
	// roughly half of the remaining context before generation needs the slot.
	return numCtx - max((numCtx-numKeep)/2, 1)
}

func (s *llamaServerRunner) ContextLength() int {
	return s.options.NumCtx
}

// FindLlamaServer locates the llama-server binary in lib/ollama/.
// There is a single binary that dynamically loads GPU backends at runtime.
func FindLlamaServer() (string, error) {
	path, candidates, err := findLlamaCppBinary("llama-server", defaultLlamaCppBinarySearch())
	if err != nil {
		return "", fmt.Errorf("llama-server binary not found (checked: %s). Run 'cmake -S llama/server --preset cpu && cmake --build --preset cpu' first", strings.Join(candidates, ", "))
	}
	return path, nil
}

// startLlamaServer spawns the upstream llama-server process with appropriate CLI flags.
func startLlamaServer(launch llamaServerLaunchConfig, out io.Writer) (cmd *exec.Cmd, port int, err error) {
	exe, err := FindLlamaServer()
	if err != nil {
		return nil, 0, err
	}

	// Allocate a port
	port = 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		var l *net.TCPListener
		if l, err = net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		slog.Debug("ResolveTCPAddr failed, using random port")
		port = rand.Intn(65535-49152) + 49152
	}

	// Build CLI flags — minimal set, let llama-server auto-detect the rest
	params := []string{
		"--model", launch.modelPath,
		"--port", strconv.Itoa(port),
		"--host", "127.0.0.1",
		"--no-webui",
		"--offline",
		"-c", strconv.Itoa(launch.opts.NumCtx * launch.numParallel),
	}
	// The questions of a decision request share their prompt only while they
	// run in parallel slots. Their prompts rarely repeat across requests, and
	// at trace verbosity llama-server logs its whole prompt cache after each one.
	if launch.decision {
		params = append(params, "-np", "16", "--kv-unified", "--cache-ram", "0")
	} else {
		params = append(params, "-np", strconv.Itoa(launch.numParallel))
	}
	params = appendLlamaServerLogArgs(params)
	params = appendJinjaArgs(params, launch.config)

	params = appendMMProjArgs(params, launch)
	params = appendDraftArgs(params, launch.draftType, launch.config.DraftModelPath, launch.opts)

	params = append(params, imageTokenServerArgs(launch.modelArch)...)

	for _, adapter := range launch.adapters {
		slog.Warn("LoRA adapters are deprecated and will be removed in a future release", "adapter", adapter)
		params = append(params, "--lora", adapter)
	}

	params = appendLoadModeArgs(params, launch.opts, launch.gpus)

	// KV cache type
	if launch.kvCacheType != "" {
		params = append(params, "--cache-type-k", launch.kvCacheType, "--cache-type-v", launch.kvCacheType)
	}

	params = appendFlashAttentionArgs(params, launch.gpus)

	params = appendBatchArgs(params, launch.opts, launch.embedding, launch.numParallel)

	// GPU layer offloading — only pass if user explicitly set it (non-default).
	// Default behavior: let llama-server auto-detect via -ngl auto.
	if launch.opts.NumGPU > 0 {
		params = append(params, "-ngl", strconv.Itoa(launch.opts.NumGPU))
	} else if launch.opts.NumGPU == 0 {
		// Explicit 0 means CPU only
		params = append(params, "-ngl", "0")
	}
	// NumGPU == -1 (default): don't pass -ngl, let llama-server auto-detect

	// Thread count — only pass if user explicitly set it.
	// Default behavior: let llama-server auto-detect.
	if launch.opts.NumThread > 0 {
		params = append(params, "-t", strconv.Itoa(launch.opts.NumThread))
	}

	params = appendMainGPUArgs(params, launch.opts)

	params = appendContextShiftArgs(params, launch.opts, launch.config.ContextShift)

	// Set up library paths for GPU backend discovery
	cmd = exec.Command(exe, params...)

	if out != nil {
		// os/exec serializes Write calls when stdout and stderr share a writer.
		cmd.Stdout = out
		cmd.Stderr = out
	}
	cmd.SysProcAttr = LlamaServerSysProcAttr
	SetupLlamaServerCommandEnv(cmd, exe, launch.gpuLibs, launch.extraEnvsForStart())

	slog.Info("starting llama-server", "cmd", cmd)
	slog.Debug("subprocess", "", filteredEnv(cmd.Env))

	if err = cmd.Start(); err != nil {
		return nil, 0, err
	}

	if err = AddRunnerToJob(cmd.Process.Pid); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, 0, fmt.Errorf("assign llama-server to runner job: %w", err)
	}
	return cmd, port, nil
}

// SetupLlamaServerCommandEnv configures the environment for a llama-server
// subprocess so discovery and real model runners use the same library search
// paths and GPU backend selection.
func SetupLlamaServerCommandEnv(cmd *exec.Cmd, exe string, gpuLibs []string, extraEnvs map[string]string) {
	cmd.Env = os.Environ()

	envUpdates := make(map[string]string, len(extraEnvs)+2)
	for k, v := range extraEnvs {
		envUpdates[k] = v
	}

	libraryPaths := llamaServerLibraryPaths(exe, gpuLibs, envUpdates)
	pathEnv := llamaServerLibraryPathEnv()
	envUpdates[pathEnv] = strings.Join(libraryPaths, string(filepath.ListSeparator))

	applied := make(map[string]bool, len(envUpdates))
	for i := range cmd.Env {
		key, _, ok := strings.Cut(cmd.Env[i], "=")
		if !ok {
			continue
		}
		for updateKey, updateVal := range envUpdates {
			if strings.EqualFold(key, updateKey) {
				cmd.Env[i] = updateKey + "=" + updateVal
				applied[updateKey] = true
			}
		}
	}
	for key, val := range envUpdates {
		if !applied[key] {
			cmd.Env = append(cmd.Env, key+"="+val)
		}
	}
}

func llamaServerLibraryPathEnv() string {
	switch runtime.GOOS {
	case "windows":
		return "PATH"
	case "darwin":
		return "DYLD_LIBRARY_PATH"
	default:
		return "LD_LIBRARY_PATH"
	}
}

func llamaServerLibraryPaths(exe string, gpuLibs []string, envUpdates map[string]string) []string {
	llamaDir := filepath.Dir(exe)
	seen := map[string]bool{}
	var libraryPaths []string
	addPath := func(path string) {
		if path == "" || seen[path] {
			return
		}
		seen[path] = true
		libraryPaths = append(libraryPaths, path)
	}

	// Library path ordering:
	// 1. llama-server's own directory — ggml-base, ggml-cpu, libllama
	// 2. GPU variant directories — cublas, cudart, backend DLL/.so
	// 3. User/system library path
	addPath(llamaDir)
	for _, dir := range gpuLibs {
		if dir == ml.LibOllamaPath || dir == llamaDir {
			continue
		}
		if envUpdates["GGML_BACKEND_PATH"] == "" {
			if backend := findLlamaServerGPUBackend(dir); backend != "" {
				envUpdates["GGML_BACKEND_PATH"] = backend
			}
		}
		addPath(dir)
	}
	if libraryPath, ok := os.LookupEnv(llamaServerLibraryPathEnv()); ok {
		for _, dir := range filepath.SplitList(libraryPath) {
			addPath(dir)
		}
	}
	return adjustPlatformLibraryPaths(libraryPaths, gpuLibs)
}

func findLlamaServerGPUBackend(dir string) string {
	patterns := []string{
		"libggml-*.so*",
		"libggml-*.dylib",
		"libggml-*.dll",
		"ggml-*.dll",
	}
	var candidates []string
	for _, pattern := range patterns {
		matches, _ := filepath.Glob(filepath.Join(dir, pattern))
		candidates = append(candidates, matches...)
	}
	slices.Sort(candidates)

	for _, match := range candidates {
		if isLlamaServerGPUBackend(match) {
			return match
		}
	}
	return ""
}

func isLlamaServerGPUBackend(path string) bool {
	name := strings.ToLower(filepath.Base(path))
	for _, prefix := range []string{
		"libggml-base",
		"ggml-base",
		"libggml-cpu",
		"ggml-cpu",
	} {
		if strings.HasPrefix(name, prefix) {
			return false
		}
	}
	return true
}

func embeddingBatchSize(opts api.Options, numParallel int) int {
	batchSize := opts.NumBatch
	if batchSize <= 0 {
		return 0
	}
	if opts.NumCtx > 0 {
		batchSize = min(batchSize, opts.NumCtx*max(numParallel, 1))
	}
	return batchSize
}

func appendLlamaServerLogArgs(params []string) []string {
	// Keep startup memory/offload lines visible for scheduler accounting.
	return append(params,
		"--log-verbosity", "4",
		"--no-log-prefix",
		"--no-log-timestamps",
	)
}

func appendBatchArgs(params []string, opts api.Options, embedding bool, numParallel int) []string {
	if embedding {
		params = append(params, "--embedding")
		if batchSize := embeddingBatchSize(opts, numParallel); batchSize > 0 {
			params = append(params, "-b", strconv.Itoa(batchSize), "-ub", strconv.Itoa(batchSize))
		}
		return params
	}

	if opts.NumBatch > 0 {
		params = append(params, "-b", strconv.Itoa(opts.NumBatch), "-ub", strconv.Itoa(opts.NumBatch))
	}
	return params
}

// LlamaServerFlashAttention resolves the flash-attention mode passed to llama-server.
func LlamaServerFlashAttention(gpus []ml.DeviceInfo) ml.FlashAttentionType {
	enabled := envconfig.FlashAttention(false)
	userSet := enabled == envconfig.FlashAttention(true)
	if userSet {
		if enabled {
			return ml.FlashAttentionEnabled
		}
		return ml.FlashAttentionDisabled
	}

	if !ml.FlashAttentionSupported(gpus) {
		return ml.FlashAttentionDisabled
	}
	return ml.FlashAttentionAuto
}

func appendFlashAttentionArgs(params []string, gpus []ml.DeviceInfo) []string {
	switch LlamaServerFlashAttention(gpus) {
	case ml.FlashAttentionEnabled:
		return append(params, "--flash-attn", "on")
	case ml.FlashAttentionDisabled:
		return append(params, "--flash-attn", "off")
	default:
		return append(params, "--flash-attn", "auto")
	}
}

// appendLoadModeArgs selects llama-server's single model loading mode. Integrated
// GPUs share memory with the CPU: Linux CUDA/ROCm use direct I/O to skip the page
// cache, Windows CUDA/ROCm skip the pinned host buffer, and Vulkan uses mmap
// because non-mmap loads place CPU-resident tensors in a host buffer drawn from
// the same device budget as the weights.
func appendLoadModeArgs(params []string, opts api.Options, gpus []ml.DeviceInfo) []string {
	for _, g := range gpus {
		if !g.Integrated {
			continue
		}
		if strings.EqualFold(g.Library, "Vulkan") {
			return append(params, "--load-mode", "mmap")
		}
		if strings.EqualFold(g.Library, "CUDA") || strings.EqualFold(g.Library, "ROCm") {
			if runtime.GOOS == "linux" {
				return append(params, "--load-mode", "dio")
			}
			// On Windows an iGPU's device buffers and pinned host buffers
			// (cudaMallocHost/hipHostMalloc) both come out of the same WDDM
			// shared-memory budget (about half of system RAM). llama-server
			// disables mmap for iGPUs and places CPU-side weights in pinned
			// host memory, which --fit does not count, so a partially
			// offloaded model overflows the budget and the KV cache or
			// compute buffer allocation fails ("unable to allocate ROCm0
			// buffer"). Keep CPU-side weights in ordinary pageable memory.
			if runtime.GOOS == "windows" {
				params = append(params, "--no-host")
			}
			break
		}
	}

	if opts.UseMMap != nil && !*opts.UseMMap {
		return append(params, "--load-mode", "none")
	}

	return params
}

func appendMainGPUArgs(params []string, opts api.Options) []string {
	if opts.MainGPU == nil {
		return params
	}

	return append(params, "--split-mode", "none", "--main-gpu", strconv.Itoa(*opts.MainGPU))
}

func appendMMProjArgs(params []string, launch llamaServerLaunchConfig) []string {
	if len(launch.projectors) == 0 {
		return params
	}

	params = append(params, "--mmproj", launch.projectors[0])
	if disable, reason := launch.mmprojOffloadDisabled(); disable {
		slog.Info("disabling multimodal projector offload", "reason", reason, "model", launch.modelPath, "projector", launch.projectors[0])
		params = append(params, "--no-mmproj-offload")
	}

	return params
}

func (launch llamaServerLaunchConfig) mmprojOffloadDisabled() (bool, string) {
	if launch.requiresMMProjGPUOffload() {
		return false, ""
	}
	if launch.forceNoMMProjOffload {
		return true, "startup-oom-retry"
	}
	return shouldDisableMMProjOffload(launch.opts, launch.gpus, launch.modelLayers, launch.mmprojMemory)
}

func (launch llamaServerLaunchConfig) requiresMMProjGPUOffload() bool {
	// Gemma3n's MobileNetV5 projector silently produces corrupted image
	// embeddings when it runs on the CPU backend, so keep it on the GPU
	// whenever one is in play.
	return launch.modelArch == "gemma3n" && launch.opts.NumGPU != 0 && len(launch.gpus) > 0
}

func shouldDisableMMProjOffload(opts api.Options, gpus []ml.DeviceInfo, modelLayers, mmprojMemory uint64) (bool, string) {
	if opts.NumGPU == 0 {
		return true, "cpu-only"
	}
	if opts.NumGPU > 0 && modelLayers > 0 && uint64(opts.NumGPU) < modelLayers {
		return true, "partial-text-offload"
	}

	requiredMemory := mmprojMemory + mmprojOffloadHeadroom

	for _, gpu := range gpus {
		memory := gpu.FreeMemory
		if memory == 0 || (gpu.TotalMemory > 0 && gpu.TotalMemory < memory) {
			memory = gpu.TotalMemory
		}
		if memory > 0 && memory < requiredMemory {
			return true, "limited-vram"
		}
	}

	return false, ""
}

func (launch llamaServerLaunchConfig) extraEnvsForStart() map[string]string {
	pad, ok := launch.mmprojFitTargetMiB()
	if !ok {
		return launch.extraEnvs
	}

	if existing, ok := launch.extraEnvs[llamaArgFitTargetEnv]; ok {
		existingTarget, err := strconv.ParseUint(existing, 10, 64)
		if err != nil {
			slog.Warn("invalid llama-server fit target", "env", llamaArgFitTargetEnv, "value", existing, "error", err)
			return launch.extraEnvs
		}

		envs := cloneStringMap(launch.extraEnvs)
		envs[llamaArgFitTargetEnv] = strconv.FormatUint(existingTarget+pad, 10)
		return envs
	}

	if _, ok := os.LookupEnv(llamaArgFitTargetEnv); ok {
		// Preserve an inherited user override. SetupLlamaServerCommandEnv
		// will pass it through unless extraEnvs overrides it.
		return launch.extraEnvs
	}

	envs := cloneStringMap(launch.extraEnvs)
	envs[llamaArgFitTargetEnv] = strconv.FormatUint(pad, 10)
	return envs
}

func (launch llamaServerLaunchConfig) mmprojFitTargetMiB() (uint64, bool) {
	if len(launch.projectors) == 0 || launch.mmprojMemory == 0 {
		return 0, false
	}
	if disable, _ := launch.mmprojOffloadDisabled(); disable {
		return 0, false
	}

	requiredMemory := launch.mmprojMemory + mmprojOffloadHeadroom
	return (requiredMemory + bytesPerMiB - 1) / bytesPerMiB, true
}

// mmprojMemoryRequirement is a stopgap until fit accounts for mmproj memory directly.
func mmprojMemoryRequirement(modelPath string, f *gguf.Model, projectors []string) (uint64, error) {
	if len(projectors) == 0 {
		return 0, nil
	}

	if projectors[0] == modelPath {
		if f == nil {
			return 0, errors.New("read inline mmproj metadata: missing model metadata")
		}
		size := f.Tensors().Size("v.", "mm.", "a.")
		if size == 0 {
			return 0, errors.New("read inline mmproj metadata: no projector tensors found")
		}
		return size, nil
	}

	projector, err := LoadModel(projectors[0], 1024)
	if err != nil {
		return 0, fmt.Errorf("read mmproj metadata %q: %w", projectors[0], err)
	}
	size := projector.Tensors().Size()
	if size == 0 {
		return 0, fmt.Errorf("read mmproj metadata %q: no projector tensors found", projectors[0])
	}
	return size, nil
}

func appendJinjaArgs(params []string, config LlamaServerConfig) []string {
	if config.DisableJinja {
		// Go-rendered chat paths send already-rendered prompts through completion
		// endpoints. Override any GGUF chat template so llama-server startup
		// does not parse an unused model template. llama-server still requires a
		// template name, so chatml is a startup-only placeholder and must not be
		// used for request routing.
		return append(params, "--no-jinja", "--chat-template", "chatml")
	}

	return params
}

func appendContextShiftArgs(params []string, opts api.Options, enabled bool) []string {
	if !enabled {
		return params
	}

	params = append(params, "--context-shift")
	if opts.NumKeep > 0 {
		params = append(params, "--keep", strconv.Itoa(opts.NumKeep))
	}

	return params
}

const (
	draftTypeMTP    = "draft-mtp"
	draftTypeEagle3 = "draft-eagle3"
)

func appendDraftArgs(params []string, draftType, draftModelPath string, opts api.Options) []string {
	if draftType == "" && draftModelPath == "" {
		return params
	}
	if opts.DraftNumPredict <= 0 {
		return params
	}

	if draftType != "" {
		params = append(params, "--spec-type", draftType)
	}
	params = append(params, "--spec-draft-n-max", strconv.Itoa(opts.DraftNumPredict))
	if draftType == draftTypeMTP {
		params = append(params, "--spec-draft-backend-sampling")
	}
	if draftModelPath != "" {
		params = append(params, "--spec-draft-model", draftModelPath)
	}
	return params
}

func externalDraftType(path string, shards ...string) (string, error) {
	f, err := LoadModel(path, 1, shards...)
	if err != nil {
		return "", fmt.Errorf("load draft model metadata: %w", err)
	}
	if hasMTPDraft(f) {
		return draftTypeMTP, nil
	}
	if f.KV().Architecture() == "eagle3" {
		return draftTypeEagle3, nil
	}
	return "", nil
}

func hasMTPDraft(f *gguf.Model) bool {
	if f.KV().Uint("nextn_predict_layers") > 0 {
		return true
	}
	return hasLegacyQwenMTPDraft(f.KV().Architecture(), f.Tensors().Items("mtp."))
}

func hasLegacyQwenMTPDraft(arch string, tensors []gguf.TensorInfo) bool {
	switch arch {
	case "qwen35", "qwen35moe":
		return len(tensors) > 0
	default:
		return false
	}
}

// NewLlamaServerRunner creates a new llama-server runner that wraps the upstream llama-server binary.
func NewLlamaServerRunner(
	gpus []ml.DeviceInfo,
	modelPath string,
	f *gguf.Model,
	adapters, projectors []string,
	opts api.Options,
	numParallel int,
	kvCacheType string,
	config LlamaServerConfig,
) (LlamaServer, error) {
	// Check if this is an embedding model
	arch := f.KV().Architecture()
	isEmbedding := f.KV().Has("pooling_type")
	decisionType := f.KV().String("decision.type")

	// Older Ollama-format GGUFs store vision tensors (v.*, mm.*) inline in
	// the main model file rather than in a separate projector layer. When
	// the arch has a llama/compat clip handler, we can point --mmproj at
	// the same file and the in-process shim translates the two views.
	//
	// If we auto-enable --mmproj for an arch whose clip handler doesn't
	// exist yet, upstream's clip loader sees un-translated Ollama tensors
	// and aborts model load. So gate on an explicit allowlist that mirrors
	// the compat layer's clip-side coverage in llama/compat/.
	compatClipArches := map[string]bool{
		"gemma3":          true,
		"gemma4":          true,
		"qwen35":          true,
		"qwen35moe":       true,
		"qwen25vl":        true,
		"qwen3vl":         true,
		"qwen3vlmoe":      true,
		"mistral3":        true,
		"deepseekocr":     true,
		"glmocr":          true,
		"llama4":          true,
		"nemotron_h_omni": true,
		// Add entries as llama/compat grows clip handlers.
	}
	if len(projectors) == 0 &&
		len(f.Tensors().Items("v.")) > 0 &&
		compatClipArches[arch] {
		projectors = []string{modelPath}
	}
	mmprojMemory, err := mmprojMemoryRequirement(modelPath, f, projectors)
	if err != nil {
		return nil, err
	}
	if config.DraftModelPath == "" && hasMTPDraft(f) {
		config.EnableMTP = true
	}

	draftType := ""
	if config.EnableMTP {
		draftType = draftTypeMTP
	}
	if config.DraftModelPath != "" {
		draftType, err = externalDraftType(config.DraftModelPath, config.DraftModelShardPaths...)
		if err != nil {
			return nil, err
		}
	}
	splitModel, err := materializeSplitModels(f.Files(), projectors, config)
	if err != nil {
		return nil, err
	}
	config.DraftModelPath = splitModel.draftModelPath

	gpuLibs := ml.LibraryPaths(gpus)
	mediaMarker := newLlamaServerMediaMarker()
	extraEnvs := ml.GetDevicesEnv(gpus)
	serverEnvs := make(map[string]string, len(extraEnvs)+1)
	for k, v := range extraEnvs {
		serverEnvs[k] = v
	}
	serverEnvs["LLAMA_MEDIA_MARKER"] = mediaMarker

	launch := llamaServerLaunchConfig{
		modelPath:    splitModel.modelPath,
		modelArch:    arch,
		draftType:    draftType,
		projectors:   slices.Clone(splitModel.projectors),
		mmprojMemory: mmprojMemory,
		modelLayers:  f.KV().BlockCount() + 1,
		adapters:     slices.Clone(adapters),
		opts:         opts,
		numParallel:  numParallel,
		kvCacheType:  kvCacheType,
		embedding:    isEmbedding,
		decision:     decisionType != "",
		config:       config,
		gpus:         slices.Clone(gpus),
		gpuLibs:      slices.Clone(gpuLibs),
		extraEnvs:    cloneStringMap(serverEnvs),
	}

	s := &llamaServerRunner{
		client:        newLlamaServerHTTPClient(),
		status:        NewStatusWriter(os.Stderr),
		options:       opts,
		modelPath:     modelPath,
		splitDirs:     splitModel.dirs,
		mediaMarker:   mediaMarker,
		gpus:          gpus,
		metadata:      f,
		rawEmbeddings: legacyEmbeddingsWereRaw(f.KV()),
		sem:           semaphore.NewWeighted(int64(numParallel)),
		launch:        launch,
	}

	if err := s.startProcess(); err != nil {
		_ = s.removeSplitDirs()
		msg := s.lastErrMsg()
		return nil, fmt.Errorf("error starting llama-server: %v %s", err, msg)
	}

	return s, nil
}

func cloneStringMap(src map[string]string) map[string]string {
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func legacyEmbeddingsWereRaw(kv *gguf.Metadata) bool {
	arch := kv.Architecture()
	if !kv.Has("pooling_type") {
		return false
	}

	// Legacy /api/embeddings returned runner output, so preserve only old raw embed paths.
	switch arch {
	case "bert":
		if kv.String("tokenizer.ggml.model", "bert") != "bert" {
			return true
		}
		return !kv.Bool("normalize_embeddings", true)
	case "nomic-bert", "nomic-bert-moe":
		return !kv.Bool("normalize_embeddings", false)
	case "gemma3", "gemma-embedding", "qwen3":
		return false
	default:
		return false
	}
}

func (s *llamaServerRunner) startProcess() error {
	cmd, port, err := startLlamaServer(s.launch, s.newLoadWriter())
	if err != nil {
		return err
	}

	s.cmd = cmd
	s.port = port
	s.done = make(chan struct{})
	s.doneErr = nil
	s.loadStart = time.Now()
	s.startLoadTracking(s.loadStart)

	// Reap subprocess when it exits.
	go func(cmd *exec.Cmd, done chan struct{}) {
		err := cmd.Wait()
		s.doneErr = err
		if msg := s.lastErrMsg(); err != nil && msg != "" {
			slog.Error("llama-server terminated", "error", err, "exit", ExitStatusFromError(err))
			s.doneErr = errors.New(msg)
		}
		close(done)
	}(s.cmd, s.done)

	return nil
}

func imageTokenServerArgs(modelArch string) []string {
	switch modelArch {
	case "qwen2vl", "qwen25vl", "qwen3vl", "qwen3vlmoe":
		// Upstream mtmd warns that Qwen-VL needs at least 1024 image tokens for
		// correct grounding/counting behavior; the GGUF metadata default is too low.
		return []string{"--image-min-tokens", "1024"}
	case "gemma-embedding2":
		// The reference processor resizes every image to its 280-token budget;
		// mtmd's Gemma 4 default keeps small images as small as 70 tokens.
		return []string{"--image-min-tokens", "280", "--image-max-tokens", "280"}
	default:
		return nil
	}
}

// Load waits for llama-server to finish loading the model. llama-server loads
// the model at startup and auto-detects GPU layers, so this just waits for
// health to report ready. The scheduler handles full-fit preflight for
// llama-server before this point.
func (s *llamaServerRunner) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	slog.Info("loading model via llama-server", "model", s.modelPath)

	if err := s.WaitUntilRunning(ctx); err != nil {
		retried, retryErr := s.retryWithMMProjCPUOffload(err)
		if retryErr != nil {
			return nil, retryErr
		}
		if !retried {
			return nil, err
		}
		if err := s.WaitUntilRunning(ctx); err != nil {
			return nil, fmt.Errorf("llama-server startup failed after projector CPU offload retry: %w", err)
		}
	}
	if err := s.removeSplitDirs(); err != nil {
		slog.Debug("split GGUF alias cleanup deferred until runner shutdown", "error", err)
	}

	// Verify that buffer size parsing captured GPU allocations.
	// If parsing failed (e.g., llama-server log format changed), warn so the
	// issue is visible in logs when users report problems.
	if len(s.gpus) > 0 && !s.hasParsedVRAM() {
		slog.Warn("llama-server VRAM tracking: no per-device buffer sizes were parsed from "+
			"llama-server logs. VRAM accounting will be inaccurate. This may indicate a "+
			"change in llama-server's log format — check for 'buffer size' lines in the output.",
			"model", s.modelPath, "gpus", len(s.gpus))
	}

	if s.options.MainGPU != nil && *s.options.MainGPU >= 0 && *s.options.MainGPU < len(gpus) {
		return []ml.DeviceID{gpus[*s.options.MainGPU].DeviceID}, nil
	}

	// Return device IDs for all GPUs when llama-server manages layer placement itself.
	deviceIDs := make([]ml.DeviceID, len(gpus))
	for i, g := range gpus {
		deviceIDs[i] = g.DeviceID
	}

	return deviceIDs, nil
}

func (s *llamaServerRunner) retryWithMMProjCPUOffload(loadErr error) (bool, error) {
	if !s.shouldRetryMMProjCPUOffload(loadErr) {
		return false, nil
	}

	slog.Warn("llama-server startup failed with projector GPU offload; retrying with projector CPU offload", "model", s.modelPath, "error", loadErr)
	s.mmprojOffloadOOMRetried = true
	s.launch.forceNoMMProjOffload = true

	if err := s.stopProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error stopping failed process: %v", loadErr, err)
	}
	if err := s.startProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error starting retry: %v", loadErr, err)
	}
	return true, nil
}

func (s *llamaServerRunner) shouldRetryMMProjCPUOffload(err error) bool {
	if err == nil || s.mmprojOffloadOOMRetried || !IsOutOfMemory(err) || len(s.launch.projectors) == 0 {
		return false
	}
	if s.launch.requiresMMProjGPUOffload() {
		return false
	}
	// llama-server --fit can select a text-layer placement that fits before
	// mtmd/CLIP allocates the multimodal projector. Retry once with the
	// projector on CPU so the scheduler can keep the text model placement.
	disabled, _ := s.launch.mmprojOffloadDisabled()
	return !disabled
}

// Each process starts with fresh accounting, including a retry with the projector on CPU.
func (s *llamaServerRunner) newLoadWriter() *memoryParsingWriter {
	s.memoryMu.Lock()
	defer s.memoryMu.Unlock()

	s.memTotal, s.memGPU = 0, 0
	s.memAuxCPU = 0
	s.memModelFileBacked, s.memCPUMappedModel = 0, 0
	s.totalLayers = s.launch.modelLayers
	s.gpuLayers, s.gpuLayerOverflow = 0, 0
	s.vramByDevice = nil
	s.systemFreeAtLoad = make(map[string]uint64)
	s.status.SetLastError("")
	return &memoryParsingWriter{inner: s.status, runner: s}
}

func (s *llamaServerRunner) hasParsedVRAM() bool {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	return len(s.vramByDevice) > 0
}

func (s *llamaServerRunner) startLoadTracking(t time.Time) {
	if s == nil {
		return
	}
	s.loadTracking.Store(true)
	s.noteLoadActivity(t)
}

func (s *llamaServerRunner) stopLoadTracking() {
	if s == nil {
		return
	}
	s.loadTracking.Store(false)
}

func (s *llamaServerRunner) noteLoadActivity(t time.Time) {
	if s == nil || t.IsZero() {
		return
	}
	if !s.loadTracking.Load() {
		return
	}

	ns := t.UnixNano()
	for {
		prev := s.loadActivity.Load()
		if ns <= prev {
			return
		}
		if s.loadActivity.CompareAndSwap(prev, ns) {
			return
		}
	}
}

func (s *llamaServerRunner) lastLoadActivity() time.Time {
	if s == nil {
		return time.Time{}
	}
	if ns := s.loadActivity.Load(); ns > 0 {
		return time.Unix(0, ns)
	}
	return time.Time{}
}

// getServerStatus checks llama-server's /health endpoint.
// llama-server returns {"status":"ok"}, {"status":"loading model"}, or {"status":"error"}.
func (s *llamaServerRunner) getServerStatus(ctx context.Context) (ServerStatus, error) {
	if s.cmd.ProcessState != nil {
		msg := s.lastErrMsg()
		if s.cmd.ProcessState.ExitCode() == -1 {
			slog.Warn("llama-server process no longer running", "sys", s.cmd.ProcessState.Sys(), "string", s.cmd.ProcessState)
		}
		return ServerStatusError, fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/health", s.port), nil)
	if err != nil {
		return ServerStatusError, fmt.Errorf("error creating health request: %v", err)
	}

	resp, err := s.httpClient().Do(req)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return ServerStatusNotResponding, errors.New("server not responding")
		}
		if strings.Contains(err.Error(), "connection refused") {
			return ServerStatusNotResponding, errors.New("connection refused")
		}
		return ServerStatusError, fmt.Errorf("health resp: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return ServerStatusError, fmt.Errorf("read health response: %w", err)
	}

	// llama-server returns {"status":"ok"}, {"status":"loading model"}, {"status":"error", ...}
	var result struct {
		Status string `json:"status"`
		Error  *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return ServerStatusError, fmt.Errorf("health unmarshal: %w", err)
	}

	switch result.Status {
	case "ok":
		return ServerStatusReady, nil
	case "loading model":
		return ServerStatusLoadingModel, nil
	case "no slot available":
		return ServerStatusNoSlotsAvailable, nil
	default:
		if result.Error != nil {
			switch strings.ToLower(strings.TrimSpace(result.Error.Message)) {
			case "loading model":
				return ServerStatusLoadingModel, nil
			case "no slot available":
				return ServerStatusNoSlotsAvailable, nil
			}
		}
		return ServerStatusError, fmt.Errorf("llama-server error: %s", string(body))
	}
}

func (s *llamaServerRunner) getServerStatusRetry(ctx context.Context) (ServerStatus, error) {
	var retries int
	for {
		status, err := s.getServerStatus(ctx)
		if err != nil {
			return status, err
		}
		if status == ServerStatusNoSlotsAvailable {
			if retries >= 10 {
				return status, fmt.Errorf("no slots available after %d retries", retries)
			}
			time.Sleep(5 * time.Millisecond)
			retries++
			continue
		}
		return status, nil
	}
}

func (s *llamaServerRunner) Ping(ctx context.Context) error {
	_, err := s.getServerStatus(ctx)
	if err != nil {
		slog.Debug("llama-server unhealthy", "error", err)
	}
	return err
}

func (s *llamaServerRunner) WaitUntilRunning(ctx context.Context) error {
	s.startLoadTracking(time.Now())
	defer s.stopLoadTracking()

	stallTimeout := envconfig.LoadTimeout()
	lastActivity := s.lastLoadActivity()
	if lastActivity.IsZero() {
		lastActivity = s.loadStart
	}
	if lastActivity.IsZero() {
		lastActivity = time.Now()
	}
	loadDeadline := lastActivity.Add(stallTimeout)

	slog.Info("waiting for llama-server to start responding")
	var lastStatus ServerStatus = -1

	for {
		select {
		case <-ctx.Done():
			slog.Warn("client connection closed before llama-server finished loading, aborting load")
			return fmt.Errorf("timed out waiting for llama-server to start: %w", ctx.Err())
		case <-s.done:
			if msg := s.lastErrMsg(); msg != "" {
				if s.doneErr == nil {
					return fmt.Errorf("llama-server process has terminated: %s", msg)
				}
				if s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0 {
					return fmt.Errorf("llama-server process has terminated: %s: %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
				}
				if exit := ExitStatusFromError(s.doneErr); exit.Known() {
					return fmt.Errorf("llama-server process has terminated: %s: %s", exit, msg)
				}
				return fmt.Errorf("llama-server process has terminated: %w: %s", s.doneErr, msg)
			}
			if s.doneErr == nil {
				if s.cmd != nil && s.cmd.ProcessState != nil {
					return fmt.Errorf("llama-server process has terminated: %s", ExitStatus(s.cmd.ProcessState.ExitCode()))
				}
				return errors.New("llama-server process has terminated")
			}
			if exit := ExitStatusFromError(s.doneErr); exit.Known() {
				return fmt.Errorf("llama-server process has terminated: %s", exit)
			}
			return fmt.Errorf("llama-server process has terminated: %w", s.doneErr)
		default:
		}

		if activity := s.lastLoadActivity(); activity.After(lastActivity) {
			lastActivity = activity
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		if time.Now().After(loadDeadline) {
			msg := s.lastErrMsg()
			return fmt.Errorf("timed out waiting for llama-server to start - %s", msg)
		}

		if s.cmd.ProcessState != nil {
			msg := s.lastErrMsg()
			return fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
		}

		pollCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		status, statusErr := s.getServerStatus(pollCtx)
		cancel()

		statusChanged := lastStatus != status
		if statusChanged && status != ServerStatusReady {
			slog.Info("waiting for llama-server to become available", "status", status)
		}
		if statusChanged && status == ServerStatusLoadingModel {
			lastActivity = time.Now()
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		switch status {
		case ServerStatusReady:
			if s.status != nil {
				s.status.SetLastError("")
			}
			slog.Info(fmt.Sprintf("llama-server started in %0.2f seconds", time.Since(s.loadStart).Seconds()))
			return nil
		case ServerStatusError:
			msg := s.lastErrMsg()
			if isRecoverableOutOfMemoryMessage(msg) || isRecoverableOutOfMemory(statusErr) {
				lastStatus = status
				time.Sleep(time.Millisecond * 250)
				continue
			}
			if IsOutOfMemoryMessage(msg) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %s", msg)
			}
			if IsOutOfMemory(statusErr) {
				return fmt.Errorf("llama-server reported out-of-memory during startup: %w", statusErr)
			}
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		default:
			lastStatus = status
			time.Sleep(time.Millisecond * 250)
		}
	}
}

func (s *llamaServerRunner) lastErrMsg() string {
	if s.status == nil {
		return ""
	}
	return s.status.LastError()
}

// llamaServerCompletionRequest is the request format for llama-server's POST /completion endpoint.
type llamaServerCompletionRequest struct {
	Prompt          any             `json:"prompt"`
	Stream          bool            `json:"stream"`
	CachePrompt     bool            `json:"cache_prompt"`
	NPredict        int             `json:"n_predict,omitempty"`
	NKeep           int             `json:"n_keep,omitempty"`
	Temperature     float32         `json:"temperature"`
	TopK            int             `json:"top_k"`
	TopP            float32         `json:"top_p"`
	MinP            float32         `json:"min_p"`
	Stop            []string        `json:"stop,omitempty"`
	RepeatPenalty   float32         `json:"repeat_penalty"`
	RepeatLastN     int             `json:"repeat_last_n"`
	FreqPenalty     float32         `json:"frequency_penalty"`
	PresPenalty     float32         `json:"presence_penalty"`
	TypicalP        float32         `json:"typical_p,omitempty"`
	Seed            int             `json:"seed"`
	Grammar         string          `json:"grammar,omitempty"`
	JsonSchema      json.RawMessage `json:"json_schema,omitempty"`
	NProbs          int             `json:"n_probs,omitempty"`
	PreservedTokens []string        `json:"preserved_tokens,omitempty"`
	TimingsPerToken bool            `json:"timings_per_token,omitempty"`
}

// schemaGrammars caches the grammars llama-server derives from JSON schemas,
// most recently used first. The conversion depends only on the llama-server
// build, which is fixed for the process, so entries are shared by every
// runner and never expire.
var schemaGrammars = struct {
	sync.Mutex
	entries map[string]*list.Element
	order   list.List
}{entries: map[string]*list.Element{}}

const schemaGrammarsSize = 64

type schemaGrammar struct {
	schema, grammar string
}

// schemaGrammar converts a JSON schema to GBNF with llama-server's own
// converter. An empty completion evaluates and generates nothing, but its
// final response still reports the grammar the schema was converted to.
func (s *llamaServerRunner) schemaGrammar(ctx context.Context, schema json.RawMessage) (string, error) {
	key := string(schema)
	schemaGrammars.Lock()
	if e, ok := schemaGrammars.entries[key]; ok {
		schemaGrammars.order.MoveToFront(e)
		schemaGrammars.Unlock()
		return e.Value.(*schemaGrammar).grammar, nil
	}
	schemaGrammars.Unlock()

	body, err := json.Marshal(struct {
		Prompt         [][]int         `json:"prompt"`
		NPredict       int             `json:"n_predict"`
		JsonSchema     json.RawMessage `json:"json_schema"`
		ResponseFields []string        `json:"response_fields"`
	}{Prompt: [][]int{{}}, JsonSchema: schema, ResponseFields: []string{"generation_settings/grammar"}})
	if err != nil {
		return "", fmt.Errorf("failed to marshal grammar request: %v", err)
	}
	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating grammar request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")
	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		return "", fmt.Errorf("llama-server grammar request failed: %v", err)
	}
	defer res.Body.Close()
	resBody, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server grammar response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(resBody)}
	}
	var lsRes struct {
		Grammar string `json:"generation_settings/grammar"`
	}
	if err := json.Unmarshal(resBody, &lsRes); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server grammar response: %v", err)
	}
	if lsRes.Grammar == "" {
		return "", errors.New("llama-server returned no grammar for the schema")
	}

	schemaGrammars.Lock()
	defer schemaGrammars.Unlock()
	if _, ok := schemaGrammars.entries[key]; !ok {
		if schemaGrammars.order.Len() == schemaGrammarsSize {
			oldest := schemaGrammars.order.Back()
			delete(schemaGrammars.entries, oldest.Value.(*schemaGrammar).schema)
			schemaGrammars.order.Remove(oldest)
		}
		schemaGrammars.entries[key] = schemaGrammars.order.PushFront(&schemaGrammar{schema: key, grammar: lsRes.Grammar})
	}
	return lsRes.Grammar, nil
}

func llamaServerPreservedTokens(parserTokens []string, toolCallTag string) []string {
	tokens := append([]string{}, parserTokens...)
	tokens = append(tokens, llamaServerPreservedTokensForToolTag(toolCallTag)...)
	return tokens
}

// llama-server only preserves strings that tokenize to one special token. Some
// Go templates use a parser tag like "[TOOL_CALLS][", where the first segment
// is the special token and the trailing "[" is regular JSON punctuation.
func llamaServerPreservedTokensForToolTag(tag string) []string {
	if tag == "" || tag == "{" || tag == "[" {
		return nil
	}

	if token := leadingSpecialTokenCandidate(tag); token != "" {
		return []string{token}
	}

	return []string{tag}
}

func leadingSpecialTokenCandidate(tag string) string {
	if len(tag) == 0 {
		return ""
	}

	var close byte
	switch tag[0] {
	case '[':
		close = ']'
	case '<':
		close = '>'
	default:
		return ""
	}

	end := strings.IndexByte(tag, close)
	if end <= 0 {
		return ""
	}

	return tag[:end+1]
}

// llamaServerMultimodalPrompt is used when images are present.
// llama-server's /completion endpoint accepts this as the "prompt" field.
type llamaServerMultimodalPrompt struct {
	PromptString   string   `json:"prompt_string"`
	MultimodalData []string `json:"multimodal_data"`
}

// llamaServerCompletionResponse is the response format from llama-server's /completion endpoint.
type llamaServerCompletionResponse struct {
	Content                 string                 `json:"content"`
	Stop                    bool                   `json:"stop"`
	StopType                string                 `json:"stop_type"`
	Timings                 llamaServerTimings     `json:"timings"`
	CompletionProbabilities []llamaServerTokenProb `json:"completion_probabilities"`
	Error                   any                    `json:"error"`
}

type llamaServerChatChoice struct {
	Delta struct {
		Content          string `json:"content"`
		ReasoningContent string `json:"reasoning_content"`
		ToolCalls        []struct {
			Index    int    `json:"index"`
			ID       string `json:"id"`
			Type     string `json:"type"`
			Function struct {
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"function"`
		} `json:"tool_calls"`
	} `json:"delta"`
	FinishReason *string `json:"finish_reason"`
	Logprobs     struct {
		Content []llamaServerTokenProb `json:"content"`
	} `json:"logprobs"`
}

type llamaServerChatResponse struct {
	Choices []llamaServerChatChoice `json:"choices"`
	Timings llamaServerTimings      `json:"timings"`
	Error   any                     `json:"error"`
}

type llamaServerTimings struct {
	CacheN    *int    `json:"cache_n"`
	PromptN   int     `json:"prompt_n"`
	PromptMS  float64 `json:"prompt_ms"`
	PredictN  int     `json:"predicted_n"`
	PredictMS float64 `json:"predicted_ms"`
}

func (t llamaServerTimings) promptEvalCount() int {
	if t.CacheN == nil {
		return t.PromptN
	}
	return *t.CacheN + t.PromptN
}

type llamaServerApplyTemplateResponse struct {
	Prompt string `json:"prompt"`
	Error  any    `json:"error"`
}

type llamaServerTokenProb struct {
	Token       string                 `json:"token"`
	Logprob     float64                `json:"logprob"`
	Prob        float64                `json:"prob"`
	TopLogprobs []llamaServerTokenProb `json:"top_logprobs"`
	TopProbs    []llamaServerTokenProb `json:"top_probs"`
}

func (s *llamaServerRunner) acquireSlot(ctx context.Context) (release func(), err error) {
	req := metrics.FromContext(ctx)
	ready := req.Wait()
	err = s.sem.Acquire(ctx, 1)
	ready()
	if err != nil {
		return nil, err
	}
	done := req.Work()
	return func() {
		s.sem.Release(1)
		done()
	}, nil
}

func (s *llamaServerRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	slog.Debug("llama-server completion request", "media", len(req.Media), "prompt_len", len(req.Prompt))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	release, err := s.acquireSlot(ctx)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting completion request due to client closing the connection")
		}
		return err
	}
	defer release()

	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, s.options.NumCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	prompt, err := s.completionPromptForRequest(ctx, req)
	if err != nil {
		return err
	}

	// Build the llama-server request
	lsReq := llamaServerCompletionRequest{
		Prompt:          prompt,
		Stream:          true,
		CachePrompt:     true,
		NPredict:        req.Options.NumPredict,
		NKeep:           req.Options.NumKeep,
		Temperature:     req.Options.Temperature,
		TopK:            req.Options.TopK,
		TopP:            req.Options.TopP,
		MinP:            req.Options.MinP,
		Stop:            req.Options.Stop,
		RepeatPenalty:   req.Options.RepeatPenalty,
		RepeatLastN:     llamaServerRepeatLastN(req.Options.RepeatLastN, s.options.NumCtx),
		FreqPenalty:     req.Options.FrequencyPenalty,
		PresPenalty:     req.Options.PresencePenalty,
		TypicalP:        req.Options.TypicalP,
		Seed:            req.Options.Seed,
		PreservedTokens: llamaServerPreservedTokens(req.PreservedTokens, req.ToolCallTag),
	}

	if req.Logprobs {
		lsReq.NProbs = max(req.TopLogprobs, 1)
	}

	// Handle format: pass JSON schema directly to llama-server, or use grammar
	if len(req.Format) > 0 {
		switch string(req.Format) {
		case `null`, `""`:
			// not set
		case `"json"`:
			lsReq.Grammar = grammarJSON
		default:
			if req.Format[0] == '{' {
				lsReq.JsonSchema = req.Format
			} else {
				return fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", req.Format)
			}
		}
	}

	// A format on a thinking response applies after the closing string, which
	// only a grammar of our own can express, so a schema is converted first.
	if len(req.ThinkingClose) > 0 && (lsReq.Grammar != "" || lsReq.JsonSchema != nil) {
		if lsReq.Grammar == "" {
			grammar, err := s.schemaGrammar(ctx, lsReq.JsonSchema)
			if err != nil {
				return err
			}
			lsReq.Grammar, lsReq.JsonSchema = grammar, nil
		}
		lsReq.Grammar = thinkingGrammar(req.ThinkingClose, lsReq.Grammar)
	}

	autoGrammar := req.Grammar != "" && lsReq.Grammar == "" && lsReq.JsonSchema == nil
	if autoGrammar {
		lsReq.Grammar = req.Grammar
	}

	// Convert media: replace Ollama's stable [img-N] markers with the per-process
	// llama-server media marker and package the matching payloads as base64.
	if len(req.Media) > 0 {
		promptStr, ok := lsReq.Prompt.(string)
		if !ok {
			return api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "model does not support media in tokenized prompts"}
		}
		// llama-server matches them by order, but a renderer can move messages.
		at := make(map[int]int)
		for _, media := range req.Media {
			at[media.ID] = strings.Index(promptStr, fmt.Sprintf("[img-%d]", media.ID))
		}
		ordered := slices.Clone(req.Media)
		slices.SortStableFunc(ordered, func(a, b MediaData) int { return at[a.ID] - at[b.ID] })
		var mediaData []string
		for _, media := range ordered {
			marker := fmt.Sprintf("[img-%d]", media.ID)
			promptStr = strings.Replace(promptStr, marker, s.llamaServerMediaMarker(), 1)
			data, err := llamaServerMediaBytes(media.Data)
			if err != nil {
				return err
			}
			mediaData = append(mediaData, base64.StdEncoding.EncodeToString(data))
		}
		lsReq.Prompt = llamaServerMultimodalPrompt{
			PromptString:   promptStr,
			MultimodalData: mediaData,
		}
	}

	res, err := s.postCompletion(ctx, lsReq)
	// If llama-server can't parse the tool grammar, try once more without it.
	if statusErr, ok := err.(api.StatusError); autoGrammar && ok && statusErr.StatusCode == http.StatusBadRequest &&
		strings.Contains(strings.ToLower(statusErr.ErrorMessage), "failed to parse grammar") {
		slog.Warn("Failed to parse tool grammar, continuing without tool constraints", "error", err)
		lsReq.Grammar = ""
		res, err = s.postCompletion(ctx, lsReq)
	}
	if err != nil {
		return err
	}
	defer res.Body.Close()

	// Parse SSE stream from llama-server. Delay the final Done callback until
	// after the response body is closed because routes may tokenize from that
	// callback to build the final Generate context.
	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	var lastToken string
	var tokenRepeat int
	var finalResp CompletionResponse
	var hasFinalResp bool

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}

			var lsResp llamaServerCompletionResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return fmt.Errorf("error unmarshalling llama-server response: %v", err)
			}
			if lsResp.Error != nil {
				return llamaServerStreamEventError("completion", evt)
			}

			// Token repeat detection
			switch {
			case strings.TrimSpace(lsResp.Content) == lastToken:
				tokenRepeat++
			default:
				lastToken = strings.TrimSpace(lsResp.Content)
				tokenRepeat = 0
			}
			if tokenRepeat > 100 {
				slog.Debug("prediction aborted, token repeat limit reached")
				return fmt.Errorf("prediction aborted, token repeat limit reached")
			}

			if lsResp.Content != "" && !lsResp.Stop {
				fn(CompletionResponse{
					Content:  lsResp.Content,
					Logprobs: convertLogprobs(lsResp.CompletionProbabilities, req.TopLogprobs > 0),
				})
			}

			if lsResp.Stop {
				doneReason := DoneReasonStop
				if lsResp.StopType == "limit" {
					doneReason = DoneReasonLength
				}

				finalResp = CompletionResponse{
					Content:               lsResp.Content,
					Done:                  true,
					DoneReason:            doneReason,
					PromptEvalCount:       lsResp.Timings.promptEvalCount(),
					PromptEvalCachedCount: lsResp.Timings.CacheN,
					PromptEvalDuration:    time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond)),
					EvalCount:             lsResp.Timings.PredictN,
					EvalDuration:          time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond)),
				}
				hasFinalResp = true
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		for scanner.Scan() {
		}

		if err := scanner.Err(); err != nil {
			if err := llamaServerStreamLimitError("response", err); err != nil {
				return err
			}
			return fmt.Errorf("error reading llama-server response: %v", err)
		}

		if err := res.Body.Close(); err != nil {
			return fmt.Errorf("error closing llama-server response: %v", err)
		}

		fn(finalResp)
		return nil
	}

	return s.streamIncompleteError(ctx, "response", scanner)
}

func (s *llamaServerRunner) streamIncompleteError(ctx context.Context, label string, scanner *bufio.Scanner) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := scanner.Err(); err != nil {
		if err := llamaServerStreamLimitError(label, err); err != nil {
			return err
		}
		if strings.Contains(err.Error(), "unexpected EOF") || strings.Contains(err.Error(), "forcibly closed") {
			s.Close()
			msg := s.lastErrMsg()
			if msg == "" {
				msg = err.Error()
			}
			return fmt.Errorf("an error was encountered while running the model: %s", msg)
		}
		return fmt.Errorf("error reading llama-server %s: %v", label, err)
	}

	// Report the incomplete stream without attaching logs that may belong
	// to another request.
	return errors.New("llama-server stream ended without a final response")
}

func llamaServerStreamEventError(operation string, event []byte) error {
	msg := extractLlamaServerErrorMessage(event)
	if msg == "" {
		msg = string(event)
	}
	return fmt.Errorf("llama-server %s error: %s", operation, msg)
}

func (s *llamaServerRunner) postCompletion(ctx context.Context, lsReq llamaServerCompletionRequest) (*http.Response, error) {
	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return nil, fmt.Errorf("failed to marshal completion request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/completion", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return nil, fmt.Errorf("error creating completion request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return nil, err
		}
		slog.Error("llama-server completion error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return nil, fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return nil, errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}

	if res.StatusCode >= 400 {
		defer res.Body.Close()
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return nil, fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return nil, s.generationError(res.StatusCode, bodyBytes)
	}

	return res, nil
}

func llamaServerStreamLimitError(label string, err error) error {
	if !strings.Contains(err.Error(), "token too long") {
		return nil
	}

	return fmt.Errorf("llama-server %s stream event exceeded %d MB limit", label, llamaServerStreamMaxBufferSize/(1000*1000))
}

func (s *llamaServerRunner) generationError(code int, body []byte) error {
	message := s.statusErrorMessage(body)
	if code == http.StatusBadRequest {
		var resp struct {
			Error struct {
				Type string `json:"type"`
				errtypes.PromptTooLongError
			} `json:"error"`
		}
		if json.Unmarshal(body, &resp) == nil && resp.Error.Type == "exceed_context_size_error" && resp.Error.Valid() {
			resp.Error.Message = message
			return resp.Error.PromptTooLongError
		}
	}
	return api.StatusError{StatusCode: code, ErrorMessage: message}
}

func (s *llamaServerRunner) statusErrorMessage(body []byte) string {
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = strings.TrimSpace(string(body))
	}
	statusMsg := s.lastErrMsg()
	if statusMsg == "" {
		return errMsg
	}

	if IsOutOfMemoryMessage(statusMsg) && !strings.Contains(strings.ToLower(errMsg), strings.ToLower(statusMsg)) {
		return strings.TrimSpace(errMsg + "\n" + statusMsg)
	}

	return errMsg
}

// convertLogprobs converts llama-server's completion_probabilities to Ollama's Logprob format.
// includeTop controls whether top alternatives are included in the output.
func convertLogprobs(probs []llamaServerTokenProb, includeTop bool) []Logprob {
	if len(probs) == 0 {
		return nil
	}
	result := make([]Logprob, len(probs))
	for i, p := range probs {
		// llama-server uses "logprob" for log-probs mode, "prob" for sampling-probs mode
		logprob := p.Logprob
		if logprob == 0 && p.Prob != 0 {
			logprob = p.Prob // Use whichever is set
		}
		result[i] = Logprob{
			TokenLogprob: TokenLogprob{
				Token:   p.Token,
				Logprob: logprob,
			},
		}

		if !includeTop {
			continue
		}

		// Convert top logprobs (could be top_logprobs or top_probs depending on mode)
		topProbs := p.TopLogprobs
		if len(topProbs) == 0 {
			topProbs = p.TopProbs
		}
		for _, tp := range topProbs {
			tl := tp.Logprob
			if tl == 0 && tp.Prob != 0 {
				tl = tp.Prob
			}
			result[i].TopLogprobs = append(result[i].TopLogprobs, TokenLogprob{
				Token:   tp.Token,
				Logprob: tl,
			})
		}
	}
	return result
}

func (s *llamaServerRunner) ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error) {
	data, err := s.llamaServerChatRequest(req, false)
	if err != nil {
		return "", err
	}

	body, err := json.Marshal(data)
	if err != nil {
		return "", fmt.Errorf("failed to marshal chat template request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/apply-template", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating chat template request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return "", err
		}
		return "", fmt.Errorf("llama-server apply-template error: %w", err)
	}
	defer res.Body.Close()

	bodyBytes, err := io.ReadAll(res.Body)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server template response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes)}
	}

	var lsResp llamaServerApplyTemplateResponse
	if err := json.Unmarshal(bodyBytes, &lsResp); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server template response: %v", err)
	}
	if lsResp.Error != nil {
		return "", fmt.Errorf("llama-server template error: %v", lsResp.Error)
	}

	return lsResp.Prompt, nil
}

func (s *llamaServerRunner) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	slog.Debug("llama-server chat request", "messages", len(req.Messages), "tools", len(req.Tools))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	release, err := s.acquireSlot(ctx)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting chat request due to client closing the connection")
		}
		return err
	}
	defer release()

	req.Options.NumPredict = boundedNumPredict(req.Options.NumPredict, s.options.NumCtx)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	if s.requestDisablesShift(req.Shift) {
		prompt, err := s.ApplyChatTemplate(ctx, req)
		if err != nil {
			return err
		}
		tokens, err := s.tokenize(ctx, prompt, true)
		if err != nil {
			return err
		}
		req.Options.NumPredict, err = noShiftNumPredict(req.Options.NumPredict, s.options.NumCtx, len(tokens))
		if err != nil {
			return err
		}
	}

	lsReq, err := s.llamaServerChatRequest(req, true)
	if err != nil {
		return err
	}

	buffer := &bytes.Buffer{}
	enc := json.NewEncoder(buffer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(lsReq); err != nil {
		return fmt.Errorf("failed to marshal chat request: %v", err)
	}

	endpoint := fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", s.port)
	serverReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, buffer)
	if err != nil {
		return fmt.Errorf("error creating chat request: %v", err)
	}
	serverReq.Header.Set("Content-Type", "application/json")

	res, err := s.httpClient().Do(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return err
		}
		slog.Error("llama-server chat error", "error", err)
		if msg := s.lastErrMsg(); msg != "" {
			return fmt.Errorf("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details: %s", msg)
		}
		return errors.New("model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details")
	}
	defer res.Body.Close()

	if res.StatusCode >= 400 {
		bodyBytes, err := io.ReadAll(res.Body)
		if err != nil {
			return fmt.Errorf("failed reading llama-server error response: %w", err)
		}

		return s.generationError(res.StatusCode, bodyBytes)
	}

	scanner := bufio.NewScanner(res.Body)
	buf := make([]byte, 0, llamaServerStreamInitialBufferSize)
	scanner.Buffer(buf, llamaServerStreamMaxBufferSize)

	toolCalls := map[int]*llamaServerToolCallAccumulator{}
	var finalResp ChatResponse
	var hasFinalResp bool

	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			line := scanner.Bytes()
			if len(line) == 0 {
				continue
			}
			if bytes.HasPrefix(line, []byte(":")) {
				continue
			}

			evt, ok := bytes.CutPrefix(line, []byte("data: "))
			if !ok {
				evt = line
			}
			if bytes.Equal(evt, []byte("[DONE]")) {
				continue
			}

			var lsResp llamaServerChatResponse
			if err := json.Unmarshal(evt, &lsResp); err != nil {
				return fmt.Errorf("error unmarshalling llama-server chat response: %v", err)
			}
			if lsResp.Error != nil {
				return llamaServerStreamEventError("chat", evt)
			}
			if len(lsResp.Choices) == 0 {
				continue
			}

			choice := lsResp.Choices[0]
			resp := ChatResponse{
				Message: api.Message{
					Role:     "assistant",
					Content:  choice.Delta.Content,
					Thinking: choice.Delta.ReasoningContent,
				},
				Logprobs: convertLogprobs(choice.Logprobs.Content, req.TopLogprobs > 0),
			}

			for _, tc := range choice.Delta.ToolCalls {
				acc := toolCalls[tc.Index]
				if acc == nil {
					acc = &llamaServerToolCallAccumulator{index: tc.Index}
					toolCalls[tc.Index] = acc
				}
				acc.id += tc.ID
				if tc.Function.Name != "" {
					acc.name += tc.Function.Name
				}
				acc.arguments += tc.Function.Arguments
			}

			if choice.FinishReason != nil {
				doneReason := DoneReasonStop
				if *choice.FinishReason == "length" {
					doneReason = DoneReasonLength
				}

				resp.Done = true
				resp.DoneReason = doneReason
				resp.PromptEvalCount = lsResp.Timings.promptEvalCount()
				resp.PromptEvalCachedCount = lsResp.Timings.CacheN
				resp.PromptEvalDuration = time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond))
				resp.EvalCount = lsResp.Timings.PredictN
				resp.EvalDuration = time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond))
				toolCalls, err := accumulatedToolCalls(toolCalls, req.DropIncompleteToolCalls && doneReason == DoneReasonLength)
				if err != nil {
					return err
				}
				resp.Message.ToolCalls = toolCalls
				finalResp = resp
				hasFinalResp = true
				break
			}

			if resp.Message.Content != "" || resp.Message.Thinking != "" || len(resp.Logprobs) > 0 {
				fn(resp)
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		for scanner.Scan() {
		}

		if err := scanner.Err(); err != nil {
			if err := llamaServerStreamLimitError("chat response", err); err != nil {
				return err
			}
			return fmt.Errorf("error reading llama-server chat response: %v", err)
		}

		if err := res.Body.Close(); err != nil {
			return fmt.Errorf("error closing llama-server chat response: %v", err)
		}

		fn(finalResp)
		return nil
	}

	return s.streamIncompleteError(ctx, "chat response", scanner)
}

type llamaServerToolCallAccumulator struct {
	index     int
	id        string
	name      string
	arguments string
}

type llamaServerChatToolCall struct {
	ID       string `json:"id,omitempty"`
	Index    int    `json:"index"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

func accumulatedToolCalls(accs map[int]*llamaServerToolCallAccumulator, dropIncomplete bool) ([]api.ToolCall, error) {
	if len(accs) == 0 {
		return nil, nil
	}

	maxIndex := 0
	for index := range accs {
		maxIndex = max(maxIndex, index)
	}

	toolCalls := make([]api.ToolCall, 0, len(accs))
	for index := 0; index <= maxIndex; index++ {
		acc := accs[index]
		if acc == nil {
			continue
		}
		if dropIncomplete {
			// Decode distinguishes an unfinished value from malformed JSON.
			err := json.NewDecoder(strings.NewReader(acc.arguments)).Decode(new(json.RawMessage))
			if acc.name == "" || err == io.EOF || err == io.ErrUnexpectedEOF {
				continue
			}
		}

		var args api.ToolCallFunctionArguments
		if strings.TrimSpace(acc.arguments) != "" {
			if err := json.Unmarshal([]byte(acc.arguments), &args); err != nil {
				return nil, fmt.Errorf("llama-server returned invalid tool call arguments for %q: %w", acc.name, err)
			}
		}

		toolCalls = append(toolCalls, api.ToolCall{
			ID: acc.id,
			Function: api.ToolCallFunction{
				Index:     acc.index,
				Name:      acc.name,
				Arguments: args,
			},
		})
	}

	return toolCalls, nil
}

func (s *llamaServerRunner) llamaServerChatRequest(req ChatRequest, stream bool) (map[string]any, error) {
	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	messages := make([]map[string]any, 0, len(req.Messages))
	for _, msg := range req.Messages {
		converted, err := llamaServerChatMessage(MessageFromAPI(msg))
		if err != nil {
			return nil, err
		}
		messages = append(messages, converted)
	}

	body := map[string]any{
		"messages":          messages,
		"stream":            stream,
		"cache_prompt":      true,
		"n_predict":         req.Options.NumPredict,
		"n_keep":            req.Options.NumKeep,
		"temperature":       req.Options.Temperature,
		"top_k":             req.Options.TopK,
		"top_p":             req.Options.TopP,
		"min_p":             req.Options.MinP,
		"stop":              req.Options.Stop,
		"repeat_penalty":    req.Options.RepeatPenalty,
		"repeat_last_n":     llamaServerRepeatLastN(req.Options.RepeatLastN, s.options.NumCtx),
		"frequency_penalty": req.Options.FrequencyPenalty,
		"presence_penalty":  req.Options.PresencePenalty,
		"typical_p":         req.Options.TypicalP,
		"seed":              req.Options.Seed,
	}
	if len(req.Tools) > 0 {
		body["tools"] = req.Tools
	}
	if req.Logprobs {
		body["logprobs"] = true
		body["top_logprobs"] = max(req.TopLogprobs, 1)
	}
	if kwargs := llamaServerChatTemplateKwargs(req.Think); kwargs != nil {
		body["chat_template_kwargs"] = kwargs
	}
	if format, err := llamaServerChatResponseFormat(req.Format); err != nil {
		return nil, err
	} else if format != nil {
		body["response_format"] = format
	}

	return body, nil
}

func llamaServerChatTemplateKwargs(think *api.ThinkValue) map[string]any {
	if think == nil {
		return nil
	}

	kwargs := map[string]any{
		"enable_thinking": think.Bool(),
	}
	if think.IsString() {
		if effort := think.String(); effort != "" {
			kwargs["reasoning_effort"] = effort
		}
	}
	return kwargs
}

func llamaServerChatMessage(msg Message) (map[string]any, error) {
	converted := map[string]any{
		"role": msg.Role,
	}
	if msg.ToolCallID != "" {
		converted["tool_call_id"] = msg.ToolCallID
	}
	if msg.ToolName != "" {
		converted["name"] = msg.ToolName
	}
	if len(msg.ToolCalls) > 0 {
		toolCalls, err := llamaServerChatToolCalls(msg.ToolCalls)
		if err != nil {
			return nil, err
		}
		converted["tool_calls"] = toolCalls
	}

	if len(msg.Media) == 0 {
		converted["content"] = msg.Content
		return converted, nil
	}

	parts := make([]map[string]any, 0, len(msg.Media)+1)
	if msg.Content != "" {
		parts = append(parts, map[string]any{
			"type": "text",
			"text": msg.Content,
		})
	}
	for _, media := range msg.Media {
		part, err := llamaServerChatMediaPart(media)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	converted["content"] = parts
	return converted, nil
}

func llamaServerChatMediaPart(media MediaData) (map[string]any, error) {
	if format, ok := AudioFormat(media.Data); ok {
		return map[string]any{
			"type": "input_audio",
			"input_audio": map[string]any{
				"data":   base64.StdEncoding.EncodeToString(media.Data),
				"format": format,
			},
		}, nil
	}

	data, err := llamaServerMediaBytes(media.Data)
	if err != nil {
		return nil, err
	}
	mime := http.DetectContentType(data)
	if !strings.HasPrefix(mime, "image/") {
		mime = "image/jpeg"
	}
	return map[string]any{
		"type": "image_url",
		"image_url": map[string]any{
			"url": "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data),
		},
	}, nil
}

func llamaServerMediaBytes(data []byte) ([]byte, error) {
	if http.DetectContentType(data) != "image/webp" {
		return data, nil
	}

	img, err := webp.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode WebP image: %w", err)
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, fmt.Errorf("encode WebP image as PNG: %w", err)
	}
	return buf.Bytes(), nil
}

func llamaServerChatToolCalls(tcs []api.ToolCall) ([]llamaServerChatToolCall, error) {
	toolCalls := make([]llamaServerChatToolCall, len(tcs))
	for i, tc := range tcs {
		toolCalls[i].ID = tc.ID
		toolCalls[i].Index = tc.Function.Index
		toolCalls[i].Type = "function"
		toolCalls[i].Function.Name = tc.Function.Name

		args, err := json.Marshal(tc.Function.Arguments)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal tool call arguments for %q: %w", tc.Function.Name, err)
		}
		toolCalls[i].Function.Arguments = string(args)
	}

	return toolCalls, nil
}

func llamaServerChatResponseFormat(format json.RawMessage) (map[string]any, error) {
	if len(format) == 0 {
		return nil, nil
	}

	switch string(format) {
	case `null`, `""`:
		return nil, nil
	case `"json"`:
		return map[string]any{"type": "json_object"}, nil
	default:
		if format[0] != '{' {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		var schema map[string]any
		if err := json.Unmarshal(format, &schema); err != nil {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		return map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "schema",
				"schema": schema,
			},
		}, nil
	}
}

func (s *llamaServerRunner) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	release, err := s.acquireSlot(ctx)
	if err != nil {
		return nil, 0, err
	}
	defer release()

	var prompt any = input
	if len(media) > 0 {
		if len(s.launch.projectors) == 0 {
			return nil, 0, api.StatusError{StatusCode: http.StatusNotImplemented, ErrorMessage: "model does not support media embeddings"}
		}
		multimodal := llamaServerMultimodalPrompt{PromptString: input + strings.Repeat(s.llamaServerMediaMarker(), len(media))}
		for _, m := range media {
			data, err := llamaServerMediaBytes(m)
			if err != nil {
				return nil, 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
			}
			multimodal.MultimodalData = append(multimodal.MultimodalData, base64.StdEncoding.EncodeToString(data))
		}
		prompt = multimodal
	}

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return nil, 0, err
	} else if status != ServerStatusReady {
		return nil, 0, fmt.Errorf("unexpected server status: %s", status)
	}

	// Use "input" field (not "content") to get the OAI-compatible response format
	// which includes tokens_evaluated for prompt token counting
	req := map[string]any{"input": prompt}
	if s.rawEmbeddings {
		req["embd_normalize"] = -1
	}
	data, err := json.Marshal(req)
	if err != nil {
		return nil, 0, fmt.Errorf("error marshaling embed data: %w", err)
	}

	// Use /v1/embeddings (OAI-compatible) to get tokens_evaluated in the response
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, 0, fmt.Errorf("error creating embed request: %w", err)
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, 0, fmt.Errorf("do embedding request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, 0, fmt.Errorf("error reading embed response: %w", err)
	}

	if resp.StatusCode >= 400 {
		statusCode, errMsg := normalizeEmbeddingError(resp.StatusCode, body)
		return nil, 0, api.StatusError{StatusCode: statusCode, ErrorMessage: errMsg}
	}

	// With "input" field, llama-server returns OAI-compatible format:
	//   {"data": [{"embedding": [0.1, ...], "tokens_evaluated": N}], "usage": {"prompt_tokens": N}}
	// With "content" field, it returns:
	//   [{"embedding": [[0.1, ...]], "index": 0}]
	var oaiResp struct {
		Data []struct {
			Embedding       json.RawMessage `json:"embedding"`
			TokensEvaluated int             `json:"tokens_evaluated"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(body, &oaiResp); err == nil && len(oaiResp.Data) > 0 {
		var embedding []float32
		if err := json.Unmarshal(oaiResp.Data[0].Embedding, &embedding); err != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w", err)
		}
		promptTokens := oaiResp.Usage.PromptTokens
		if promptTokens == 0 {
			promptTokens = oaiResp.Data[0].TokensEvaluated
		}
		return embedding, promptTokens, nil
	}

	// Fallback: non-OAI array format [{"embedding": [[0.1, ...]], "index": 0}]
	var results []struct {
		Embedding json.RawMessage `json:"embedding"`
	}
	if err := json.Unmarshal(body, &results); err != nil {
		return nil, 0, fmt.Errorf("unmarshal embedding response: %w", err)
	}
	if len(results) == 0 {
		return nil, 0, fmt.Errorf("empty embedding response")
	}

	var embedding []float32
	if err := json.Unmarshal(results[0].Embedding, &embedding); err != nil {
		var nested [][]float32
		if err2 := json.Unmarshal(results[0].Embedding, &nested); err2 != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding values: %w (also tried nested: %w)", err, err2)
		}
		if len(nested) > 0 {
			embedding = nested[0]
		}
	}

	return embedding, 0, nil
}

func normalizeEmbeddingError(statusCode int, body []byte) (int, string) {
	raw := strings.TrimSpace(string(body))
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = raw
	}

	if isEmbeddingInputLimitError(errMsg) || isEmbeddingInputLimitError(raw) {
		// 413 (Request Entity Too Large) distinguishes "input too long" from
		// other 400s so the server's truncate-and-retry path can tell a real
		// length problem apart from unrelated validation.
		return http.StatusRequestEntityTooLarge, "the input length exceeds the context length"
	}

	return statusCode, errMsg
}

func extractLlamaServerErrorMessage(body []byte) string {
	var resp struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil || len(resp.Error) == 0 {
		return ""
	}

	var msg string
	if err := json.Unmarshal(resp.Error, &msg); err == nil {
		return strings.TrimSpace(msg)
	}

	var nested struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(resp.Error, &nested); err == nil {
		return strings.TrimSpace(nested.Message)
	}

	return ""
}

const promptTooLongMessage = "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length"

func isEmbeddingInputLimitError(errMsg string) bool {
	msg := strings.ToLower(errMsg)
	return strings.Contains(msg, "too large") ||
		strings.Contains(msg, "context size") ||
		strings.Contains(msg, "context length") ||
		strings.Contains(msg, "physical batch size") ||
		strings.Contains(msg, "exceeds the available context")
}

func (s *llamaServerRunner) tokenize(ctx context.Context, content any, addSpecial bool) ([]int, error) {
	return s.tokenizeRequest(ctx, content, addSpecial, nil)
}

// textSeparator splits the texts of one /tokenize request: llama-server
// passes token IDs through, and text never tokenizes to a negative ID.
const textSeparator = -1

// tokenizeTexts tokenizes each text with special tokens off.
func (s *llamaServerRunner) tokenizeTexts(ctx context.Context, texts []string) ([][]int, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	content := make([]any, 0, 2*len(texts))
	for i, text := range texts {
		if i > 0 {
			content = append(content, textSeparator)
		}
		content = append(content, text)
	}
	parseSpecial := false
	tokens, err := s.tokenizeRequest(ctx, content, false, &parseSpecial)
	if err != nil {
		return nil, err
	}
	out := make([][]int, 0, len(texts))
	start := 0
	for i, token := range tokens {
		if token == textSeparator {
			out = append(out, tokens[start:i])
			start = i + 1
		}
	}
	out = append(out, tokens[start:])
	if len(out) != len(texts) {
		return nil, fmt.Errorf("tokenize returned %d texts, want %d", len(out), len(texts))
	}
	return out, nil
}

func (s *llamaServerRunner) tokenizeRequest(ctx context.Context, content any, addSpecial bool, parseSpecial *bool) ([]int, error) {
	req := struct {
		Content      any   `json:"content"`
		AddSpecial   bool  `json:"add_special,omitempty"`
		ParseSpecial *bool `json:"parse_special,omitempty"`
	}{
		Content:      content,
		AddSpecial:   addSpecial,
		ParseSpecial: parseSpecial,
	}

	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/tokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return nil, err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("tokenize error: %s", body)
	}

	var result struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, err
	}

	return result.Tokens, nil
}

// TokenizeSegments returns the tokens a completion of prompt would use.
func (s *llamaServerRunner) TokenizeSegments(ctx context.Context, prompt string, segments []PromptSegment) ([]int, error) {
	segmented, err := s.segmentedPrompt(ctx, prompt, segments, 0)
	if err != nil {
		return nil, err
	}
	if segmented == nil {
		return s.Tokenize(ctx, prompt)
	}
	return s.tokenize(ctx, segmented, false)
}

var _ SegmentTokenizer = (*llamaServerRunner)(nil)

// Tokenize calls llama-server's /tokenize endpoint.
func (s *llamaServerRunner) Tokenize(ctx context.Context, content string) ([]int, error) {
	return s.tokenize(ctx, content, false)
}

// Detokenize calls llama-server's /detokenize endpoint.
func (s *llamaServerRunner) Detokenize(ctx context.Context, tokens []int) (string, error) {
	data, err := json.Marshal(map[string][]int{"tokens": tokens})
	if err != nil {
		return "", err
	}

	r, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/detokenize", s.port), bytes.NewBuffer(data))
	if err != nil {
		return "", err
	}
	r.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(r)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("detokenize error: %s", body)
	}

	var result struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return "", err
	}

	return result.Content, nil
}

func (s *llamaServerRunner) Close() error {
	return errors.Join(s.stopProcess(), s.removeSplitDirs())
}

func (s *llamaServerRunner) stopProcess() error {
	if s.cmd != nil && s.cmd.Process != nil {
		if s.cmd.ProcessState != nil {
			return nil
		}
		slog.Debug("stopping llama-server", "pid", s.Pid())
		if err := s.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			return err
		}
		if s.done != nil {
			slog.Debug("waiting for llama-server to exit", "pid", s.Pid())
			<-s.done
		}
		slog.Debug("llama-server stopped", "pid", s.Pid())
	}
	return nil
}

// llama-server numbers GPUs from zero in the order GetDevicesEnv exposes them.
// The scheduler picks one backend, and Vulkan only filters single-GPU loads.
func (s *llamaServerRunner) logDeviceName(i int) string {
	gpu := s.gpus[i]
	if gpu.Library == "CUDA" || gpu.Library == "ROCm" || (gpu.Library == "Vulkan" && len(s.gpus) == 1) {
		if prefix := strings.TrimRight(gpu.Name, "0123456789"); prefix != gpu.Name {
			return prefix + strconv.Itoa(i)
		}
	}
	return gpu.Name
}

// GetDeviceInfos subtracts this runner's allocations from the smaller of
// total VRAM and the free VRAM reported at load time.
func (s *llamaServerRunner) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if len(s.gpus) == 0 {
		return nil
	}
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	infos := slices.Clone(s.gpus)
	for i, gpu := range s.gpus {
		name := s.logDeviceName(i)
		free := gpu.TotalMemory
		if reported, ok := s.systemFreeAtLoad[name]; ok {
			free = min(free, reported)
		}
		infos[i].FreeMemory = free - min(free, s.vramByDevice[name])
	}
	return infos
}

// MemorySize returns total and GPU memory usage parsed from llama-server's
// post-load log output. The draft and projector can run on CPU even with all text layers on GPU.
func (s *llamaServerRunner) MemorySize() (total, vram uint64) {
	s.memoryMu.RLock()
	memTotal := s.memTotal
	memGPU := s.memGPU
	memAuxCPU := s.memAuxCPU
	memModelFileBacked := s.memModelFileBacked
	memCPUMappedModel := s.memCPUMappedModel
	totalLayers := s.totalLayers
	gpuLayers := s.gpuLayers
	gpuLayerOverflow := s.gpuLayerOverflow
	s.memoryMu.RUnlock()

	if memTotal > 0 {
		total, vram = memTotal, memGPU
		// With mmap, llama-server reports each CPU_Mapped model buffer as the
		// file-offset span of its CPU-resident tensors. During partial offload
		// that span covers nearly the whole file (the first and last tensors
		// stay on CPU), re-counting weights already held in device buffers.
		// Only buffers that mirror the on-disk file can overlap this way;
		// repacked copies such as CPU_REPACK are separate real allocations and
		// must be left intact. Weights cannot exceed the model file on disk, so
		// trim that overlap from the mmap-backed (reclaimable page cache) portion.
		if memCPUMappedModel > 0 {
			if modelSize := modelFileSize(s.modelPath, s.metadata); modelSize > 0 && memModelFileBacked > modelSize {
				total -= min(memCPUMappedModel, memModelFileBacked-modelSize)
			}
		}
		if totalLayers > 0 && gpuLayers >= totalLayers && gpuLayerOverflow == 0 {
			total = vram + memAuxCPU
		}
		return total, vram
	}
	// Fallback: use model file size as a rough proxy
	slog.Debug("llama-server buffer sizes not available, falling back to file size estimate", "model", s.modelPath)
	if modelSize := modelFileSize(s.modelPath, s.metadata); modelSize > 0 {
		total = modelSize
		vram = total
	}
	return total, vram
}

// llamaServerMaxUbatch is the largest physical batch (-ub) the automatic
// batch selection passes to llama-server. A sliding-window cache holds the
// window plus one batch, so the window is sized with the larger of this and
// an explicit num_batch, which appendBatchArgs passes through as -ub.
const llamaServerMaxUbatch = 2048

// llamaServerDraftCacheType is the cache type of a draft context, the MTP
// draft context included. llama-server takes it from --cache-type-k-draft
// and --cache-type-v-draft, which Ollama does not pass, so it stays at
// llama.cpp's default whatever the main context's cache type is.
const llamaServerDraftCacheType = "f16"

// PredictServerVRAM estimates VRAM usage for a model without spawning llama-server.
// Weights use the model file size, which also covers a projector stored in the
// same file. The KV cache follows llama.cpp's per-layer allocation. The compute
// graph and the recurrent state of hybrid models are not counted; the
// scheduler's headroom absorbs them. opts is the request's options: an
// explicit num_batch widens a sliding window (the automatic batch, chosen
// later, never exceeds llamaServerMaxUbatch), and draft_num_predict turns on
// the MTP draft context, which holds the cache of a model's MTP layers.
func PredictServerVRAM(modelPath string, f *gguf.Model, numCtx, numParallel int, opts api.Options) uint64 {
	weights := modelFileSize(modelPath, f)
	kvCache := predictKVCache(f.KV(), numCtx, numParallel, opts.NumBatch, opts.DraftNumPredict > 0, envconfig.KvCacheType())

	return weights + kvCache
}

// predictKVCache mirrors llama.cpp's KV cache allocation. Each layer stores
// key_length and value_length values per KV head for every cell. Layers with
// no KV heads (recurrent layers in hybrid models) store nothing, as do the
// layers kvCacheLayers rules out. Layers marked in sliding_window_pattern
// store only the window, and non-causal models (embedding encoders) keep no
// cache at all. Context padding follows partitioned caches, conservatively
// covering the unified caches used for decision requests. MTP layers are
// held by the draft context, in llamaServerDraftCacheType.
func predictKVCache(kv *gguf.Metadata, numCtx, numParallel, numBatch int, mtpDraft bool, cacheType string) uint64 {
	if !kv.Bool("attention.causal", true) {
		return 0
	}

	layers := int(kv.BlockCount())
	headCount := layerValues(kv, "attention.head_count", layers, nil)
	if len(headCount) == 0 || headCount[0] == 0 {
		return 0
	}
	headCountKV := layerValues(kv, "attention.head_count_kv", layers, headCount)
	ownCache := kvCacheLayers(kv, layers, mtpDraft)
	trunk := kvCacheTrunkLayers(kv, layers)
	keysOnly := kvCacheKeysOnly(kv)
	indexer := kvCacheIndexerWidth(kv)

	headK := kv.Uint("attention.key_length", kv.EmbeddingLength()/headCount[0])
	headV := kv.Uint("attention.value_length", kv.EmbeddingLength()/headCount[0])
	headKSWA := kv.Uint("attention.key_length_swa", headK)
	headVSWA := kv.Uint("attention.value_length_swa", headV)

	// Only the per-layer array form is read. A scalar pattern's meaning depends
	// on the architecture, so those models are sized as if every layer were full.
	swa := kv.KeyValue("attention.sliding_window_pattern").Bools()
	window := kv.Uint("attention.sliding_window")
	if len(swa) != layers || window == 0 {
		swa = nil
	}

	cells := uint64(max(numCtx, 0))
	// llama_context pads the total context, then each parallel sequence.
	sequences := uint64(max(numParallel, 1))
	cells = (cells + 255) / 256 * 256
	cells = (cells/sequences + 255) / 256 * 256 * sequences
	ubatch := uint64(max(llamaServerMaxUbatch, numBatch))
	swaCells := min(cells, uint64(max(numParallel, 1))*(window+ubatch))
	swaCells = (swaCells + 255) / 256 * 256

	widthK := make([]uint64, layers)
	widthV := make([]uint64, layers)
	var widestV uint64
	for il := range layers {
		k, v := headK, headV
		if swa != nil && swa[il] {
			k, v = headKSWA, headVSWA
		}
		if keysOnly {
			v = 0
		}
		widthK[il] = headCountKV[il] * k
		widthV[il] = headCountKV[il] * v
		widestV = max(widestV, widthV[il])
	}

	// A quantized V cache requires flash attention, which stores V as is.
	// Without flash attention llama.cpp transposes V and pads every layer to
	// the widest one, counting layers with no cache of their own, so
	// unquantized caches are sized that way. The indexer cache has no V.
	mainBytesPer32 := kvCacheBytesPer32(cacheType)
	draftBytesPer32 := kvCacheBytesPer32(llamaServerDraftCacheType)
	unquantized := kvCacheBytesPer32("f16")

	// Every cell count is a multiple of 256, so the division is exact.
	var bytes uint64
	for il := range layers {
		if widthK[il] == 0 || !ownCache[il] {
			continue
		}

		bytesPer32 := mainBytesPer32
		if il >= trunk {
			bytesPer32 = draftBytesPer32
		}

		v := widthV[il]
		if bytesPer32 >= unquantized {
			v = widestV
		}

		layerCells := cells
		if swa != nil && swa[il] {
			layerCells = swaCells
		}

		bytes += (widthK[il] + v + indexer) * layerCells * bytesPer32 / 32
	}

	return bytes
}

// kvCacheLayers reports which layers get a KV cache of their own in the main
// context. Beyond layers with no KV heads, llama.cpp gives none to:
//
//   - MTP layers, the layers from kvCacheTrunkLayers on. Their cache lives
//     in the MTP draft context, which exists only when drafting is on.
//   - recurrent layers of qwen3next, qwen35, qwen35moe and qwen4exp, which
//     are marked by attention.recurrent_layers, or else are every layer but
//     each full_attention_interval-th (4 when the key is missing).
//   - the gemma layers that read an earlier layer's cache: the last
//     attention.shared_kv_layers of gemma4, and layer 20 onward of gemma3n.
//
// These rules are per architecture in llama.cpp, so only the architectures
// checked there are listed. Any other is sized as if every layer had a
// cache, which can only overestimate.
func kvCacheLayers(kv *gguf.Metadata, layers int, mtpDraft bool) []bool {
	own := slices.Repeat([]bool{true}, layers)
	arch := kv.Architecture()

	trunk := kvCacheTrunkLayers(kv, layers)
	for il := trunk; il < layers; il++ {
		own[il] = mtpDraft
	}

	shared := trunk
	switch arch {
	case "qwen3next", "qwen35", "qwen35moe", "qwen4exp":
		recurrent := kv.KeyValue("attention.recurrent_layers").Bools()
		interval := int(kv.Uint("full_attention_interval", 4))
		for il := range trunk {
			if len(recurrent) == layers {
				own[il] = !recurrent[il]
			} else if interval > 0 {
				own[il] = (il+1)%interval == 0
			}
		}
	case "gemma4":
		if n := int(kv.Uint("attention.shared_kv_layers")); n > 0 && n < layers {
			shared = layers - n
		}
	case "gemma3n":
		shared = min(20, layers)
	}
	for il := shared; il < trunk; il++ {
		own[il] = false
	}

	return own
}

// kvCacheTrunkLayers returns how many of a model's layers the main context
// runs. The rest, the last nextn_predict_layers blocks, are MTP layers. A
// graniteswitch model reuses the key for a router layer the trunk attends,
// so all of its layers are trunk layers.
func kvCacheTrunkLayers(kv *gguf.Metadata, layers int) int {
	nextn := int(kv.Uint("nextn_predict_layers"))
	if nextn <= 0 || nextn >= layers || kv.Architecture() == "graniteswitch" {
		return layers
	}
	return layers - nextn
}

// kvCacheIndexerWidth returns the values per cell of the indexer cache that
// a qwen4exp layer holds beside its KV cache. Sparse attention picks the
// cells to attend from it. It stores keys only, for one head, in the K cache
// type: the raw key and the pooled key side by side, each
// attention.indexer.key_length wide. The MTP layer has one too.
func kvCacheIndexerWidth(kv *gguf.Metadata) uint64 {
	if kv.Architecture() != "qwen4exp" {
		return 0
	}
	return 2 * kv.Uint("attention.indexer.key_length")
}

// kvCacheKeysOnly reports a multi-head latent attention cache, which stores K
// and no V. Other architectures with the MLA keys also allocate an indexer
// cache that is not estimated here, so they keep the V term as cover.
func kvCacheKeysOnly(kv *gguf.Metadata) bool {
	return kv.Architecture() == "deepseek2" &&
		kv.Uint("attention.key_length_mla") > 0 &&
		kv.Uint("attention.value_length_mla") > 0
}

// layerValues returns one value per layer for key. GGUF stores these either as
// a single number shared by every layer or as an array with one entry per
// layer. An array of the wrong length is read as its largest entry everywhere,
// which can only overestimate.
func layerValues(kv *gguf.Metadata, key string, layers int, fallback []uint64) []uint64 {
	value := kv.KeyValue(key)
	values := value.Uints()
	if len(values) == 0 {
		for _, n := range value.Ints() {
			if n < 0 {
				return fallback
			}
			values = append(values, uint64(n))
		}
	}

	if len(values) == layers {
		return values
	}
	if len(values) > 0 {
		return slices.Repeat([]uint64{slices.Max(values)}, layers)
	}
	if n, ok := kv.UintOK(key); ok {
		return slices.Repeat([]uint64{n}, layers)
	}
	return fallback
}

// kvCacheBytesPer32 returns the bytes llama.cpp uses to store 32 cache values
// of the given type. Unknown and unset types count as f16, llama.cpp's default.
func kvCacheBytesPer32(cacheType string) uint64 {
	switch strings.ToLower(cacheType) {
	case "f32":
		return 128
	case "q8_0":
		return 34
	case "q5_1":
		return 24
	case "q5_0":
		return 22
	case "q4_1":
		return 20
	case "q4_0", "iq4_nl":
		return 18
	default:
		return 64
	}
}

// memoryParsingWriter tracks allocations per device from llama-server logs.
// The main model and draft have separate weights and caches, but their
// schedulers can share compute buffers. An embedded draft reuses the main
// weights and logs no additional model buffers.
//
// Parsed line formats (all backends):
//
//	CUDA0 model buffer size =   852.89 MiB
//	CUDA0 KV buffer size =  1920.00 MiB
//	CUDA0 compute buffer size =   378.04 MiB
//	CPU_Mapped model buffer size =   308.23 MiB
//	CUDA_Host compute buffer size =   268.05 MiB
//	MTL0_Mapped model buffer size =  1918.35 MiB
//	ROCm0 model buffer size =  1918.35 MiB
//	llama_context:         CUDA0 layer input buffer size =     4.00 MiB (16 layers)
//	init_rotation:         CUDA0 rotation buffer size =    23.04 MiB
//	main: CUDA0 h_nextn buffer size =    32.00 MiB  (b12257: emitted as h_nextn_dev_alloc: MTL0 ... = 16.01 MiB)
type memoryParsingWriter struct {
	inner         io.Writer
	runner        *llamaServerRunner
	buffers       map[memoryBufferKey]uint64
	partial       strings.Builder
	loadingDraft  bool
	draftOnCPU    bool
	sharedCompute bool
}

type memoryBufferKey struct {
	component string
	backend   string
	kind      string
	draft     bool
}

// deviceFreeRegex matches per-device free VRAM reported at model load time:
//
//	using device CUDA0 (NVIDIA GeForce RTX 4060 Ti) (0000:01:00.0) - 15221 MiB free
//	using device MTL0 (Apple M5 Max) (unknown id) - 110100 MiB free
//	using device ROCm0 (AMD Radeon RX 6800) (0000:06:00.0) - 16196 MiB free
var deviceFreeRegex = regexp.MustCompile(`using device (\S+)\s+\(.*\)\s+-\s+(\d+)\s+MiB free`)

// Projector weights are reported separately from the compute buffers.
var projectorBackendRegex = regexp.MustCompile(`mtmd_backends: using (\S+) backend`)

// Different components (e.g. llama_context and mtmd) can own buffers of the same kind.
var bufferSizeRegex = regexp.MustCompile(`^[^:]*?([A-Za-z_][A-Za-z0-9_]*):\s+(\S+)\s+` +
	`(layer input|rotation|h_nextn|model|LoRA|KV|compute|output|RS|DSV4 (?:csa|hca|lid) state|MoE cache)(?:\s+buffer)? size\s*=\s*([\d.]+)\s*MiB`)

var (
	offloadedLayersRegex      = regexp.MustCompile(`offloaded\s+(\d+)/(\d+)\s+layers to GPU`)
	fitOverflowingLayersRegex = regexp.MustCompile(`common_params_fit_impl:\s+-\s+.+:\s+\d+\s+layers\s+\(\s*(\d+)\s+overflowing\)`)
)

// isGPUBuffer returns true if the backend buffer name represents GPU memory.
// CPU, BLAS, AMX, and host-pinned buffers (*_Host) are not GPU memory.
// Device-mapped buffers (e.g., MTL0_Mapped) ARE GPU memory — they're model
// weights in device-accessible memory. Only CPU_Mapped is CPU memory.
func isGPUBuffer(name string) bool {
	if name == "CPU" || name == "BLAS" || name == "AMX" || strings.HasPrefix(name, "CPU_") {
		return false
	}
	if strings.HasSuffix(name, "_Host") {
		return false
	}
	return true
}

// deviceName returns the base device name for per-device VRAM tracking.
// Strips suffixes like _Mapped, _REPACK so that e.g. "MTL0_Mapped" is
// tracked under "MTL0" alongside "MTL0 KV buffer" and "MTL0 compute buffer".
func deviceName(backendName string) string {
	for _, suffix := range []string{"_Mapped", "_REPACK", "_Private"} {
		if strings.HasSuffix(backendName, suffix) {
			return strings.TrimSuffix(backendName, suffix)
		}
	}
	return backendName
}

func (w *memoryParsingWriter) Write(b []byte) (int, error) {
	if r := w.runner; r != nil && len(b) > 0 {
		r.noteLoadActivity(time.Now())

		// A pipe write can split any line, including the switch to the draft.
		r.memoryMu.Lock()
		for line := range bytes.Lines(b) {
			w.partial.Write(line)
			if line[len(line)-1] == '\n' {
				w.parseLineLocked(w.partial.String())
				w.partial.Reset()
			} else if w.partial.Len() > bufio.MaxScanTokenSize {
				w.partial.Reset()
			}
		}
		r.memoryMu.Unlock()
	}
	return w.inner.Write(b)
}

func (w *memoryParsingWriter) parseLineLocked(line string) {
	r := w.runner
	switch {
	case strings.Contains(line, "common_speculative_init_result: loading draft model"),
		strings.Contains(line, "common_speculative_init_result: creating MTP draft context"):
		w.loadingDraft, w.draftOnCPU, w.sharedCompute = true, false, false
	case w.loadingDraft && (strings.Contains(line, "no implementations specified for speculative decoding") ||
		strings.Contains(line, "speculative decoding not supported by this context") ||
		strings.Contains(line, "failed to initialize speculative decoding context")):
		// llama-server frees the draft if speculation cannot start.
		for k := range w.buffers {
			if k.draft {
				delete(w.buffers, k)
			}
		}
		w.loadingDraft = false
		w.updateRunnerMemoryLocked()
	case strings.HasSuffix(strings.TrimSpace(line), ": model loaded"):
		w.loadingDraft = false
	case strings.Contains(line, "sched_new: sharing the compute buffers"):
		w.sharedCompute = true
	case strings.Contains(line, "sched_reserve: flash attention disabled, recreating the memory"):
		for k := range w.buffers {
			if k.draft == w.loadingDraft && (k.kind == "KV" || k.kind == "RS" || k.kind == "rotation") {
				delete(w.buffers, k)
			}
		}
		w.updateRunnerMemoryLocked()
	case strings.Contains(line, "buffer size"), strings.Contains(line, "MoE cache size"):
		m := bufferSizeRegex.FindStringSubmatch(line)
		if m == nil {
			return
		}
		if mib, err := strconv.ParseFloat(m[4], 64); err == nil {
			key := memoryBufferKey{component: m[1], backend: m[2], kind: m[3]}
			w.recordBufferLocked(key, uint64(mib*bytesPerMiB))
		}
	case r.launch.mmprojMemory > 0 && strings.Contains(line, "mtmd_backends:"):
		// Audio and vision can report the same projector. Count its weights once.
		if m := projectorBackendRegex.FindStringSubmatch(line); m != nil {
			w.recordBufferLocked(memoryBufferKey{backend: m[1], kind: "projector"}, r.launch.mmprojMemory)
		}
	default:
		w.parsePlacementLocked(line)
	}
}

func (w *memoryParsingWriter) parsePlacementLocked(line string) {
	s := w.runner
	if m := offloadedLayersRegex.FindStringSubmatch(line); m != nil {
		loaded, loadedErr := strconv.ParseUint(m[1], 10, 64)
		total, totalErr := strconv.ParseUint(m[2], 10, 64)
		if loadedErr == nil && totalErr == nil {
			if w.loadingDraft {
				w.draftOnCPU = loaded < total
			} else {
				s.gpuLayers, s.totalLayers = loaded, total
			}
		}
	}
	// The draft reports free memory after the main model has loaded.
	if w.loadingDraft {
		return
	}
	if m := deviceFreeRegex.FindStringSubmatch(line); m != nil {
		if mib, err := strconv.ParseUint(m[2], 10, 64); err == nil {
			s.systemFreeAtLoad[m[1]] = mib * bytesPerMiB
		}
	}
	if m := fitOverflowingLayersRegex.FindStringSubmatch(line); m != nil {
		if overflowing, err := strconv.Atoi(m[1]); err == nil {
			s.gpuLayerOverflow += overflowing
		}
	}
}

func (w *memoryParsingWriter) recordBufferLocked(key memoryBufferKey, size uint64) {
	if w.buffers == nil {
		w.buffers = make(map[memoryBufferKey]uint64)
	}
	// DeepSeek V4 recreates its compressor states along with the KV cache.
	if strings.HasPrefix(key.kind, "DSV4 ") {
		key.kind = "KV"
	}
	switch key.kind {
	case "model", "LoRA", "KV", "rotation", "RS":
		// Weight shards, adapters, and separate full and sliding-window caches coexist.
		key.draft = w.loadingDraft
		size += w.buffers[key]
	case "output":
		// The projector's reserve_output can run during draft initialization.
		key.draft = w.loadingDraft && key.component == "llama_context"
	case "compute":
		// Either context can grow its pool after startup. Older servers
		// only identify the draft by the order of the load messages.
		component, draft := strings.CutPrefix(key.component, "draft_")
		if component == "sched_reserve" || component == "memory_update" {
			key.component = "sched_reserve"
			key.draft = (draft || w.loadingDraft) && !w.sharedCompute
		}
		size = max(size, w.buffers[key])
	}
	w.buffers[key] = size
	w.updateRunnerMemoryLocked()
}

func (w *memoryParsingWriter) updateRunnerMemoryLocked() {
	var total, gpu, modelFileBacked, cpuMappedModel, auxCPU uint64
	byDevice := make(map[string]uint64)

	for key, buffer := range w.buffers {
		total += buffer
		onGPU := isGPUBuffer(key.backend)
		if key.kind == "model" && !key.draft {
			mmapBacked := strings.HasSuffix(key.backend, "_Mapped")
			// Device copies and mmap views mirror the on-disk weights, so their
			// spans can overlap and double-count on partial offload. Repacked or
			// host-pinned CPU copies (e.g. CPU_REPACK) are separate real
			// allocations that never overlap the file, so keep them out of the base.
			if onGPU || mmapBacked {
				modelFileBacked += buffer
			}
			if !onGPU && mmapBacked {
				cpuMappedModel += buffer
			}
		}
		if onGPU {
			gpu += buffer
			byDevice[deviceName(key.backend)] += buffer
		} else if key.draft && w.draftOnCPU {
			auxCPU += buffer
		} else if key.kind == "projector" {
			// A GPU projector also logs a host buffer. Include CPU compute only
			// when the projector itself runs on CPU.
			auxCPU += buffer + w.buffers[memoryBufferKey{component: "mtmd_context", backend: key.backend, kind: "compute"}]
		}
	}

	w.runner.memTotal = total
	w.runner.memGPU = gpu
	w.runner.memAuxCPU = auxCPU
	w.runner.memModelFileBacked = modelFileBacked
	w.runner.memCPUMappedModel = cpuMappedModel
	w.runner.vramByDevice = byDevice
}

// VRAMByGPU returns the VRAM used by this runner on the specified device.
// This includes the projector weights on the backend selected by llama-server.
func (s *llamaServerRunner) VRAMByGPU(id ml.DeviceID) uint64 {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	for i, gpu := range s.gpus {
		if gpu.DeviceID == id {
			return s.vramByDevice[s.logDeviceName(i)]
		}
	}
	return 0
}
