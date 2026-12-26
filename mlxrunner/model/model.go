package model

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/types/errtypes"
)

// Model is the interface that model implementations must satisfy.
type Model interface {
	// LoadWeights receives all tensors loaded from the manifest and assigns
	// them to model fields. Model-specific logic (MLA absorption, expert
	// stacking, quantized layer creation) happens here.
	LoadWeights(tensors map[string]*mlx.Array) error

	// NewCaches builds one request's owned cache slots, usually one per model layer.
	NewCaches() []cache.Cache

	// Forward returns the hidden state to unembed and the state a draft
	// model conditions on; plain models return the final hidden for both.
	// Cache slots are borrowed for this call and may span several requests.
	Forward(b *batch.Batch, cache []cache.Layer) (hidden, auxHidden *mlx.Array)
	Unembed(x *mlx.Array) *mlx.Array

	Tokenizer() *tokenizer.Tokenizer
	MaxContextLength() int
}

// PromptTokenValidator rejects prompt tokens a model cannot consume safely.
type PromptTokenValidator interface {
	ValidatePromptToken(int32) error
}

// PromptTooLong preserves the token count after any media expansion.
func PromptTooLong(tokens, limit int) error {
	return errtypes.PromptTooLongError{
		PromptTokens:  tokens,
		ContextLength: limit,
		Message:       fmt.Sprintf("input length (%d tokens) exceeds the model's maximum context length (%d tokens)", tokens, limit),
	}
}

// SkippedTensorsModel identifies checkpoint tensors to exclude from MLX loading.
// Names use the original safetensors namespace, including any quantization
// companions. The model is responsible for accessing any required skipped tensors.
type SkippedTensorsModel interface {
	SkippedTensorNames() []string
}

// PLEPrefetcher is a model whose n-gram embedding reads its rows from the
// model's files: PrefetchPLE pre-stages the rows the next forward will read
// for tokens, given the token stream immediately preceding them. The
// pre-stage only saves the forward time: a stage that does not match the
// forward that arrives is abandoned, and the forward stages its own rows.
type PLEPrefetcher interface {
	PrefetchPLE(history, tokens []int32)
}

// DraftModel is an auxiliary model alongside a target that proposes speculative
// tokens.
type DraftModel interface {
	// LoadWeights assigns manifest tensors to the draft model's fields. An
	// inline head has nothing to do here; its weights load with the target's.
	LoadWeights(tensors map[string]*mlx.Array) error

	// NewCaches builds the cache slots this draft model writes, or nil
	// when it keeps no KV.
	NewCaches() []cache.Cache

	// Forward consumes b.Hidden (the draft-conditioning state) and returns
	// its hidden plus the aux hidden that seeds the next step. targetCaches
	// is read-only, for drafts that attend over the target's history; such a
	// draft must report AttendsTargetHistory() true so the runner rolls the
	// target back before the next proposal reads it.
	Forward(b *batch.Batch, targetCaches, draftCaches []cache.Layer) (hidden, auxHidden *mlx.Array)

	// Unembed projects a hidden state to vocabulary logits.
	Unembed(x *mlx.Array) *mlx.Array
}

// BlockDraft is a DraftModel that drafts a whole block per forward (block
// diffusion), conditioned on features tapped from target layers rather than
// the final hidden state.
type BlockDraft interface {
	DraftModel

	// BlockParams returns the trained block length and the mask token
	// standing in for undrafted positions.
	BlockParams() (blockSize int, maskToken int32)
}

// SelfDraft is implemented by models whose draft head ships inline with the
// target weights; it returns the head, or nil when the checkpoint shipped none.
type SelfDraft interface {
	SelfDraft() DraftModel
}

// BlockSelector is a BlockDraft with a learned selector that chooses each
// proposal conditional on its predecessor. The runner owns sampling policy
// and RNG; the model owns candidate scores.
type BlockSelector interface {
	BlockDraft

	// Select proposes a block from the draft's hidden rows [B,L,H], their
	// logits [B,L,V] and the anchor token [B] preceding the block. choose
	// samples one of each row's unique candidate IDs, taking IDs and scores
	// [N,K] and returning tokens [N] and probabilities [N,K]. Select returns
	// tokens [B,L] and each position's candidate IDs and probabilities [B,L,K],
	// which verification uses to correct the proposal. For probabilities in
	// full vocabulary order [B,L,V], Select may return nil IDs.
	Select(hidden, logits, anchor *mlx.Array, choose func(ids, scores *mlx.Array) (tokens, probs *mlx.Array)) (tokens, ids, probs *mlx.Array)
}

var (
	mu                       sync.Mutex
	registry                 = make(map[string]func(root *Root) (Model, error))
	draftRegistry            = make(map[string]func(root *Root, target Model) (DraftModel, error))
	hostBackedTensorRegistry = make(map[string]HostBackedTensors)
)

// Register registers a model constructor by architecture name.
// Called from init() in model packages. Panics on duplicate registration.
func Register(arch string, fn func(root *Root) (Model, error)) {
	mu.Lock()
	defer mu.Unlock()

	if _, exists := registry[arch]; exists {
		panic(fmt.Sprintf("model architecture %q already registered", arch))
	}
	registry[arch] = fn
}

// HostBackedTensors is a model's admission-time selection of the tensor
// layers its loader keeps on the host, and the bytes of host memory the loader
// holds to serve them, such as row caches; on unified memory those bytes share
// the GPU's memory.
type HostBackedTensors func(root *Root) (names []string, cacheBytes uint64, err error)

// RegisterHostBackedTensors registers the model's host-backed tensor
// selection. Unknown models count all tensor layers as GPU-resident.
func RegisterHostBackedTensors(arch string, fn HostBackedTensors) {
	mu.Lock()
	defer mu.Unlock()
	if _, exists := hostBackedTensorRegistry[arch]; exists {
		panic(fmt.Sprintf("host-backed tensors for architecture %q already registered", arch))
	}
	hostBackedTensorRegistry[arch] = fn
}

// HostBackedTensorSelector returns the model's host-tensor selection, if any.
func HostBackedTensorSelector(arch string) (HostBackedTensors, bool) {
	mu.Lock()
	defer mu.Unlock()
	fn, ok := hostBackedTensorRegistry[arch]
	return fn, ok
}

// RegisterDraft registers a draft model constructor by architecture name.
func RegisterDraft(arch string, fn func(root *Root, target Model) (DraftModel, error)) {
	mu.Lock()
	defer mu.Unlock()

	if _, exists := draftRegistry[arch]; exists {
		panic(fmt.Sprintf("draft model architecture %q already registered", arch))
	}
	draftRegistry[arch] = fn
}

// SupportsArchitecture reports whether a target model constructor is registered.
func SupportsArchitecture(arch string) bool {
	mu.Lock()
	defer mu.Unlock()
	_, ok := registry[arch]
	return ok
}

// SupportsDraftArchitecture reports whether a draft model constructor is registered.
func SupportsDraftArchitecture(arch string) bool {
	mu.Lock()
	defer mu.Unlock()
	_, ok := draftRegistry[arch]
	return ok
}

// configArchitecture returns the architecture a config.json declares: its
// first architectures entry, or its model_type when it lists none, as
// MLX-native packs may. It returns "" when the config names neither.
func configArchitecture(configData []byte) (string, error) {
	var cfg struct {
		Architectures []string `json:"architectures"`
		ModelType     string   `json:"model_type"`
	}
	if err := json.Unmarshal(configData, &cfg); err != nil {
		return "", err
	}
	if len(cfg.Architectures) > 0 && cfg.Architectures[0] != "" {
		return cfg.Architectures[0], nil
	}
	return cfg.ModelType, nil
}

// New reads config.json from the manifest, detects the architecture, looks up
// the registered constructor, and calls it to create the model (with config
// parsed and struct created, but weights not yet loaded).
func New(root *Root) (Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("failed to read config.json: %w", err)
	}

	arch, err := configArchitecture(configData)
	if err != nil {
		return nil, fmt.Errorf("failed to parse config.json: %w", err)
	}
	if arch == "" {
		return nil, fmt.Errorf("no architecture found in config.json")
	}
	slog.Info("Model architecture", "arch", arch)

	mu.Lock()
	fn, ok := registry[arch]
	mu.Unlock()

	if !ok {
		return nil, fmt.Errorf("unsupported architecture: %s", arch)
	}

	return fn(root)
}

// NewDraft constructs the draft model described by the manifest config, if any.
func NewDraft(root *Root, target Model) (DraftModel, error) {
	if root == nil || root.Draft == nil {
		return nil, nil
	}

	configPath := root.Draft.Config
	if configPath == "" {
		configPath = "draft/config.json"
	}
	configData, err := root.Manifest.ReadConfig(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read %s: %w", configPath, err)
	}

	arch := root.Draft.Architecture
	if arch == "" {
		if arch, err = configArchitecture(configData); err != nil {
			return nil, fmt.Errorf("failed to parse %s: %w", configPath, err)
		}
	}
	if arch == "" {
		return nil, fmt.Errorf("no draft architecture found in %s", configPath)
	}
	slog.Info("Draft model architecture", "arch", arch)

	mu.Lock()
	fn, ok := draftRegistry[arch]
	mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("unsupported draft architecture: %s", arch)
	}

	return fn(root, target)
}
