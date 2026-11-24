package graph

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"slices"
	"time"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	contract "github.com/ollama/ollama/model/graph"
)

func init() {
	model.Register("SerializedGraphModel", New)
}

type Model struct {
	Weights []*mlx.Array

	descriptor    contract.Descriptor
	bindings      *cache.GraphBindings
	draftBindings *cache.GraphBindings
	functions     map[string]*mlx.Function
	calls         map[string]arrayCall
	packed        *packedFunctions
	nativeTarget  *nativeRegion
	nativeDraft   *nativeRegion
	nativeHead    *boundProgram
	nativeBlock   *blockDraft
	parameters    map[string]*mlx.Array
	prepared      map[string]*mlx.Array
	preparation   *mlx.Scope
	loaded        bool
	tok           *tokenizer.Tokenizer
}

func usesNativePrograms(version int) bool {
	return version == contract.NativeVersion || version == contract.BlockDraftVersion
}

func New(root *model.Root) (_ model.Model, err error) {
	layer, err := member(root, "graph.json")
	if err != nil {
		return nil, fmt.Errorf("graph descriptor: %w", err)
	}
	data, err := readMember(layer, contract.MaxDescriptorBytes)
	if err != nil {
		return nil, fmt.Errorf("graph descriptor: %w", err)
	}
	var header struct {
		Version             int    `json:"version"`
		NativeLibrarySHA256 string `json:"native_library_sha256"`
	}
	if err := json.Unmarshal(data, &header); err != nil {
		return nil, fmt.Errorf("graph descriptor: %w", err)
	}
	if header.Version > contract.BlockDraftVersion {
		return nil, fmt.Errorf("unsupported graph version %d", header.Version)
	}
	d, err := contract.Read(bytes.NewReader(data), header.NativeLibrarySHA256)
	if err != nil {
		return nil, fmt.Errorf("graph descriptor: %w", err)
	}
	if d.Draft != nil && root.Draft != nil {
		return nil, fmt.Errorf("serialized package draft conflicts with external draft metadata")
	}
	var bindings *cache.GraphBindings
	if d.Version == contract.CacheVersion || d.Version == contract.ModelContextVersion || d.Version == contract.MTPVersion || usesNativePrograms(d.Version) {
		bindings, err = cache.NewGraphBindings(d)
		if err != nil {
			return nil, fmt.Errorf("graph cache bindings: %w", err)
		}
	}
	var draftBindings *cache.GraphBindings
	if d.Draft != nil {
		draftBindings, err = cache.NewGraphDraftBindings(d)
		if err != nil {
			return nil, fmt.Errorf("graph draft cache bindings: %w", err)
		}
	}
	assets := make(map[string][]byte, len(d.Assets))
	for _, asset := range d.Assets {
		name := asset.File
		if name == "config.json" {
			name = "graph-source-config.json"
		}
		l, err := member(root, name)
		if err != nil {
			return nil, err
		}
		if l.Digest != "sha256:"+asset.SHA256 {
			return nil, fmt.Errorf("graph asset digest differs: %s", name)
		}
		if l.MediaType != manifest.MediaTypeImageJSON {
			return nil, fmt.Errorf("invalid graph asset type: %s", name)
		}
		assets[asset.File], err = readMember(l, 128<<20)
		if err != nil {
			return nil, err
		}
	}
	if d.Draft != nil && d.Draft.Block != nil {
		if err := validateBlockAssets(d, assets); err != nil {
			return nil, fmt.Errorf("graph block config binding: %w", err)
		}
	}
	profiles := d.GraphFunctions()
	paths := make(map[string]string, len(profiles))
	var loadPacked func(contract.Function) (importedFunction, error)
	if d.GraphContainer != nil {
		loadPacked, err = packedLoader(root, d, func(path string, offset, length int64) (importedFunction, error) {
			return mlx.ImportRange(path, offset, length)
		})
		if err != nil {
			return nil, err
		}
	} else {
		for _, p := range profiles {
			l, err := member(root, p.File)
			if err != nil {
				return nil, err
			}
			if l.MediaType != "application/vnd.ollama.image.graph" || l.Digest != "sha256:"+p.SHA256 {
				return nil, fmt.Errorf("invalid graph member %s", p.File)
			}
			if _, err := readMember(l, 128<<20); err != nil {
				return nil, err
			}
			paths[p.File], err = manifest.BlobsPath(l.Digest)
			if err != nil {
				return nil, err
			}
		}
	}
	tokConfig := &tokenizer.TokenizerConfig{
		ConfigJSON:           assets["config.json"],
		GenerationConfigJSON: assets["generation_config.json"],
		TokenizerConfigJSON:  assets["tokenizer_config.json"],
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(assets["tokenizer.json"], tokConfig)
	if err != nil {
		return nil, err
	}
	library, core, err := mlx.LoadedLibraryPaths()
	if err != nil {
		return nil, err
	}
	fingerprint, err := contract.NativeLibraryFingerprint(library, core)
	if err != nil {
		return nil, err
	}
	if fingerprint != d.NativeLibrarySHA256 {
		return nil, fmt.Errorf("graph requires a different native library build")
	}
	m := &Model{descriptor: d, bindings: bindings, draftBindings: draftBindings, functions: make(map[string]*mlx.Function), parameters: make(map[string]*mlx.Array), tok: tok}
	if usesNativePrograms(d.Version) {
		m.calls = make(map[string]arrayCall, len(profiles))
	}
	defer func() {
		if err != nil {
			m.Close()
		}
	}()
	if loadPacked != nil {
		if err := m.installPackedFunctions(profiles, loadPacked); err != nil {
			return nil, err
		}
	} else {
		for _, p := range profiles {
			fn, e := mlx.Import(paths[p.File])
			if e != nil {
				return nil, fmt.Errorf("import %s: %w", p.File, e)
			}
			m.functions[p.File] = fn
			policy := "fixed"
			if p.Shapeless {
				policy = "shapeless"
			}
			if usesNativePrograms(d.Version) {
				policy = p.Compile
			}
			call := fn.CallCompiled
			switch policy {
			case "raw":
				call = fn.Call
			case "shapeless":
				err = fn.Compile()
			case "fixed":
				err = fn.CompileFixed()
			default:
				err = fmt.Errorf("invalid compilation policy %q", policy)
			}
			if err != nil {
				return nil, fmt.Errorf("compile %s: %w", p.File, err)
			}
			if m.calls != nil {
				m.calls[p.File] = call
			}
		}
	}
	slog.Info("Loaded serialized graph", "graphs", len(profiles), "context", d.ContextLength, "native", d.NativeLibrarySHA256)
	return m, nil
}

func member(root *model.Root, name string) (manifest.Layer, error) {
	var found *manifest.Layer
	for i := range root.Manifest.Layers {
		l := &root.Manifest.Layers[i]
		if l.Name == name {
			if found != nil {
				return manifest.Layer{}, fmt.Errorf("duplicate graph member %s", name)
			}
			found = l
		}
	}
	if found == nil {
		return manifest.Layer{}, fmt.Errorf("missing graph member %s", name)
	}
	return *found, nil
}

func readMember(l manifest.Layer, limit int64) ([]byte, error) {
	if l.Size < 0 || l.Size > limit {
		return nil, fmt.Errorf("graph member size limit: %s", l.Name)
	}
	path, err := manifest.BlobsPath(l.Digest)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() != l.Size {
		return nil, fmt.Errorf("invalid graph member file: %s", l.Name)
	}
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != l.Size || fmt.Sprintf("sha256:%x", sha256.Sum256(data)) != l.Digest {
		return nil, fmt.Errorf("graph member digest mismatch: %s", l.Name)
	}
	return data, nil
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	if m.loaded || m.functions == nil {
		return fmt.Errorf("graph weights already loaded or model closed")
	}
	defer func() {
		if !m.loaded {
			m.nativeTarget, m.nativeDraft, m.nativeHead, m.nativeBlock = nil, nil, nil, nil
			m.preparation.Close()
			m.preparation = nil
			m.prepared, m.parameters, m.Weights = nil, nil, nil
		}
	}()
	parameters := make(map[string]*mlx.Array, len(m.descriptor.Weights))
	weights := make([]*mlx.Array, 0, len(m.descriptor.Weights))
	for _, w := range m.descriptor.Weights {
		a := tensors[w.Tensor]
		if a == nil || a.DType().String() != w.DType || !slices.Equal(a.Dims(), w.Shape) {
			return fmt.Errorf("graph weight binding mismatch: %s", w.Tensor)
		}
		parameters[w.Name] = a
		weights = append(weights, a)
	}
	if p := m.descriptor.Preparation; p != nil {
		start := time.Now()
		args := make([]*mlx.Array, len(p.Inputs))
		for i, port := range p.Inputs {
			args[i] = parameters[port.Name]
		}
		var callErr error
		var call arrayCall
		if m.packed != nil || usesNativePrograms(m.descriptor.Version) {
			call = m.calls[p.File]
		} else if fn := m.functions[p.File]; fn != nil {
			call = fn.CallCompiled
		}
		if call == nil {
			return fmt.Errorf("missing graph preparation function %q", p.File)
		}
		prepared := mlx.ScopedArrays(func() []*mlx.Array {
			out, err := call(args...)
			if err != nil {
				callErr = fmt.Errorf("run preparation: %w", err)
				return nil
			}
			if len(out) != len(p.Outputs) {
				callErr = fmt.Errorf("preparation output count differs from descriptor")
				return nil
			}
			for i, expected := range p.Outputs {
				if out[i] == nil || out[i].DType().String() != expected.DType || !slices.Equal(out[i].Dims(), expected.Shape) {
					callErr = fmt.Errorf("invalid preparation output: %s", expected.Name)
					return nil
				}
			}
			return out
		})
		if callErr != nil {
			return callErr
		}
		holder := mlx.NewScope()
		holder.Attach(prepared...)
		m.preparation = holder
		mlx.Eval(prepared...)
		m.prepared = make(map[string]*mlx.Array, len(prepared))
		for i, expected := range p.Outputs {
			m.prepared[expected.Name] = prepared[i]
		}
		slog.Info("Prepared serialized graph weights", "tensors", len(prepared), "duration", time.Since(start))
	}
	if usesNativePrograms(m.descriptor.Version) {
		if err := m.bindNative(parameters); err != nil {
			return err
		}
	}
	m.parameters, m.Weights, m.loaded = parameters, weights, true
	return nil
}

func (m *Model) NewCaches() []cache.Cache {
	if m.bindings != nil {
		return m.bindings.NewCaches()
	}
	return []cache.Cache{cache.NewGraphCache(func() []*mlx.Array {
		state := make([]*mlx.Array, len(m.descriptor.States))
		for i, s := range m.descriptor.States {
			dtype := map[string]mlx.DType{"BF16": mlx.DTypeBFloat16, "F16": mlx.DTypeFloat16, "F32": mlx.DTypeFloat32, "I32": mlx.DTypeInt32}[s.DType]
			state[i] = mlx.Zeros(dtype, s.Shape...)
		}
		return state
	})}
}

func (m *Model) targetCaches(caches []cache.Cache) []cache.Cache {
	// Prefix sessions append the inline draft's slots after the target's.
	if d := m.descriptor.Draft; d != nil && len(caches) == len(m.descriptor.Caches)+len(d.Caches) {
		return caches[:len(m.descriptor.Caches)]
	}
	return caches
}

func (m *Model) PrefillChunkSize(position, limit int, caches []cache.Cache) int {
	if usesNativePrograms(m.descriptor.Version) {
		return min(limit, m.descriptor.ContextLength-position)
	}
	caches = m.targetCaches(caches)
	if m.bindings != nil {
		next, ok, err := m.bindings.NextSnapshotOffset(caches)
		if err != nil {
			panic(err)
		}
		if ok {
			limit = min(limit, next-position)
		}
	} else {
		c := caches[0].(*cache.GraphCache)
		if next, ok := c.NextSnapshotOffset(); ok {
			limit = min(limit, next-position)
		}
	}
	limit = min(limit, m.descriptor.ContextLength-position)
	best := 0
	for _, p := range m.descriptor.Forward {
		if p.QueryLength <= limit && p.QueryLength > best {
			best = p.QueryLength
		}
	}
	if best == 0 {
		panic("graph has no prefill profile for the current boundary")
	}
	return best
}

func (m *Model) Forward(b *batch.Batch, layers []cache.Layer) (*mlx.Array, *mlx.Array) {
	return m.forward(b, m.targetCaches(requestCaches(layers)), false)
}

func (m *Model) forward(b *batch.Batch, caches []cache.Cache, draft bool) (*mlx.Array, *mlx.Array) {
	if usesNativePrograms(m.descriptor.Version) {
		return m.forwardNative(b, caches, draft)
	}
	if len(b.SeqOffsets) != 1 || b.InputIDs == nil || b.InputIDs.NumDims() != 2 || b.InputIDs.Dim(0) != 1 || b.InputIDs.DType() != mlx.DTypeInt32 || b.Layout != nil || len(b.Media) != 0 {
		panic("graph supports single-sequence text batches only")
	}
	position, length := int(b.SeqOffsets[0]), b.InputIDs.Dim(1)
	bindings, states := m.bindings, m.descriptor.States
	if draft {
		bindings, states = m.draftBindings, m.descriptor.Draft.States
		if b.Hidden == nil || b.Hidden.DType() != mlx.DTypeBFloat16 || !slices.Equal(b.Hidden.Dims(), []int{1, length, m.descriptor.HiddenSize}) {
			panic("invalid graph draft conditioning")
		}
	}
	out := mlx.ScopedArrays(func() []*mlx.Array {
		var legacy *cache.GraphCache
		var bound *cache.GraphCall
		var state []*mlx.Array
		var p contract.Profile
		var err error
		verification := false
		if bindings != nil {
			if !draft && len(m.descriptor.Verify) != 0 {
				verification, err = bindings.NeedsVerification(b, caches)
				if err != nil {
					panic(err)
				}
			}
			if verification {
				bound, err = bindings.PrepareVerification(b, caches)
			} else {
				bound, err = bindings.Prepare(b, caches)
			}
			if err != nil {
				panic(err)
			}
			defer bound.Close()
			switch {
			case draft:
				p, err = m.descriptor.SelectDraft(length, bound.Extents)
			case verification:
				p, err = m.descriptor.SelectVerification(length, bound.Extents)
			default:
				p, err = m.descriptor.SelectForwardExtents(length, bound.Extents)
				if err != nil && len(m.descriptor.Verify) != 0 {
					p, err = m.descriptor.SelectVerification(length, bound.Extents)
					verification = err == nil
				}
			}
			state = bound.States
		} else {
			if len(caches) != 1 {
				panic("graph supports one legacy cache only")
			}
			legacy = caches[0].(*cache.GraphCache)
			if position != legacy.Offset() {
				panic("graph cache position differs from batch")
			}
			p, err = m.descriptor.SelectForward(length, position)
		}
		if err != nil {
			panic(err)
		}
		if legacy != nil {
			state = legacy.State()
		}
		values := make(map[contract.Port]*mlx.Array)
		values[contract.Port{Role: "tokens", Name: "tokens"}] = b.InputIDs
		positions := make([]int32, length)
		for i := range positions {
			positions[i] = int32(position + i)
		}
		values[contract.Port{Role: "positions", Name: "positions"}] = mlx.FromValues(positions, length)
		if draft {
			values[contract.Port{Role: "conditioning", Name: "hidden"}] = b.Hidden.Reshape(length, m.descriptor.HiddenSize)
		}
		for name, a := range m.parameters {
			values[contract.Port{Role: "weight", Name: name}] = a
		}
		for name, a := range m.prepared {
			values[contract.Port{Role: "prepared", Name: name}] = a
		}
		for i, s := range states {
			a := state[i]
			if bound != nil {
				if s.HistoryAxis != nil {
					values[contract.Port{Role: "history_positions", Name: s.Name}] = bound.Positions[s.Name]
					values[contract.Port{Role: "history_write", Name: s.Name}] = bound.Writes[s.Name]
				}
			} else if s.HistoryAxis != nil {
				starts, stops := make([]int32, a.NumDims()), make([]int32, a.NumDims())
				for j, size := range a.Dims() {
					stops[j] = int32(size)
				}
				stops[*s.HistoryAxis] = int32(position + length)
				a = mlx.SliceStartStop(a, starts, stops)
				indices := make([]int32, position+length)
				for j := range indices {
					indices[j] = int32(j)
				}
				values[contract.Port{Role: "history_positions", Name: s.Name}] = mlx.FromValues(indices, len(indices))
				values[contract.Port{Role: "history_write", Name: s.Name}] = mlx.FromValues([]int32{int32(position)}, 1)
			}
			values[contract.Port{Role: "state", Name: s.Name}] = a
		}
		args := make([]*mlx.Array, len(p.Inputs))
		for i, port := range p.Inputs {
			args[i] = values[port]
			if args[i] == nil {
				panic("missing graph input: " + port.Name)
			}
		}
		result, err := m.callProfile(p, args)
		if err != nil {
			panic(err)
		}
		if len(result) != len(p.Outputs) {
			panic("graph output count differs from descriptor")
		}
		outputs := make(map[contract.Port]*mlx.Array, len(result))
		for i, port := range p.Outputs {
			outputs[port] = result[i]
		}
		hidden := outputs[contract.Port{Role: "hidden", Name: "hidden"}]
		if hidden == nil || hidden.DType() != mlx.DTypeBFloat16 || !slices.Equal(hidden.Dims(), []int{length, m.descriptor.HiddenSize}) {
			panic("invalid graph hidden output")
		}
		next := make([]*mlx.Array, len(state))
		for i, s := range states {
			a := outputs[contract.Port{Role: "state", Name: s.Name}]
			if bound != nil {
				next[i] = a
				continue
			}
			shape := slices.Clone(s.Shape)
			if s.HistoryAxis != nil {
				shape[*s.HistoryAxis] = position + length
			}
			if a == nil || a.DType().String() != s.DType || !slices.Equal(a.Dims(), shape) {
				panic("invalid graph state output: " + s.Name)
			}
			if s.HistoryAxis != nil {
				starts, stops := make([]int32, a.NumDims()), make([]int32, a.NumDims())
				for j, size := range a.Dims() {
					stops[j] = int32(size)
				}
				starts[*s.HistoryAxis] = int32(position)
				query := mlx.SliceStartStop(a, starts, stops)
				a = mlx.SliceUpdateDynamic(state[i], query, mlx.FromValues([]int32{int32(position)}, 1), int32(*s.HistoryAxis))
			}
			next[i] = a
		}
		if bound != nil {
			if verification {
				boundaries := make(map[string]*mlx.Array)
				for port, a := range outputs {
					if port.Role == "boundary" {
						boundaries[port.Name] = a
					}
				}
				err = bound.PublishVerification(next, boundaries)
			} else {
				err = bound.Publish(next)
			}
			if err != nil {
				panic(err)
			}
		} else {
			legacy.Update(next, position+length)
		}
		return []*mlx.Array{hidden.ExpandDims(0)}
	})
	return out[0], out[0]
}

func (m *Model) Unembed(hidden *mlx.Array) *mlx.Array {
	if usesNativePrograms(m.descriptor.Version) {
		return m.unembedNative(hidden)
	}
	if hidden == nil || hidden.NumDims() == 0 || hidden.Dims()[hidden.NumDims()-1] != m.descriptor.HiddenSize {
		panic("invalid graph head hidden shape")
	}
	if m.descriptor.Version != contract.MTPVersion && hidden.Size() != m.descriptor.HiddenSize {
		panic("graph head supports a single hidden row")
	}
	p := m.descriptor.Head
	rows := hidden.Size() / m.descriptor.HiddenSize
	if !p.AcceptsQuery(rows) {
		panic("graph head does not cover hidden row count")
	}
	args := make([]*mlx.Array, len(p.Inputs))
	for i, port := range p.Inputs {
		if port.Role == "hidden" {
			args[i] = hidden.Reshape(rows, m.descriptor.HiddenSize)
		} else {
			args[i] = m.parameters[port.Name]
		}
	}
	out, err := m.callProfile(p, args)
	if err != nil {
		panic(err)
	}
	if len(out) != 1 || !slices.Equal(out[0].Dims(), []int{rows, m.descriptor.VocabSize}) {
		panic("invalid graph head output")
	}
	shape := append(slices.Clone(hidden.Dims()[:hidden.NumDims()-1]), m.descriptor.VocabSize)
	return out[0].Reshape(shape...)
}

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }
func (m *Model) MaxContextLength() int           { return m.descriptor.ContextLength }
func (m *Model) MaxConcurrentRequests() int      { return 1 }

type inlineDraft Model

func (m *Model) SelfDraft() model.DraftModel {
	if !m.loaded || m.draftBindings == nil || m.functions == nil {
		return nil
	}
	if d := m.descriptor.Draft; d != nil && d.Block != nil {
		if m.nativeBlock == nil {
			return nil
		}
		return m.nativeBlock
	}
	return (*inlineDraft)(m)
}

func (m *inlineDraft) LoadWeights(map[string]*mlx.Array) error { return nil }

func (m *inlineDraft) NewCaches() []cache.Cache { return m.draftBindings.NewCaches() }

func (m *inlineDraft) Unembed(hidden *mlx.Array) *mlx.Array {
	return (*Model)(m).Unembed(hidden)
}

func (m *inlineDraft) Forward(b *batch.Batch, _ []cache.Layer, draftLayers []cache.Layer) (*mlx.Array, *mlx.Array) {
	return (*Model)(m).forward(b, requestCaches(draftLayers), true)
}

func (m *Model) Close() {
	m.packed.close()
	for _, f := range m.functions {
		f.Close()
	}
	m.functions = nil
	m.calls = nil
	m.nativeTarget, m.nativeDraft, m.nativeHead = nil, nil, nil
	if m.nativeBlock != nil {
		m.nativeBlock.forward, m.nativeBlock.head = nil, nil
		m.nativeBlock.before, m.nativeBlock.after = nil, nil
		m.nativeBlock = nil
	}
	m.preparation.Close()
	m.preparation = nil
	m.prepared, m.parameters, m.Weights = nil, nil, nil
	m.loaded = false
}

var (
	_ model.Model      = (*Model)(nil)
	_ model.SelfDraft  = (*Model)(nil)
	_ model.DraftModel = (*inlineDraft)(nil)
)
