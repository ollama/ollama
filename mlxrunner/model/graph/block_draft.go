package graph

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

type blockDraft struct {
	model         *Model
	forward       []boundBlockProfile
	head          *boundProgram
	before, after map[int]*boundProgram
}

type boundBlockProfile struct {
	context contract.Span
	query   int
	program *boundProgram
}

func (b *blockDraft) LoadWeights(map[string]*mlx.Array) error { return nil }
func (b *blockDraft) NewCaches() []cache.Cache                { return b.model.draftBindings.NewCaches() }

func (b *blockDraft) BlockParams() (int, int32) {
	spec := b.model.descriptor.Draft.Block
	return spec.BlockSize, spec.MaskToken
}

func (b *blockDraft) Forward(input *batch.Batch, _ []cache.Layer, layers []cache.Layer) (*mlx.Array, *mlx.Array) {
	if !b.model.loaded {
		panic("block graph weights are not loaded")
	}
	if input == nil || len(input.SeqOffsets) != 1 || input.Layout != nil || len(input.Media) != 0 {
		panic("block graph supports single-sequence text batches only")
	}
	spec := b.model.descriptor.Draft.Block
	context, query := 0, 0
	if a := input.Hidden; a != nil {
		if a.DType() != mlx.DTypeBFloat16 || a.NumDims() != 3 || a.Dim(0) != 1 || a.Dim(1) < 1 || a.Dim(2) != spec.FeatureSize {
			panic("invalid block context features")
		}
		context = a.Dim(1)
	}
	if a := input.InputIDs; a != nil {
		if a.DType() != mlx.DTypeInt32 || a.NumDims() != 2 || a.Dim(0) != 1 || a.Dim(1) < 1 {
			panic("invalid block tokens")
		}
		query = a.Dim(1)
	}
	if query > 0 && (len(input.SeqQueryLens) != 1 || int(input.SeqQueryLens[0]) != query) || query == 0 && (len(input.SeqQueryLens) > 1 || len(input.SeqQueryLens) == 1 && input.SeqQueryLens[0] != 0) {
		panic("invalid block query length")
	}
	position := int(input.SeqOffsets[0])
	program, err := b.selectProgram(position, context, query)
	if err != nil {
		panic(err)
	}
	owners := requestCaches(layers)
	if err := b.model.draftBindings.PreflightNative(owners, position); err != nil {
		panic(err)
	}
	out := mlx.ScopedArrays(func() []*mlx.Array {
		inputs := boundInputs{offset: mlx.FromValues(input.SeqOffsets, 1), features: input.Hidden, tokens: input.InputIDs}
		bb := &batch.Batch{SeqOffsets: []int32{int32(position)}}
		if query > 0 {
			bb.InputIDs, bb.SeqOffsets, bb.SeqQueryLens = input.InputIDs, []int32{int32(position + context)}, []int32{int32(query)}
			inputs.blockOffset = mlx.FromValues(bb.SeqOffsets, 1)
		}
		result, err := program.call(&boundContext{batch: bb, caches: owners, writeOffset: position, writeLength: context + query}, inputs)
		if err != nil {
			panic(err)
		}
		if query == 0 {
			if len(result) != 0 {
				panic("invalid context-only graph output")
			}
			return nil
		}
		if len(result) != 1 || !blockArray(result[0], mlx.DTypeBFloat16, 1, query, b.model.descriptor.HiddenSize) {
			panic("invalid block hidden output")
		}
		return result
	})
	if query == 0 {
		return nil, nil
	}
	return out[0], out[0]
}

func (b *blockDraft) Unembed(hidden *mlx.Array) *mlx.Array {
	if !b.model.loaded || b.head == nil {
		panic("block graph weights are not loaded")
	}
	d := b.model.descriptor
	if hidden == nil || hidden.DType() != mlx.DTypeBFloat16 || hidden.NumDims() == 0 || hidden.Dim(hidden.NumDims()-1) != d.HiddenSize {
		panic("invalid block head hidden shape/dtype")
	}
	rows := hidden.Size() / d.HiddenSize
	if !d.Draft.Block.Head.AcceptsQuery(rows) {
		panic("block head does not cover hidden row count")
	}
	shape := append(slices.Clone(hidden.Dims()[:hidden.NumDims()-1]), d.VocabSize)
	input := hidden
	if !slices.Equal(input.Dims(), []int{1, rows, d.HiddenSize}) {
		input = input.Reshape(1, rows, d.HiddenSize)
	}
	out, err := b.head.call(nil, boundInputs{hidden: input})
	if err != nil {
		panic(err)
	}
	if len(out) != 1 || !blockFloatingArray(out[0], 1, rows, d.VocabSize) {
		panic("invalid block head output")
	}
	if !slices.Equal(out[0].Dims(), shape) {
		return out[0].Reshape(shape...)
	}
	return out[0]
}

func (b *blockDraft) Select(hidden, logits, anchor *mlx.Array, choose func(*mlx.Array, *mlx.Array) (*mlx.Array, *mlx.Array)) (*mlx.Array, *mlx.Array, *mlx.Array) {
	if !b.model.loaded {
		panic("block graph weights are not loaded")
	}
	if hidden == nil || hidden.NumDims() != 3 {
		panic("invalid selector hidden")
	}
	length, d := hidden.Dim(1), b.model.descriptor
	before, after, rows, err := b.selectorPrograms(length)
	if err != nil {
		panic(err)
	}
	k := d.Draft.Block.TopK
	if choose == nil || !blockArray(hidden, mlx.DTypeBFloat16, 1, length, d.HiddenSize) || !blockFloatingArray(logits, 1, length, d.VocabSize) || !blockArray(anchor, mlx.DTypeInt32, 1) {
		panic("invalid selector inputs")
	}
	out := mlx.ScopedArrays(func() []*mlx.Array {
		prepared, err := before.call(nil, boundInputs{hidden: hidden, logits: logits, anchor: anchor})
		if err != nil {
			panic(err)
		}
		if len(prepared) != 3 || !blockArray(prepared[0], mlx.DTypeInt32, 1, length, k) || !blockArray(prepared[1], mlx.DTypeInt32, rows, k) || !blockFloatingArray(prepared[2], rows, k) {
			panic("invalid before_choose outputs")
		}
		candidates := prepared[0]
		chosen, probabilities := choose(prepared[1], prepared[2])
		if !blockArray(chosen, mlx.DTypeInt32, rows) || !blockArray(probabilities, mlx.DTypeFloat32, rows, k) {
			panic("invalid choose outputs")
		}
		selected, err := after.call(nil, boundInputs{candidates: candidates, chosen: chosen, probabilities: probabilities})
		if err != nil {
			panic(err)
		}
		if len(selected) != 2 || !blockArray(selected[0], mlx.DTypeInt32, 1, length) || !blockArray(selected[1], mlx.DTypeFloat32, 1, length, k) {
			panic("invalid after_choose outputs")
		}
		return []*mlx.Array{selected[0], candidates, selected[1]}
	})
	return out[0], out[1], out[2]
}

func blockArray(a *mlx.Array, dtype mlx.DType, shape ...int) bool {
	return a != nil && a.DType() == dtype && slices.Equal(a.Dims(), shape)
}

func blockFloatingArray(a *mlx.Array, shape ...int) bool {
	return a != nil && (a.DType() == mlx.DTypeBFloat16 || a.DType() == mlx.DTypeFloat16 || a.DType() == mlx.DTypeFloat32) && slices.Equal(a.Dims(), shape)
}

var (
	_ model.DraftModel    = (*blockDraft)(nil)
	_ model.BlockDraft    = (*blockDraft)(nil)
	_ model.BlockSelector = (*blockDraft)(nil)
)

func (b *blockDraft) selectorPrograms(length int) (*boundProgram, *boundProgram, int, error) {
	spec := b.model.descriptor.Draft.Block
	k := spec.TopK
	// Both flattened row indices and candidate-pair allocations must fit the
	// archived int32 indexing domain. Check division before multiplying.
	const limit = 1<<31 - 1
	if length < 1 || length >= spec.BlockSize || k < 1 || k > b.model.descriptor.VocabSize || k > limit/length || k > limit/(length*k) {
		return nil, nil, 0, fmt.Errorf("invalid selector width/allocation budget")
	}
	before, after := b.before[length], b.after[length]
	if before == nil || after == nil {
		return nil, nil, 0, fmt.Errorf("missing bound selector width %d", length)
	}
	return before, after, length * k, nil
}

func (m *Model) bindBlock(parameters map[string]*mlx.Array) (*blockDraft, error) {
	if m.descriptor.Version != contract.BlockDraftVersion || m.descriptor.Draft == nil || m.descriptor.Draft.Block == nil {
		return nil, fmt.Errorf("block draft requires a version 7 block declaration")
	}
	spec := m.descriptor.Draft.Block
	b := &blockDraft{model: m, before: make(map[int]*boundProgram), after: make(map[int]*boundProgram)}
	profiles := make([]contract.Profile, len(spec.Forward))
	for i, p := range spec.Forward {
		profiles[i] = contract.Profile{Inputs: p.Inputs, Outputs: p.Outputs, Program: p.Program}
	}
	region, err := m.bindNativeRegion(profiles, m.descriptor.Draft.States, m.descriptor.Draft.Caches, parameters)
	if err != nil {
		return nil, fmt.Errorf("bind block forward: %w", err)
	}
	for i, p := range spec.Forward {
		b.forward = append(b.forward, boundBlockProfile{context: p.Context, query: p.QueryLength, program: region.profiles[i].program})
	}
	b.head, err = bindProgram(spec.Head, parameters, m.prepared, m.calls, nil)
	if err != nil {
		return nil, fmt.Errorf("bind block head: %w", err)
	}
	for _, group := range []struct {
		name     string
		profiles []contract.Profile
		bound    map[int]*boundProgram
	}{
		{"before_choose", spec.BeforeChoose, b.before}, {"after_choose", spec.AfterChoose, b.after},
	} {
		for _, p := range group.profiles {
			program, err := bindProgram(p, parameters, m.prepared, m.calls, nil)
			if err != nil {
				return nil, fmt.Errorf("bind %s width %d: %w", group.name, p.QueryLength, err)
			}
			if group.bound[p.QueryLength] != nil {
				return nil, fmt.Errorf("duplicate %s width", group.name)
			}
			group.bound[p.QueryLength] = program
		}
	}
	return b, nil
}

func (b *blockDraft) selectProgram(offset, context, query int) (*boundProgram, error) {
	capacity := b.model.descriptor.ContextLength
	if offset < 0 || context < 0 || query < 0 || query > b.model.descriptor.Draft.Block.BlockSize || context > capacity-query || offset > capacity-context-query || context == 0 && query == 0 {
		return nil, fmt.Errorf("invalid block context/query/write extent")
	}
	var selected *boundProgram
	for _, p := range b.forward {
		if query == p.query && context >= p.context.Min && context <= p.context.Max {
			if selected != nil {
				return nil, fmt.Errorf("ambiguous bound block profile")
			}
			selected = p.program
		}
	}
	if selected == nil {
		return nil, fmt.Errorf("no bound block profile for C=%d Q=%d", context, query)
	}
	return selected, nil
}
