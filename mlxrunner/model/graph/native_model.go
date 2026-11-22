package graph

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	contract "github.com/ollama/ollama/model/graph"
)

type nativeRegion struct {
	owners   int
	kinds    []string
	profiles []nativeProfile
}

type nativeProfile struct {
	queryMin, queryMax     int
	historyMin, historyMax int
	program                *boundProgram
}

func (m *Model) bindNative(parameters map[string]*mlx.Array) error {
	d := m.descriptor
	target, err := m.bindNativeRegion(d.Forward, d.States, d.Caches, parameters)
	if err != nil {
		return fmt.Errorf("bind forward: %w", err)
	}
	var draft *nativeRegion
	if d.Draft != nil {
		draft, err = m.bindNativeRegion(d.Draft.Forward, d.Draft.States, d.Draft.Caches, parameters)
		if err != nil {
			return fmt.Errorf("bind draft: %w", err)
		}
	}
	head, err := bindProgram(d.Head, parameters, m.prepared, m.calls, nil)
	if err != nil {
		return fmt.Errorf("bind head: %w", err)
	}
	m.nativeTarget, m.nativeDraft, m.nativeHead = target, draft, head
	return nil
}

func (m *Model) bindNativeRegion(profiles []contract.Profile, states []contract.State, owners []contract.Cache, parameters map[string]*mlx.Array) (*nativeRegion, error) {
	byName := make(map[string]contract.State, len(states))
	for _, state := range states {
		byName[state.Name] = state
	}
	effects := make(map[string]effectCall, len(owners))
	recurrent := make(map[string]boundRecurrentOwner)
	region := &nativeRegion{owners: len(owners), kinds: make([]string, len(owners))}
	for i, owner := range owners {
		region.kinds[i] = owner.Kind
		if owner.Kind == "recurrent" {
			conv, delta := byName[owner.Conv], byName[owner.Recurrent]
			if len(conv.Shape) != 3 || len(delta.Shape) != 4 {
				return nil, fmt.Errorf("invalid recurrent owner geometry")
			}
			recurrent[owner.Name] = boundRecurrentOwner{
				index: i, name: owner.Name, conv: [3]int(conv.Shape), delta: [4]int(delta.Shape),
				dtype: map[string]mlx.DType{"BF16": mlx.DTypeBFloat16, "F16": mlx.DTypeFloat16, "F32": mlx.DTypeFloat32}[conv.DType],
				ops:   nativeRecurrentArrayOps(),
			}
			continue
		}
		if owner.Kind != "kv" {
			return nil, fmt.Errorf("unsupported native cache kind %q", owner.Kind)
		}
		key, value := byName[owner.Key], byName[owner.Value]
		dtype := map[string]mlx.DType{"BF16": mlx.DTypeBFloat16, "F16": mlx.DTypeFloat16, "F32": mlx.DTypeFloat32}[key.DType]
		heads, keyWidth, valueWidth := key.Shape[1], key.Shape[3], value.Shape[3]
		effects[owner.Name] = func(ctx *boundContext, args []*mlx.Array) ([]*mlx.Array, error) {
			if ctx == nil || ctx.batch == nil || i >= len(ctx.caches) || len(args) != 2 {
				return nil, fmt.Errorf("invalid native attention context")
			}
			c, ok := ctx.caches[i].(*cache.KVCache)
			if !ok || c == nil || len(ctx.batch.SeqOffsets) != 1 || c.Offset() != int(ctx.batch.SeqOffsets[0]) {
				return nil, fmt.Errorf("native attention owner/offset mismatch")
			}
			query := ctx.batch.InputIDs.Dim(1)
			for j, width := range []int{keyWidth, valueWidth} {
				a := args[j]
				if a == nil || a.DType() != dtype || !slices.Equal(a.Dims(), []int{1, heads, query, width}) {
					return nil, fmt.Errorf("invalid native attention operand %d", j)
				}
			}
			history := c.Update(ctx.batch, args[0], args[1])
			return []*mlx.Array{history.K(), history.V()}, nil
		}
	}
	for _, profile := range profiles {
		p, err := bindProgramWithOwners(profile, parameters, m.prepared, m.calls, effects, recurrent)
		if err != nil {
			return nil, err
		}
		lo, hi := profile.MinQueryLength, profile.MaxQueryLength
		if lo == 0 {
			lo, hi = profile.QueryLength, profile.QueryLength
		}
		bound := nativeProfile{queryMin: lo, queryMax: hi, historyMax: m.descriptor.ContextLength, program: p}
		if profile.Selector != nil {
			bound.historyMin, bound.historyMax = profile.Selector.MinExtent, profile.Selector.MaxExtent
		}
		region.profiles = append(region.profiles, bound)
	}
	return region, nil
}

func (r *nativeRegion) selectProgram(b *batch.Batch, owners []cache.Cache, position, query int) (*boundProgram, error) {
	if len(owners) != r.owners {
		return nil, fmt.Errorf("native cache count mismatch")
	}
	for i, owner := range owners {
		valid := false
		switch r.kinds[i] {
		case "kv":
			c, ok := owner.(*cache.KVCache)
			valid = ok && c != nil && c.Offset() == position
		case "recurrent":
			c, ok := owner.(*cache.RecurrentCache)
			valid = ok && c != nil && c.Offset() == position
		}
		if !valid {
			return nil, fmt.Errorf("native cache owner/offset mismatch")
		}
	}
	if len(b.SeqQueryLens) != 1 || int(b.SeqQueryLens[0]) != query {
		return nil, fmt.Errorf("native query length mismatch")
	}
	// Every admitted KV owner appends this same single-sequence query.
	extent := position + query
	for _, profile := range r.profiles {
		if query >= profile.queryMin && query <= profile.queryMax && extent >= profile.historyMin && extent <= profile.historyMax {
			return profile.program, nil
		}
	}
	return nil, fmt.Errorf("no native graph profile for query %d history %d", query, extent)
}

func (m *Model) forwardNative(b *batch.Batch, owners []cache.Cache, draft bool) (*mlx.Array, *mlx.Array) {
	if !m.loaded || m.nativeTarget == nil {
		panic("native graph weights are not loaded")
	}
	if b == nil || len(b.SeqOffsets) != 1 || b.InputIDs == nil || b.InputIDs.NumDims() != 2 || b.InputIDs.Dim(0) != 1 || b.InputIDs.DType() != mlx.DTypeInt32 || b.Layout != nil || len(b.Media) != 0 {
		panic("graph supports single-sequence text batches only")
	}
	position, query := int(b.SeqOffsets[0]), b.InputIDs.Dim(1)
	if position < 0 || query < 1 || query > m.descriptor.ContextLength || position > m.descriptor.ContextLength-query {
		panic("invalid native graph context range")
	}
	region := m.nativeTarget
	if draft {
		region = m.nativeDraft
		if region == nil || b.Hidden == nil || b.Hidden.DType() != mlx.DTypeBFloat16 || !slices.Equal(b.Hidden.Dims(), []int{1, query, m.descriptor.HiddenSize}) {
			panic("invalid graph draft conditioning")
		}
	}
	program, err := region.selectProgram(b, owners, position, query)
	if err != nil {
		panic(err)
	}
	out := mlx.ScopedArrays(func() []*mlx.Array {
		result, err := program.call(&boundContext{batch: b, caches: owners}, boundInputs{
			tokens: b.InputIDs, offset: mlx.FromValues(b.SeqOffsets, 1), conditioning: b.Hidden,
		})
		if err != nil {
			panic(err)
		}
		if len(result) != 1 || result[0].DType() != mlx.DTypeBFloat16 || !slices.Equal(result[0].Dims(), []int{1, query, m.descriptor.HiddenSize}) {
			panic("invalid native graph hidden output")
		}
		return result
	})
	return out[0], out[0]
}

func (m *Model) unembedNative(hidden *mlx.Array) *mlx.Array {
	if !m.loaded || m.nativeHead == nil {
		panic("native graph weights are not loaded")
	}
	if hidden == nil || hidden.NumDims() == 0 || hidden.Dims()[hidden.NumDims()-1] != m.descriptor.HiddenSize {
		panic("invalid graph head hidden shape")
	}
	rows := hidden.Size() / m.descriptor.HiddenSize
	if !m.descriptor.Head.AcceptsQuery(rows) {
		panic("graph head does not cover hidden row count")
	}
	shape := append(slices.Clone(hidden.Dims()[:hidden.NumDims()-1]), m.descriptor.VocabSize)
	input := hidden
	if !slices.Equal(input.Dims(), []int{1, rows, m.descriptor.HiddenSize}) {
		input = input.Reshape(1, rows, m.descriptor.HiddenSize)
	}
	out, err := m.nativeHead.call(nil, boundInputs{hidden: input})
	if err != nil {
		panic(err)
	}
	if len(out) != 1 || !slices.Equal(out[0].Dims(), []int{1, rows, m.descriptor.VocabSize}) {
		panic("invalid graph head output")
	}
	if !slices.Equal(out[0].Dims(), shape) {
		return out[0].Reshape(shape...)
	}
	return out[0]
}
