package graph

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
	contract "github.com/ollama/ollama/model/graph"
)

type boundAttention struct {
	owner string
	mask  nn.AttentionMask
	cases []boundAttentionCase
}

type boundAttentionCase struct {
	mode     string
	window   int
	function boundFunction
}

func bindAttentionUpdate(owner contract.Cache, index int, key, value contract.State, capacity int) effectCall {
	dtype := map[string]mlx.DType{"BF16": mlx.DTypeBFloat16, "F16": mlx.DTypeFloat16, "F32": mlx.DTypeFloat32}[key.DType]
	heads, keyWidth, valueWidth := key.Shape[1], key.Shape[3], value.Shape[3]
	return func(ctx *boundContext, args []*mlx.Array) ([]*mlx.Array, error) {
		if ctx == nil || ctx.batch == nil || index >= len(ctx.caches) || len(args) != 2 || ctx.histories == nil || ctx.histories[owner.Name] != nil {
			return nil, fmt.Errorf("invalid native attention update context")
		}
		var c cache.Attention
		switch owner.Kind {
		case "kv":
			v, ok := ctx.caches[index].(*cache.KVCache)
			if !ok || v == nil {
				return nil, fmt.Errorf("native attention owner mismatch")
			}
			c = v
		case "rotating_kv":
			v, ok := ctx.caches[index].(*cache.RotatingKVCache)
			if !ok || v == nil {
				return nil, fmt.Errorf("native attention owner mismatch")
			}
			c = v
		}
		position, rows := ctx.writeOffset, ctx.writeLength
		if c == nil || c.(cache.Cache).Offset() != position || position < 0 || rows < 1 || rows > capacity || position > capacity-rows {
			return nil, fmt.Errorf("native attention write extent/offset mismatch")
		}
		for j, width := range []int{keyWidth, valueWidth} {
			a := args[j]
			if a == nil || a.DType() != dtype || !slices.Equal(a.Dims(), []int{1, heads, rows, width}) {
				return nil, fmt.Errorf("invalid native attention operand %d", j)
			}
		}
		history := c.Update(ctx.batch, args[0], args[1])
		if history == nil || history.K() == nil || history.V() == nil {
			return nil, fmt.Errorf("native attention update returned no history")
		}
		ctx.histories[owner.Name] = history
		return []*mlx.Array{history.K(), history.V()}, nil
	}
}

func bindAttention(a *contract.Attention, functions map[string]arrayCall) (*boundAttention, error) {
	b := &boundAttention{owner: a.Cache, cases: make([]boundAttentionCase, len(a.Cases))}
	switch a.Mask {
	case "none":
	case "causal":
		b.mask = nn.CausalMask()
	default:
		return nil, fmt.Errorf("invalid attention mask %q", a.Mask)
	}
	for i, c := range a.Cases {
		f, err := bindFunction(c.Call, functions)
		if err != nil {
			return nil, err
		}
		b.cases[i] = boundAttentionCase{mode: c.Mode, window: c.Window, function: f}
	}
	return b, nil
}

func (a *boundAttention) invoke(ctx *boundContext, args []*mlx.Array) ([]*mlx.Array, error) {
	if ctx == nil || ctx.batch == nil || len(args) != 3 || args[0] == nil {
		return nil, fmt.Errorf("invalid attention history context")
	}
	h := ctx.histories[a.owner]
	// The archived leaf must consume the exact history returned by Update,
	// including its physical ordering and mask applier, never a reconstructed View.
	if h == nil || h.K() == nil || h.V() == nil || args[1] != h.K() || args[2] != h.V() {
		return nil, fmt.Errorf("attention history lineage mismatch for %q", a.owner)
	}
	d, err := h.ResolveAttentionMask(ctx.batch, a.mask)
	if err != nil {
		return nil, err
	}
	return a.dispatch(d, args)
}

func (a *boundAttention) dispatch(d nn.AttentionDispatch, args []*mlx.Array) ([]*mlx.Array, error) {
	if len(args) != 3 || d.QueryValid != nil || (d.Mode == "array") != (d.Mask != nil) {
		return nil, fmt.Errorf("unsupported attention mask/query validity")
	}
	for i := range a.cases {
		c := &a.cases[i]
		if c.mode == d.Mode && c.window == d.Window {
			if d.Mode == "array" {
				return c.function.invoke([]*mlx.Array{args[0], args[1], args[2], d.Mask})
			}
			return c.function.invoke(args)
		}
	}
	return nil, fmt.Errorf("no archived attention case for mode %q window %d", d.Mode, d.Window)
}
