package qwen4_exp

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type linearAttention struct {
	QKV nn.LinearLayer
	Z   nn.LinearLayer
	B   nn.LinearLayer
	A   nn.LinearLayer
	Out nn.LinearLayer

	Conv       *nn.Conv1d
	NormWeight *mlx.Array
	DtBias     *mlx.Array
	ALog       *mlx.Array
	AExp       *mlx.Array
}

func loadLinearAttention(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string) (*linearAttention, error) {
	a := &linearAttention{
		QKV: linears.Make(prefix + ".in_proj_qkv"),
		Z:   linears.Make(prefix + ".in_proj_z"),
		B:   linears.Make(prefix + ".in_proj_b"),
		A:   linears.Make(prefix + ".in_proj_a"),
		Out: linears.Make(prefix + ".out_proj"),
	}
	var err error
	if a.QKV == nil || a.Z == nil || a.B == nil || a.A == nil || a.Out == nil {
		return nil, fmt.Errorf("missing linear attention projection at %s", prefix)
	}
	convWeight, err := requiredArray(tensors, prefix+".conv1d.weight", prefix+".conv1d")
	if err != nil {
		return nil, err
	}
	if convWeight.NumDims() == 3 && convWeight.Dim(1) == 1 {
		convWeight = mlx.Reshape(convWeight, int32(convWeight.Dim(0)), int32(convWeight.Dim(2)))
	}
	if convWeight.NumDims() != 2 {
		return nil, fmt.Errorf("%s.conv1d weight must reduce to 2D, got %dD", prefix, convWeight.NumDims())
	}
	a.Conv = nn.NewConv1d(mlx.ExpandDims(convWeight, 2), nil, 1, 0, 1, int32(convWeight.Dim(0)))
	if a.NormWeight, err = requiredArray(tensors, prefix+".norm.weight", prefix+".norm"); err != nil {
		return nil, err
	}
	if a.DtBias, err = requiredArray(tensors, prefix+".dt_bias", prefix+".dt_proj"); err != nil {
		return nil, err
	}
	if a.ALog, err = requiredArray(tensors, prefix+".A_log", prefix+".a_log"); err != nil {
		return nil, err
	}
	a.AExp = mlx.Exp(a.ALog.AsType(mlx.DTypeFloat32))
	return a, nil
}

var linearAttentionOutputGate = mlx.Compile2(
	"Qwen4LinearAttentionOutputGate",
	func(out, gate *mlx.Array) *mlx.Array {
		dtype := out.DType()
		return mlx.Mul(out.AsType(mlx.DTypeFloat32), mlx.Sigmoid(gate.AsType(mlx.DTypeFloat32))).AsType(dtype)
	},
	mlx.Shapeless(),
)

// project computes one forward's qkv and z projections and the concatenated
// beta/alpha projection, which all read x: one rows launch that writes the
// beta/alpha pair into a single buffer when every weight is MXFP8, or per
// weight otherwise.
func (a *linearAttention) project(x *mlx.Array) (qkv, z, ba *mlx.Array) {
	slots := [4]*mxfp8RowsSlot{
		rowsSlot(a.QKV, 0, 0),
		rowsSlot(a.Z, 1, 0),
		rowsSlot(a.B, 2, 0),
		rowsSlot(a.A, 2, int(a.B.OutputDim())),
	}
	if outs := projectMulti(x, slots); outs != nil {
		return outs[0], outs[1], outs[2]
	}
	return a.perWeightProject(x)
}

func (a *linearAttention) perWeightProject(x *mlx.Array) (qkv, z, ba *mlx.Array) {
	return mxfp8Project(a.QKV, x), mxfp8Project(a.Z, x),
		mlx.Concatenate([]*mlx.Array{a.B.Forward(x), a.A.Forward(x)}, -1)
}

func (a *linearAttention) Forward(x *mlx.Array, b *batch.Batch, c cache.Layer, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	// Multi-request verifies (packed or equal-length rectangular) must scan
	// each request from its own recurrent state. A shared [B, L>1] gated-delta
	// window mixes conv/delta history across requests (#20402).
	if rows, ok := c.(cache.RowCaches); ok && (b.Packed() || (len(rows.RowCaches()) > 1 && L > 1)) {
		return a.forwardRagged(x, b, c, rows.RowCaches(), cfg)
	}
	valueDim := cfg.LinearNumValueHeads * cfg.LinearValueHeadDim

	qkv, z, ba := a.project(x)
	z = mlx.Reshape(z, B, L, cfg.LinearNumValueHeads, cfg.LinearValueHeadDim)

	convTail := cfg.LinearConvKernelDim - 1
	options := []nn.RecurrentOption{nn.WithConvSiLU()}
	var recurrent cache.Recurrent
	// A speculative verification batch defers its recurrent inputs and
	// resolves them once acceptance picks each row's rollback boundary, so
	// the conv and the scan run unsegmented instead of capturing per-token
	// states: no snapshot splits are requested, and the conv window defers
	// with the scan for resolve to reconstruct each boundary's tail from.
	deferred, canDefer := c.(cache.RecurrentReplay)
	canDefer = canDefer && L > 1
	var splits []int
	if value, ok := c.(cache.Recurrent); ok {
		recurrent = value
		options = append(options, nn.WithRecurrentHistory(recurrent.Get(b, x.DType())))
		if !canDefer {
			if splits = recurrent.SnapshotSplits(int(L)); len(splits) > 0 {
				options = append(options, nn.WithSnapshotSplits(splits))
			}
		}
	} else {
		options = append(options, nn.WithRecurrentState(
			mlx.Zeros(x.DType(), int(B), int(convTail), qkv.Dim(2)),
			mlx.Zeros(mlx.DTypeFloat32, int(B), int(cfg.LinearNumValueHeads), int(cfg.LinearValueHeadDim), int(cfg.LinearKeyHeadDim)),
		))
	}

	var convOut, window *mlx.Array
	var convState, deltaState []*mlx.Array
	var out, end *mlx.Array
	var replay nn.GatedDeltaReplay
	if canDefer {
		convOut, window = nn.CausalConv1DWindow(b, qkv, a.Conv, int(convTail), options...)
		out, end, replay = nn.GatedDeltaForReplay(b, convOut, ba, a.DtBias, a.AExp, options...)
	} else {
		convOut, convState = nn.CausalConv1D(b, qkv, a.Conv, int(convTail), options...)
		out, deltaState = nn.GatedDelta(b, convOut, ba, a.DtBias, a.AExp, options...)
	}
	outType := out.DType()
	out = mlx.RMSNormFn(out, a.NormWeight, cfg.RMSNormEps)
	// Qwen 4 uses a sigmoid Gated DeltaNet output gate rather than the SiLU
	// gate used by Qwen3.5.
	out = linearAttentionOutputGate(out.AsType(outType), z)
	out = mxfp8Project(a.Out, mlx.Reshape(out, B, L, valueDim))
	if canDefer {
		deferred.PutReplay(b, window, end, replay)
	} else if recurrent != nil {
		recurrent.Put(b, convState, deltaState)
	}
	return out
}

// forwardRagged runs a packed forward's conv and gated-delta scan per
// request: each request's segment starts from its own recurrent state, keeps
// its own snapshot boundaries and rollback rows, and lands in its own cache,
// exactly as its solo forward would. The projections, norm, gate and output
// projection stay packed over the concatenated rows. A speculative batch
// defers every row's inputs together, so a rolled-back row recomputes its
// state instead of capturing per-token states inside its scan.
func (a *linearAttention) forwardRagged(x *mlx.Array, b *batch.Batch, layer cache.Layer, rows []cache.Cache, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	valueDim := cfg.LinearNumValueHeads * cfg.LinearValueHeadDim
	convTail := cfg.LinearConvKernelDim - 1

	qkv := a.QKV.Forward(x)
	z := mlx.Reshape(a.Z.Forward(x), B, L, cfg.LinearNumValueHeads, cfg.LinearValueHeadDim)
	ba := mlx.Concatenate([]*mlx.Array{a.B.Forward(x), a.A.Forward(x)}, -1)

	deferred, canDefer := layer.(cache.PackedRecurrentReplay)
	for i := range rows {
		if n := int(b.SeqQueryLens[i]); n < 2 {
			canDefer = false
			break
		}
	}
	outs := make([]*mlx.Array, len(rows))
	rowWindow := make([]*mlx.Array, len(rows))
	rowEnd := make([]*mlx.Array, len(rows))
	replays := make([]nn.GatedDeltaReplay, len(rows))
	for i, row := range rows {
		rec := row.(cache.Recurrent)
		bi := b.Row(i)
		options := []nn.RecurrentOption{nn.WithConvSiLU(), nn.WithRecurrentHistory(rec.Get(bi, x.DType()))}
		// A deferring row runs its conv and scan unsegmented and keeps no
		// per-boundary tails: the conv window defers with the scan, and
		// resolve reconstructs the boundary's tail it keeps.
		if !canDefer {
			if splits := rec.SnapshotSplits(int(b.SeqQueryLens[i])); len(splits) > 0 {
				options = append(options, nn.WithSnapshotSplits(splits))
			}
		}
		convInput, baRow := b.RowSlice(qkv, i, 1), b.RowSlice(ba, i, 1)
		if canDefer {
			convOut, window := nn.CausalConv1DWindow(bi, convInput, a.Conv, int(convTail), options...)
			out, end, replay := nn.GatedDeltaForReplay(bi, convOut, baRow, a.DtBias, a.AExp, options...)
			outs[i], rowEnd[i], rowWindow[i], replays[i] = out, end, window, replay
			continue
		}
		convOut, convState := nn.CausalConv1D(bi, convInput, a.Conv, int(convTail), options...)
		out, deltaState := nn.GatedDelta(bi, convOut, baRow, a.DtBias, a.AExp, options...)
		rec.Put(bi, convState, deltaState)
		outs[i] = out
	}
	if canDefer {
		deferred.PutReplayRows(b, rowWindow, rowEnd, replays)
	}
	out := mlx.Concatenate(outs, b.RowConcatenateAxis(1))
	outType := out.DType()
	out = mlx.RMSNormFn(out, a.NormWeight, cfg.RMSNormEps)
	out = linearAttentionOutputGate(out.AsType(outType), z)
	return a.Out.Forward(mlx.Reshape(out, B, L, valueDim))
}
