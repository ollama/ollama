package qwen4_exp

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type hyperConnection struct {
	Norm         *streamRMSNorm
	InputMixDown nn.LinearLayer
	InputMixUp   nn.LinearLayer
	BlockInject  nn.LinearLayer
	PackedInput  nn.LinearLayer
	MixDownDim   int32
	// Count is the stream-count divisor in the activation dtype. It is built
	// once at load: a forward that rebuilt it would launch a cast kernel per
	// connection instead of reusing a constant.
	Count *mlx.Array
}

type hyperConnectionState struct {
	residual *mlx.Array
	normed   *mlx.Array
	inject   *mlx.Array
	// packed is the packed input projection output holding inject's logits
	// after MixDownDim columns, packedWidth wide.
	packed      *mlx.Array
	packedWidth int
}

func loadHyperConnection(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string, withInjection bool, cfg *Config) (*hyperConnection, error) {
	h := &hyperConnection{}
	var err error
	if h.Norm, err = loadStreamNorm(tensors, prefix+".hc_norm", cfg); err != nil {
		return nil, err
	}
	// The norm weight is the residual's activation dtype, which is also what
	// every connection arithmetic runs in.
	h.Count = mlx.NewScalarArray(float32(cfg.HCCount)).AsType(h.Norm.Weight.DType())
	if h.InputMixDown, err = requiredLinear(linears, prefix+".input_mix_weight_down"); err != nil {
		return nil, err
	}
	h.MixDownDim = h.InputMixDown.OutputDim()
	if h.InputMixUp, err = requiredLinear(linears, prefix+".input_mix_weight_up"); err != nil {
		return nil, err
	}
	if withInjection {
		if h.BlockInject, err = requiredLinear(linears, prefix+".block_inject_weight"); err != nil {
			return nil, err
		}
		if packed := packHyperConnectionInput(h.InputMixDown, h.BlockInject); packed != nil {
			h.PackedInput = packed
			h.InputMixDown = nil
			h.BlockInject = nil
		}
	}
	return h, nil
}

func packHyperConnectionInput(down, inject nn.LinearLayer) nn.LinearLayer {
	switch down := down.(type) {
	case *nn.Linear:
		inject, ok := inject.(*nn.Linear)
		if !ok || down.Bias != nil || inject.Bias != nil || down.Weight.Dim(1) != inject.Weight.Dim(1) {
			return nil
		}
		return nn.NewLinear(mlx.Concatenate([]*mlx.Array{down.Weight, inject.Weight}, 0), nil)
	case *nn.QuantizedLinear:
		inject, ok := inject.(*nn.QuantizedLinear)
		if !ok || down.Bias != nil || inject.Bias != nil ||
			down.Scales == nil || inject.Scales == nil ||
			down.QBiases != nil || inject.QBiases != nil ||
			down.GlobalScale != nil || inject.GlobalScale != nil ||
			down.GroupSize != inject.GroupSize || down.Bits != inject.Bits || down.Mode != inject.Mode ||
			down.Weight.NumDims() != 2 || inject.Weight.NumDims() != 2 ||
			down.Scales.NumDims() != 2 || inject.Scales.NumDims() != 2 ||
			down.Weight.Dim(1) != inject.Weight.Dim(1) || down.Scales.Dim(1) != inject.Scales.Dim(1) {
			return nil
		}
		return &nn.QuantizedLinear{
			Weight:    mlx.Concatenate([]*mlx.Array{down.Weight, inject.Weight}, 0),
			Scales:    mlx.Concatenate([]*mlx.Array{down.Scales, inject.Scales}, 0),
			GroupSize: down.GroupSize,
			Bits:      down.Bits,
			Mode:      down.Mode,
		}
	}
	return nil
}

var (
	hyperConnectionSiLU = mlx.Compile2(
		"Qwen4HyperConnectionSiLU",
		func(x, count *mlx.Array) *mlx.Array {
			return mlx.SiLU(mlx.Div(x, count))
		},
		mlx.Shapeless(),
	)
	hyperConnectionMix = mlx.Compile3(
		"Qwen4HyperConnectionMix",
		func(streams, mix, count *mlx.Array) *mlx.Array {
			return mlx.Div(mlx.Sum(mlx.Mul(streams, mlx.Sigmoid(mix)), 2, false), count)
		},
		mlx.Shapeless(),
	)
	hyperConnectionInject = mlx.Compile(
		"Qwen4HyperConnectionInject",
		func(in ...*mlx.Array) []*mlx.Array {
			residual, branch, logits, count := in[0], in[1], in[2], in[3]
			weight := mlx.Sigmoid(mlx.Div(logits, count))
			two := mlx.FromValue(float32(2)).AsType(weight.DType())
			weight = mlx.Mul(weight, two)
			update := mlx.Mul(mlx.ExpandDims(weight, -1), mlx.ExpandDims(branch, -2))
			return []*mlx.Array{mlx.Add(residual, update)}
		},
		mlx.Shapeless(),
	)
)

func expandStreams(x *mlx.Array, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	expanded := mlx.Tile(mlx.ExpandDims(x, -2), []int32{1, 1, cfg.HCCount, 1})
	return mlx.Reshape(expanded, B, L, cfg.HCCount*cfg.HiddenSize)
}

// Prepare reduces the residual streams into one branch input and preserves
// the state needed to inject the branch output.
func (h *hyperConnection) Prepare(residual *mlx.Array, cfg *Config) (*mlx.Array, hyperConnectionState) {
	return h.PrepareNormed(residual, h.Norm.Forward(residual, cfg.RMSNormEps), cfg)
}

// PrepareNormed is Prepare for a residual whose stream norm is already
// computed, as InjectNorm returns it. Where the shapes fit, the down
// projection applies the silu and the up projection the stream mix in their
// epilogues, two launches instead of four.
func (h *hyperConnection) PrepareNormed(residual, normed *mlx.Array, cfg *Config) (*mlx.Array, hyperConnectionState) {
	dims := residual.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	if normed.Dim(normed.NumDims()-1) != int(cfg.HCCount*cfg.HiddenSize) {
		// The stream norm leaves [B, L, S, D]; the projections and the stream
		// kernels below read the same memory flat.
		normed = mlx.Reshape(normed, B, L, cfg.HCCount*cfg.HiddenSize)
	}
	state := hyperConnectionState{residual: residual, normed: normed}
	count := float32(cfg.HCCount)
	var mixHidden *mlx.Array
	if h.PackedInput != nil {
		if packed, silu := mxfp8ProjectSiLU(h.PackedInput, normed, count, int(h.MixDownDim)); packed != nil {
			state.packed, state.packedWidth = packed, packed.Dim(2)
			state.inject = packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(int(h.MixDownDim), mlx.End))
			mixHidden = silu
		}
	} else if _, silu := mxfp8ProjectSiLU(h.InputMixDown, normed, count, int(h.MixDownDim)); silu != nil {
		mixHidden = silu
	}
	if mixHidden == nil {
		// Graph path, the reference for the fused epilogues.
		var down *mlx.Array
		if h.PackedInput != nil {
			packed := mxfp8Project(h.PackedInput, normed)
			down = packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(h.MixDownDim)))
			state.inject = packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(int(h.MixDownDim), mlx.End))
			state.packed, state.packedWidth = packed, packed.Dim(2)
		} else {
			down = mxfp8Project(h.InputMixDown, normed)
		}
		mixHidden = hyperConnectionSiLU(down, h.countFor(down.DType()))
	}
	if branch := hcUpMix(h.InputMixUp, mixHidden, normed, int(cfg.HCCount), int(cfg.HiddenSize), count); branch != nil {
		return branch, state
	}
	mix := mxfp8Project(h.InputMixUp, mixHidden)
	if branch := hcMix(normed, mix, int(cfg.HCCount), int(cfg.HiddenSize)); branch != nil {
		return branch, state
	}
	mix = mlx.Reshape(mix, B, L, cfg.HCCount, cfg.HiddenSize)
	return hyperConnectionMix(mlx.Reshape(normed, B, L, cfg.HCCount, cfg.HiddenSize), mix, h.countFor(mixHidden.DType())), state
}

// injectLogits returns the per-stream inject logits — the packed projection
// output as it arrives, else a dedicated projection — and the logits' offset
// within each row. The inject kernels read them flat over the rows.
func (h *hyperConnection) injectLogits(state hyperConnectionState, cfg *Config) (*mlx.Array, int, int) {
	if state.packed != nil {
		return state.packed, state.packedWidth, int(h.MixDownDim)
	}
	logits := state.inject
	if logits == nil {
		logits = h.BlockInject.Forward(state.normed)
	}
	return logits, int(cfg.HCCount), 0
}

// Inject broadcasts one branch result back into the residual streams. The
// public HC post-connection uses 2*sigmoid so an untrained coefficient is one;
// block_inject_weight has exactly one dynamic coefficient per stream.
func (h *hyperConnection) Inject(state hyperConnectionState, branch *mlx.Array, cfg *Config) *mlx.Array {
	logits, stride, offset := h.injectLogits(state, cfg)
	if out := hcInject(state.residual, branch, logits, int(cfg.HCCount), int(cfg.HiddenSize), stride, offset); out != nil {
		return out
	}
	return h.injectGraph(state, branch, cfg)
}

// InjectNorm is Inject followed by next's stream norm of the result, in one
// launch where the kernel takes the shapes.
func (h *hyperConnection) InjectNorm(state hyperConnectionState, branch *mlx.Array, next *streamRMSNorm, cfg *Config) (residual, normed *mlx.Array) {
	logits, stride, offset := h.injectLogits(state, cfg)
	out, norm := hcInjectNorm(state.residual, branch, logits, int(cfg.HCCount), int(cfg.HiddenSize),
		stride, offset, next.Weight, cfg.RMSNormEps)
	if out != nil {
		return out, norm
	}
	residual = h.Inject(state, branch, cfg)
	return residual, next.Forward(residual, cfg.RMSNormEps)
}

// injectGraph is Inject's graph path, the reference for the fused kernels.
func (h *hyperConnection) injectGraph(state hyperConnectionState, branch *mlx.Array, cfg *Config) *mlx.Array {
	dims := branch.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	logits := state.inject
	if logits == nil {
		logits = h.BlockInject.Forward(state.normed)
	}
	residual := mlx.Reshape(state.residual, B, L, cfg.HCCount, cfg.HiddenSize)
	out := hyperConnectionInject(residual, branch, logits, h.countFor(logits.DType()))[0]
	return mlx.Reshape(out, B, L, cfg.HCCount*cfg.HiddenSize)
}

// countFor is the load-time stream-count constant in dtype. A model whose
// activation dtype differs from the norm weight's still gets the right count,
// it just pays the cast the load-time constant avoids.
func (h *hyperConnection) countFor(dtype mlx.DType) *mlx.Array {
	if h.Count.DType() == dtype {
		return h.Count
	}
	return h.Count.AsType(dtype)
}

// Reduce applies the trained input mixer as the final stream reduction. The
// final checkpoint mixer has no block injection tensor, matching this role.
func (h *hyperConnection) Reduce(residual *mlx.Array, cfg *Config) *mlx.Array {
	branch, _ := h.Prepare(residual, cfg)
	return branch
}

type streamRMSNorm struct {
	Weight *mlx.Array
	// EpsArray holds the load-time epsilon scalar so a forward does not build
	// and upload one per call.
	Eps    float32
	EpsArr *mlx.Array
}

func loadStreamNorm(tensors map[string]*mlx.Array, name string, cfg *Config) (*streamRMSNorm, error) {
	weight, err := requiredArray(tensors, name+".weight", name)
	if err != nil {
		return nil, err
	}
	if weight.Size() != int(cfg.HCCount*cfg.HiddenSize) {
		return nil, fmt.Errorf("%s has %d elements, want %d", name, weight.Size(), cfg.HCCount*cfg.HiddenSize)
	}
	weight = mlx.Reshape(mlx.AddScalar(weight, 1), cfg.HCCount, cfg.HiddenSize)
	return &streamRMSNorm{Weight: weight, Eps: cfg.RMSNormEps, EpsArr: mlx.NewScalarArray(cfg.RMSNormEps)}, nil
}

var streamRMSNormFn = mlx.Compile(
	"Qwen4StreamRMSNorm",
	func(in ...*mlx.Array) []*mlx.Array {
		x, weight, eps := in[0], in[1], in[2]
		dtype := x.DType()
		values := x.AsType(mlx.DTypeFloat32)
		meanSquare := mlx.Mean(mlx.Mul(values, values), -1, true)
		invRMS := mlx.Div(mlx.NewScalarArray(1), mlx.Add(meanSquare, eps).Sqrt())
		return []*mlx.Array{mlx.Mul(mlx.Mul(values, invRMS), weight.AsType(mlx.DTypeFloat32)).AsType(dtype)}
	},
	mlx.Shapeless(),
)

func (n *streamRMSNorm) Forward(x *mlx.Array, eps float32) *mlx.Array {
	originalShape := x.Dims()
	if originalShape[len(originalShape)-1] == n.Weight.Size() {
		shape := append([]int(nil), originalShape[:len(originalShape)-1]...)
		shape = append(shape, n.Weight.Dim(0), n.Weight.Dim(1))
		x = x.Reshape(shape...)
	}
	// One fused launch where the backend supports it; the compiled graph below
	// is the fallback and stays the reference for equivalence tests.
	if out := mlx.StreamRMSNorm(x, n.Weight, eps); out != nil {
		return out.Reshape(originalShape...)
	}
	epsArray := n.EpsArr
	if epsArray == nil || eps != n.Eps {
		epsArray = mlx.NewScalarArray(eps)
	}
	normalized := streamRMSNormFn(x, n.Weight, epsArray)[0]
	return normalized.Reshape(originalShape...)
}
