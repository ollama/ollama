package qwen4_exp

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type sparseMoE struct {
	Gate       nn.LinearLayer
	GateUp     *expertProjection
	Down       *expertProjection
	SharedGate nn.LinearLayer
	Shared     *denseMLP
}

type denseMLP struct {
	GateProj nn.LinearLayer
	UpProj   nn.LinearLayer
	DownProj nn.LinearLayer
}

func (m *denseMLP) Forward(x *mlx.Array) *mlx.Array {
	return mxfp8Project(m.DownProj, mlx.SwiGLU(mxfp8Project(m.GateProj, x), mxfp8Project(m.UpProj, x)))
}

// expertProjection keeps a packed expert bank and its quantization companions
// together. Unquantized weights are transposed once at load for GatherMM.
type expertProjection struct {
	Weight      *mlx.Array
	Scales      *mlx.Array
	Biases      *mlx.Array
	GlobalScale *mlx.Array
	GroupSize   int
	Bits        int
	Mode        string
}

// MLX's Metal GatherQMM runs its sorted kernel only for at least
// sortedKernelMinRoutes routes averaging sortedKernelRoutes an expert
// (GatherQMM::eval_gpu in mlx/backend/metal/quantized.cpp).
// TestSortedKernelThreshold fails when MLX moves them.
const (
	sortedKernelMinRoutes = 16
	sortedKernelRoutes    = 4
)

func sortedKernelThreshold(experts int) int {
	return max(sortedKernelMinRoutes, sortedKernelRoutes*experts)
}

func (p *expertProjection) Forward(x, indices *mlx.Array, sorted bool) *mlx.Array {
	if p.Scales == nil {
		return mlx.GatherMM(x, p.Weight, nil, indices, sorted)
	}
	// A sorted batch under Metal's threshold runs the slower per-route
	// kernel. Repeating the last expert keeps the order and lifts the batch
	// over the threshold; the padded products are dropped. Batches under
	// half the threshold, and CUDA, are unmeasured and left alone.
	routes, pad := indices.Dim(0), 0
	if threshold := sortedKernelThreshold(p.Weight.Dim(0)); sorted && 2*routes >= threshold && mlx.MetalIsAvailable() {
		pad = max(threshold-routes, 0)
	}
	if pad > 0 {
		x = mlx.PadConstant(x, []int{0}, []int{0}, []int{pad})
		// "edge" repeats the last row; the pad value is unused.
		indices = mlx.Pad(indices, []int{0}, []int{0}, []int{pad}, mlx.NewScalarArray(0), "edge")
	}
	out := mlx.GatherQMM(x, p.Weight, p.Scales, p.Biases,
		nil, indices, true, p.GroupSize, p.Bits, p.Mode, p.GlobalScale, sorted)
	if pad > 0 {
		out = out.Slice(mlx.Slice(0, routes), mlx.Slice(), mlx.Slice(), mlx.Slice())
	}
	return out
}

func (m *Model) loadExpertProjection(tensors map[string]*mlx.Array, base string) (*expertProjection, error) {
	p := &expertProjection{}
	var key string
	for _, candidate := range []string{base, base + ".weight"} {
		if p.Weight = tensors[candidate]; p.Weight != nil {
			key = candidate
			break
		}
	}
	if p.Weight == nil {
		return nil, fmt.Errorf("missing packed expert tensor %q", base)
	}
	p.Scales = tensors[key+"_scale"]
	if p.Scales == nil {
		p.Weight = mlx.Transpose(p.Weight, 0, 2, 1)
	} else {
		p.Biases = tensors[key+"_qbias"]
		p.GroupSize, p.Bits, p.Mode = model.ResolveLinearQuantParams(m.quantGroup, m.quantBits, m.quantMode, m.tensorQuant, key, p.Weight, p.Scales)
		if !model.SupportsGatherQMM(p.Mode, p.Bits) {
			return nil, fmt.Errorf("packed expert tensor %q uses unsupported quantization mode=%q bits=%d", key, p.Mode, p.Bits)
		}
	}
	var err error
	p.GlobalScale, err = loadExpertGlobalScale(tensors, base, p.Weight.Dim(0), p.Mode)
	if err != nil {
		return nil, err
	}
	return p, nil
}

func (m *Model) loadSparseMoE(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string) (*sparseMoE, error) {
	moe := &sparseMoE{}
	var err error
	if moe.Gate, err = requiredLinear(linears, prefix+".gate"); err != nil {
		return nil, err
	}
	if moe.GateUp, err = m.loadExpertProjection(tensors, prefix+".experts.gate_up_proj"); err != nil {
		return nil, err
	}
	if moe.Down, err = m.loadExpertProjection(tensors, prefix+".experts.down_proj"); err != nil {
		return nil, err
	}
	// Routed experts index the banks by the router's output position.
	if experts := int(m.NumExperts); int(moe.Gate.OutputDim()) != experts || moe.GateUp.Weight.Dim(0) != experts || moe.Down.Weight.Dim(0) != experts {
		return nil, fmt.Errorf("%s: router width %d and expert banks %d, %d do not match num_experts %d",
			prefix, moe.Gate.OutputDim(), moe.GateUp.Weight.Dim(0), moe.Down.Weight.Dim(0), experts)
	}
	if moe.SharedGate, err = requiredLinear(linears, prefix+".shared_expert_gate"); err != nil {
		return nil, err
	}
	moe.Shared = &denseMLP{
		GateProj: linears.Make(prefix + ".shared_expert.gate_proj"),
		UpProj:   linears.Make(prefix + ".shared_expert.up_proj"),
		DownProj: linears.Make(prefix + ".shared_expert.down_proj"),
	}
	if moe.Shared.GateProj == nil || moe.Shared.UpProj == nil || moe.Shared.DownProj == nil {
		return nil, fmt.Errorf("missing shared expert projection at %s", prefix)
	}
	return moe, nil
}

func loadExpertGlobalScale(tensors map[string]*mlx.Array, base string, experts int, mode string) (*mlx.Array, error) {
	scale, _ := model.ReadGlobalScale(tensors, base, base+".weight")
	if scale == nil {
		return nil, nil
	}
	if mode != "nvfp4" {
		return nil, fmt.Errorf("expert tensor %q has a global scale but uses mode=%q", base, mode)
	}
	if scale.Size() != 1 && scale.Size() != experts {
		return nil, fmt.Errorf("expert tensor %q has %d global scales for %d experts", base, scale.Size(), experts)
	}
	return model.PrepareGatherQMMGlobalScale(scale, experts), nil
}

// sharedExpert computes the shared expert's down projection and its gate
// logit on the caller's shape (here [B, L, hidden] and [B, L, 1]) for a short
// forward: the fused gate/up/SwiGLU launch with the gate folded in when the
// weights allow it, the stock dense MLP otherwise.
func (m *sparseMoE) sharedExpert(x *mlx.Array) (shared, sharedGate *mlx.Array) {
	if mid, logit := mxfp8SharedExpert(x, m.Shared.GateProj, m.Shared.UpProj, m.SharedGate); mid != nil {
		if logit == nil {
			logit = mxfp8Project(m.SharedGate, x)
		}
		return mxfp8Project(m.Shared.DownProj, mid), logit
	}
	return m.Shared.Forward(x), mxfp8Project(m.SharedGate, x)
}

func (m *sparseMoE) Forward(x *mlx.Array, cfg *Config) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	topK := cfg.NumExpertsPerTok

	logits := m.Gate.Forward(x)
	indices, scores := qwen3_5.RouteSoftmaxTopK(logits, int(topK))
	if indices != nil {
		// The fused path reads the rows flat; only the wider fallbacks below
		// want [B, L, topK].
		indices, scores = indices.Reshape(int(B), int(L), int(topK)), scores.Reshape(int(B), int(L), int(topK))
	} else {
		probs := mlx.SoftmaxAxis(logits, -1, true)
		indices = mlx.Argpartition(mlx.Neg(probs), int(topK)-1, -1)
		indices = indices.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, int(topK)))
		scores = mlx.TakeAlongAxis(probs, indices, -1)
		scores = mlx.Div(scores, mlx.Sum(scores, -1, true))
	}

	if B*L < 64 {
		shared, sharedGate := m.sharedExpert(x)
		if out := m.fusedExperts(x, indices, scores, shared, sharedGate, int(topK)); out != nil {
			return out
		}
	}
	xFlat := mlx.Reshape(x, B*L, 1, 1, cfg.HiddenSize)
	indexFlat := mlx.Reshape(indices, B*L, topK)
	doSort := B*L >= 64
	var slots *mlx.Array
	if doSort {
		// The counting scatter orders the routes expert-major without the
		// sort pair; the GEMMs only need each expert's rows contiguous.
		if xSorted, idsSorted, s := qwen3_5.MoERouteScatter(mlx.Reshape(x, B*L, cfg.HiddenSize),
			mlx.Reshape(indices, B*L, topK), int(topK), int(cfg.NumExperts)); s != nil {
			xFlat = mlx.Reshape(xSorted, B*L*topK, 1, 1, cfg.HiddenSize)
			indexFlat = idsSorted
			slots = s
		} else {
			all := mlx.Flatten(indexFlat)
			order := mlx.Argsort(all, 0)
			slots = mlx.Argsort(order, 0)
			xFlat = mlx.ExpandDims(mlx.Take(mlx.Squeeze(xFlat, 1), mlx.FloorDivideScalar(order, topK), 0), 1)
			indexFlat = mlx.Reshape(mlx.Take(all, order, 0), B*L*topK, 1)
		}
	}

	gateUp := m.GateUp.Forward(xFlat, indexFlat, doSort)
	mid := gateUp.Dim(-1) / 2
	gate := gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, mid))
	up := gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(mid, mlx.End))
	hidden := mlx.SwiGLU(gate, up)
	down := m.Down.Forward(hidden, indexFlat, doSort)
	shared, sharedGate := m.sharedExpert(x)
	if doSort {
		// The routed GEMM's outputs sit in the expert-sorted order; the
		// combine gathers each row's routes through the inverse itself,
		// saving the whole separate permutation pass over them.
		downFlat := mlx.Squeeze(mlx.Squeeze(down, 2), 1)
		if out := qwen3_5.MoECombineSorted(downFlat, slots, mlx.Reshape(scores, B*L, topK),
			mlx.Reshape(shared, B*L, cfg.HiddenSize), mlx.Reshape(sharedGate, B*L, 1), int(topK)); out != nil {
			return mlx.Reshape(out, B, L, cfg.HiddenSize)
		}
		down = mlx.Reshape(mlx.Take(downFlat, slots, 0), B*L, topK, cfg.HiddenSize)
	} else {
		down = mlx.Squeeze(down, 2)
	}
	if out := qwen3_5.MoECombine(mlx.Reshape(down, B*L, topK, cfg.HiddenSize), mlx.Reshape(scores, B*L, topK),
		mlx.Reshape(shared, B*L, cfg.HiddenSize), mlx.Reshape(sharedGate, B*L, 1)); out != nil {
		return mlx.Reshape(out, B, L, cfg.HiddenSize)
	}
	differentiated := mlx.Reshape(down, B, L, topK, cfg.HiddenSize)
	out := mlx.Sum(mlx.Mul(differentiated, mlx.ExpandDims(scores, -1)), 2, false)
	return mlx.Add(out, mlx.Mul(shared, mlx.Sigmoid(sharedGate)))
}

// fusedExperts runs the routed experts of a short forward through the two
// Metal kernels, which read every selected expert once and finish the
// SwiGLU, the weighted route sum and the gated shared expert in their
// epilogues. It returns nil when the kernels cannot take the inputs.
func (m *sparseMoE) fusedExperts(x, indices, scores, shared, sharedGate *mlx.Array, topK int) *mlx.Array {
	hidden := qwen3_5.MoEGateUpSwiGLU(x, m.GateUp.Weight, m.GateUp.Scales, m.GateUp.GlobalScale, indices, topK)
	if hidden == nil {
		return nil
	}
	return qwen3_5.MoEDownCombine(hidden, m.Down.Weight, m.Down.Scales,
		m.Down.GlobalScale, indices, scores, shared, sharedGate, topK)
}
