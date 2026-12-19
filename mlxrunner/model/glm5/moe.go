package glm5

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type mlp struct {
	Gate, Up, Down nn.LinearLayer
	limit          float32
}

func loadMLP(w *weights, path string, limit float32) *mlp {
	return &mlp{Gate: w.linear(path + ".gate_proj"), Up: w.linear(path + ".up_proj"), Down: w.linear(path + ".down_proj"), limit: limit}
}

func (m *mlp) forward(x *mlx.Array) *mlx.Array {
	return m.Down.Forward(swiglu(m.Gate.Forward(x), m.Up.Forward(x), m.limit))
}

func swiglu(gate, up *mlx.Array, limit float32) *mlx.Array {
	if limit > 0 {
		gate = mlx.Minimum(gate, mlx.FromValue(limit).AsType(gate.DType()))
		bound := mlx.FromValue(limit).AsType(up.DType())
		up = mlx.Clip(up, mlx.Neg(bound), bound)
	}
	// The checkpoint evaluates SiLU in FP32, then rounds before multiplying.
	activated := mlx.SiLU(gate.AsType(mlx.DTypeFloat32)).AsType(gate.DType())
	return activated.Multiply(up)
}

type expertWeights struct {
	Weight, Scales, QBias, Global *mlx.Array
	group, bits                   int
	mode                          string
}

func loadExperts(w *weights, path string, count, group, bits int, mode string, quant map[string]*model.TensorQuantInfo) expertWeights {
	name := path + ".weight"
	a := w.tensor(name)
	if a == nil {
		return expertWeights{}
	}
	if (a.NumDims() != 3 || a.Dim(0) != count) && w.err == nil {
		w.err = fmt.Errorf("GLM tensor %s has shape %v, expected %d stacked experts", name, a.Dims(), count)
		return expertWeights{}
	}
	scales := w.tensors[name+"_scale"]
	if scales == nil {
		return expertWeights{Weight: model.TransposeExpertWeightForGatherMM(a)}
	}
	group, bits, mode = model.ResolveLinearQuantParams(group, bits, mode, quant, name, a, scales)
	if !model.SupportsGatherQMM(mode, bits) && w.err == nil {
		w.err = fmt.Errorf("unsupported GLM expert quantization %s/%d for %s", mode, bits, name)
	}
	global, _ := model.ReadGlobalScale(w.tensors, name)
	return expertWeights{
		Weight: a, Scales: scales, QBias: w.tensors[name+"_qbias"], Global: model.PrepareGatherQMMGlobalScale(global, count),
		group: group, bits: bits, mode: mode,
	}
}

func (e expertWeights) gather(x, indices *mlx.Array, sorted bool) *mlx.Array {
	if e.Scales == nil {
		return mlx.GatherMM(x, e.Weight, nil, indices, sorted)
	}
	return mlx.GatherQMM(x, e.Weight, e.Scales, e.QBias, nil, indices, true, e.group, e.bits, e.mode, e.Global, sorted)
}

type moe struct {
	Router, Bias   *mlx.Array
	Gate, Up, Down expertWeights
	Shared         *mlp
	limit, scale   float32
	topK           int
	normalize      bool
}

func loadMoE(w *weights, path string, cfg *textConfig, group, bits int, mode string, quant map[string]*model.TensorQuantInfo) *moe {
	m := &moe{Bias: w.tensor(path + ".gate.e_score_correction_bias"), topK: cfg.ExpertsPerToken, normalize: cfg.NormalizeRoutes, scale: cfg.RouteScale, limit: cfg.SwigluLimit}
	if router := w.tensor(path + ".gate.weight"); router != nil {
		if (router.NumDims() != 2 || router.Dim(0) != cfg.Experts || router.Dim(1) != cfg.HiddenSize || m.Bias == nil || m.Bias.Size() != cfg.Experts || w.tensors[path+".gate.weight_scale"] != nil) && w.err == nil {
			w.err = fmt.Errorf("invalid or quantized GLM routing weights for %s", path)
		}
		m.Router = router.AsType(mlx.DTypeFloat32).Transpose(1, 0)
	}
	m.Gate = loadExperts(w, path+".experts.gate_proj", cfg.Experts, group, bits, mode, quant)
	m.Up = loadExperts(w, path+".experts.up_proj", cfg.Experts, group, bits, mode, quant)
	m.Down = loadExperts(w, path+".experts.down_proj", cfg.Experts, group, bits, mode, quant)
	m.Shared = loadMLP(w, path+".shared_experts", cfg.SwigluLimit)
	return m
}

func (m *moe) forward(x *mlx.Array) *mlx.Array {
	b, l, d := x.Dim(0), x.Dim(1), x.Dim(2)
	tokens := b * l
	flat := x.Reshape(tokens, d)
	logits := flat.AsType(mlx.DTypeFloat32).Matmul(m.Router)
	scores, negChoice := mlx.SigmoidRouter(logits, m.Bias.AsType(mlx.DTypeFloat32))
	indices := mlx.Argpartition(negChoice, m.topK-1, -1).Slice(mlx.Slice(), mlx.Slice(0, m.topK))
	routes := mlx.TakeAlongAxis(scores, indices, -1)
	if m.normalize {
		routes = mlx.Div(routes, mlx.AddScalar(routes.SumAxis(-1, true), 1e-20))
	}
	routes = mlx.MulScalar(routes, m.scale)

	input := flat.Reshape(tokens, 1, 1, d)
	gatherIndices := indices
	sorted := tokens >= 64
	var inverse *mlx.Array
	if sorted {
		flatIndices := mlx.Flatten(indices)
		order := mlx.Argsort(flatIndices, 0)
		inverse = mlx.Argsort(order, 0)
		input = mlx.Take(flat, mlx.FloorDivideScalar(order, int32(m.topK)), 0).Reshape(tokens*m.topK, 1, 1, d)
		gatherIndices = mlx.Take(flatIndices, order, 0).Reshape(tokens*m.topK, 1)
	}
	gate := m.Gate.gather(input, gatherIndices, sorted)
	up := m.Up.gather(input, gatherIndices, sorted)
	out := m.Down.gather(swiglu(gate, up, m.limit), gatherIndices, sorted)
	if sorted {
		out = mlx.Take(out.Reshape(tokens*m.topK, d), inverse, 0)
	}
	mixed := mixExperts(out.Reshape(tokens, m.topK, d), routes, indices, x.DType()).Reshape(b, l, d)
	return mixed.Add(m.Shared.forward(x))
}

func mixExperts(out, routes, indices *mlx.Array, dtype mlx.DType) *mlx.Array {
	// The reference visits the selected experts in ascending ID order and
	// rounds their weighted contributions and the running sum to this dtype.
	weighted := mlx.Mul(out.AsType(mlx.DTypeFloat32), mlx.ExpandDims(routes, -1)).AsType(dtype)
	order := mlx.ExpandDims(mlx.Argsort(indices, 1), -1)
	ordered := mlx.TakeAlongAxis(weighted, order, 1)
	tokens, width := out.Dim(0), out.Dim(2)
	mixed := mlx.Zeros(dtype, tokens, width)
	for i := range out.Dim(1) {
		contribution := ordered.Slice(mlx.Slice(), mlx.Slice(i, i+1), mlx.Slice()).Reshape(tokens, width)
		mixed = mixed.Add(contribution)
	}
	return mixed
}
