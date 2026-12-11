package inkling2

import (
	"log/slog"
	"math"
	"slices"
	"sync"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Inkling's SGLang reference sets the outer scale to the row maximum magnitude
// divided by 1536. Each block uses the 4- or 6-range scale with the smaller L1 error.
const nvfp4ActivationDenominator = 1536

var (
	cudaGraphFallbacks            = sync.OnceValue(mlx.CUDAIsAvailable)
	logCUDASingleRowPackedExperts [shortTargetRows + 1]sync.Once
	logCUDAPackedVerification     sync.Once
)

type expertBank struct {
	Weight      *mlx.Array
	BlockScales *mlx.Array
	Maxima      *mlx.Array
	Denominator *mlx.Array
}

// inputRows gathers the gate/up activations after quantization, so each
// token's activation is quantized once even when several experts use it.
func (e expertBank) project(x, indices, inputRows *mlx.Array, grouped bool) *mlx.Array {
	if e.BlockScales == nil {
		return mlx.GatherMM(x, e.Weight.Transpose(0, 2, 1), nil, indices, false)
	}
	if e.Maxima == nil {
		values := mxfp8ExpertInput(x)
		if inputRows != nil {
			values = mlx.Take(values, inputRows, 0)
		}
		// Grouped routes use BF16 tiles. Each reconstructed E4M3 value times
		// its power-of-two block scale fits exactly in BF16, so this only
		// changes the accumulation order; on CUDA it selects the CUTLASS
		// tensor-core gather (qmm_sm80) instead of the SIMT fallback.
		if grouped {
			values = values.AsType(mlx.DTypeBFloat16)
		} else if !cudaGraphFallbacks() {
			return e.gather(values, indices, false).AsType(x.DType())
		}
		result := mlx.GatherQMM(values, e.Weight, e.BlockScales, nil, nil, indices, true, 32, 8, "mxfp8", nil, grouped)
		return result.AsType(x.DType())
	}
	result, activationMax := e.nvfp4Inner(x, indices, inputRows, grouped)
	outerScale := nvfp4OuterScale(activationMax, e.Maxima, e.Denominator, indices)
	return mlx.Mul(result, outerScale).AsType(x.DType())
}

func (e expertBank) nvfp4Inner(x, indices, inputRows *mlx.Array, grouped bool) (*mlx.Array, *mlx.Array) {
	values, activationMax := mlx.QuantizeNVFP4Activation4Over6(x, nvfp4ActivationDenominator)
	if inputRows != nil {
		values = mlx.Take(values, inputRows, 0)
		activationMax = mlx.Take(activationMax, inputRows, 0)
	}
	if !grouped && inputRows == nil {
		// On Metal, short rows that share experts can reuse weight reads.
		if result := shortGatherQMM(values, e.Weight, e.BlockScales, indices, "nvfp4"); result != nil {
			return result, activationMax
		}
	}
	matmulValues := values
	if grouped && mlx.CUDAIsAvailable() {
		// The CUDA tensor-core gather requires a BF16 activation. Each
		// reconstructed E2M1 value times its E4M3 block scale fits exactly
		// in BF16, so this only changes the accumulation order.
		matmulValues = values.AsType(mlx.DTypeBFloat16)
	}
	result := mlx.GatherQMM(matmulValues, e.Weight, e.BlockScales, nil, nil, indices, true, 16, 4, "nvfp4", nil, grouped)
	return result, activationMax
}

// gather multiplies quantized activations by the selected experts.
func (e expertBank) gather(values, indices *mlx.Array, sorted bool) *mlx.Array {
	mode, group, bits := "mxfp8", 32, 8
	if e.Maxima != nil {
		mode, group, bits = "nvfp4", 16, 4
	}
	// Rows of a short forward often share experts; read each one once.
	if !sorted {
		if out := shortGatherQMM(values, e.Weight, e.BlockScales, indices, mode); out != nil {
			return out
		}
	}
	return mlx.GatherQMM(values, e.Weight, e.BlockScales, nil, nil, indices, true, group, bits, mode, nil, sorted)
}

func nvfp4OuterScale(activationMax, expertMaxima, denominator, indices *mlx.Array) *mlx.Array {
	weightMax := mlx.Take(expertMaxima, indices, 0).ExpandDims(-1).ExpandDims(-1)
	return mlx.Div(mlx.Mul(activationMax, weightMax), mlx.MulScalar(denominator, nvfp4ActivationDenominator))
}

func mxfp8ExpertInput(x *mlx.Array) *mlx.Array {
	shape := x.Dims()
	width := shape[len(shape)-1]
	blocks := x.AsType(mlx.DTypeFloat32).Reshape(-1, width/32, 32)
	rawScale := mlx.MulScalar(blocks.Abs().MaxAxis(-1, true), 1.0/448)
	// MX scales are powers of two. Round the exponent up when the
	// FP32 significand has a fractional part.
	bits := rawScale.View(mlx.DTypeInt32)
	exponent := bits.RightShift(mlx.FromValue(23))
	fraction := bits.BitwiseAnd(mlx.FromValue((1 << 23) - 1))
	exponent = exponent.Add(fraction.Greater(mlx.FromValue(0)).AsType(mlx.DTypeInt32))
	exponent = mlx.Minimum(exponent, mlx.FromValue(254))
	minimum := mlx.FromValue(float32(0x1p-127))
	exponent = mlx.Where(rawScale.Greater(minimum), exponent, mlx.FromValue(0))
	encoded := exponent.Multiply(mlx.FromValue(1 << 23)).View(mlx.DTypeFloat32)
	scale := mlx.Maximum(encoded, minimum)
	inverse := mlx.Where(exponent.Equal(mlx.FromValue(0)), mlx.FromValue(float32(0x1p127)), mlx.Div(mlx.FromValue(float32(1)), scale))
	scaled := mlx.Clip(mlx.Mul(blocks, inverse), mlx.FromValue(float32(-448)), mlx.FromValue(float32(448)))
	return mlx.Mul(mlx.FromFP8(mlx.ToFP8(scaled), mlx.DTypeFloat32), scale).Reshape(shape...)
}

func routeExperts(logits, bias *mlx.Array, topK int, scale float32) (indices, weights *mlx.Array) {
	if indices, weights := routeSigmoidTopK(logits, bias, topK, scale); indices != nil {
		return indices, weights
	}
	selection := logits.Sigmoid()
	if bias != nil {
		selection = selection.Add(bias)
	}
	indices = mlx.Argpartition(mlx.Neg(selection), topK-1, -1).Slice(mlx.Slice(), mlx.Slice(0, topK))
	chosen := logits.TakeAlongAxis(indices, -1)
	logWeights := mlx.Neg(mlx.Softplus(mlx.Neg(chosen)))
	return indices, mlx.MulScalar(mlx.SoftmaxAxis(logWeights, -1, true), scale)
}

type routedExperts struct {
	Router     *mlx.Array
	Bias       *mlx.Array
	GateUp     expertBank
	Down       expertBank
	topK       int
	routeScale float32
	gateCap    float32
	upCap      float32
}

func (e routedExperts) forward(x *mlx.Array) *mlx.Array {
	batch, tokens, width := x.Dim(0), x.Dim(1), x.Dim(2)
	flat := x.Reshape(batch*tokens, width)
	indices, weights := routeExperts(e.routerLogits(x), e.Bias, e.topK, e.routeScale)
	// Sort long blocks for grouped gather when there are at least four
	// routes per expert on average. Short blocks keep original route order.
	routes := batch * tokens * e.topK / e.Router.Dim(0)
	grouped := e.GateUp.BlockScales != nil && e.Down.BlockScales != nil &&
		tokens >= 64 && routes >= 4 && (mlx.MetalIsAvailable() || (mlx.CUDAIsAvailable() && mlx.KernelArchitecture() != "sm_120"))
	return e.combine(flat, indices, weights, batch, grouped).Reshape(batch, tokens, width)
}

// routerLogits returns FP32 router scores, [batch*tokens, experts]. Short
// products read BF16 rows directly and accumulate in FP32. Without them, short
// blocks stay 3-D so projectTarget pads decode and draft verification to one
// matrix shape.
func (e routedExperts) routerLogits(x *mlx.Array) *mlx.Array {
	batch, tokens, width := x.Dim(0), x.Dim(1), x.Dim(2)
	router := nn.Linear{Weight: e.Router}
	input := x
	if tokens > shortTargetRows {
		input = x.Reshape(batch*tokens, width).AsType(mlx.DTypeFloat32)
		return router.Forward(input).Reshape(batch*tokens, e.Router.Dim(0))
	} else if !mlx.MetalIsAvailable() {
		input = x.AsType(mlx.DTypeFloat32)
	}
	return projectTarget(&router, input).Reshape(batch*tokens, e.Router.Dim(0))
}

// combine evaluates the selected experts and sums them for each token.
// Grouped routes are sorted by expert for the Metal path.
func (e routedExperts) combine(flat, indices, weights *mlx.Array, batch int, grouped bool) *mlx.Array {
	if !grouped {
		if out := e.combineSharedMXFP8Q1(flat, indices, weights, batch); out != nil {
			return out
		}
	}
	if mlx.KernelArchitecture() == "sm_121" {
		if out := e.combinePackedNVFP4(flat, indices, weights, batch, grouped); out != nil {
			return out
		}
	}
	if out := e.combineQuantized(flat, indices, weights, batch, grouped); out != nil {
		return out
	}
	grouped = grouped && cudaGraphFallbacks()
	rows, width := flat.Dim(0), flat.Dim(1)
	var inputRows, inverse *mlx.Array
	if grouped {
		flatIndices := indices.Reshape(-1)
		order := mlx.Argsort(flatIndices, 0)
		inverse = mlx.Argsort(order, 0)
		inputRows = mlx.FloorDivideScalar(order, int32(e.topK))
		indices = mlx.Take(flatIndices, order, 0).Reshape(-1, 1)
		weights = mlx.Take(weights.Reshape(-1), order, 0).Reshape(-1, 1)
	}
	weighted := e.gateUpInput(flat, indices, inputRows, weights, grouped)
	down := e.Down.project(weighted, indices, nil, grouped).Squeeze(2).AsType(mlx.DTypeFloat32)
	if grouped {
		down = mlx.Take(down.Reshape(-1, width), inverse, 0).Reshape(rows, e.topK, width)
	}
	result := mlx.Sum(down, 1, false).AsType(flat.DType())
	return result
}

// combinePackedNVFP4 selects the Blackwell packed products for short decode
// and the grouped prefill shapes that can reuse expert weights.
func (e routedExperts) combinePackedNVFP4(flat, indices, weights *mlx.Array, batch int, grouped bool) *mlx.Array {
	if flat.DType() != mlx.DTypeBFloat16 || flat.Dim(1) != 2304 || e.topK != 8 ||
		e.GateUp.BlockScales == nil || e.Down.BlockScales == nil ||
		e.GateUp.Maxima == nil || e.Down.Maxima == nil || !packedExpertCUDAAvailable() {
		return nil
	}
	rows := flat.Dim(0)
	if !grouped && rows == batch {
		return e.packedExpertDecode(flat, indices, weights)
	}
	// The narrow kernel addresses flattened token rows in original route order.
	// One request's short, ungrouped block has the same operand layout.
	if !grouped && batch == 1 && rows >= 2 && rows <= shortTargetRows &&
		mlx.KernelArchitecture() == "sm_121" && !mlx.MetalIsAvailable() &&
		indices.DType() == mlx.DTypeUint32 && weights.DType() == mlx.DTypeFloat32 &&
		slices.Equal(indices.Dims(), []int{rows, e.topK}) && slices.Equal(weights.Dims(), []int{rows, e.topK}) {
		if out := e.packedExpertDecode(flat, indices, weights); out != nil {
			logCUDASingleRowPackedExperts[rows].Do(func() {
				slog.Info("Inkling CUDA single-row packed experts selected", "queries", rows, "routes", indices.Size())
			})
			return out
		}
	}
	// Short verification uses the ungrouped gather's FP32 products. Sorting
	// these routes lets the packed kernel share weight loads across requests.
	if !grouped && batch > 1 && rows > batch && rows >= 16 && rows <= 64 &&
		rows%batch == 0 && rows/batch <= shortTargetRows &&
		indices.DType() == mlx.DTypeUint32 && weights.DType() == mlx.DTypeFloat32 &&
		slices.Equal(indices.Dims(), []int{rows, e.topK}) && slices.Equal(weights.Dims(), []int{rows, e.topK}) {
		if out := e.packedExpertSorted(flat, indices, weights, mlx.DTypeFloat32); out != nil {
			logCUDAPackedVerification.Do(func() {
				slog.Debug("Inkling CUDA packed verification experts selected", "requests", batch, "queries", rows/batch)
			})
			return out
		}
	}
	packedBody := batch == 1 && rows >= 64 && rows < 2048
	if grouped && (rows == 2048 || packedBody) {
		if out := e.packedExpertPrefill(flat, indices, weights); out != nil {
			if packedBody {
				slog.Debug("Inkling CUDA packed body prefill", "queries", rows)
			}
			return out
		}
	}
	return nil
}

// combineQuantized implements the ordinary NVFP4 or MXFP8 gather with fused
// epilogues where available. It returns nil when it cannot run.
func (e routedExperts) combineQuantized(flat, indices, weights *mlx.Array, batch int, grouped bool) *mlx.Array {
	if (!mlx.MetalIsAvailable() && !mlx.CUDAIsAvailable()) || e.GateUp.BlockScales == nil || e.Down.BlockScales == nil ||
		(e.GateUp.Maxima == nil) != (e.Down.Maxima == nil) || flat.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	nvfp4 := e.GateUp.Maxima != nil
	rows, width := flat.Dim(0), flat.Dim(1)
	routes := rows * e.topK
	// Grouped products use BF16 tiles. Quantized activations are exact in BF16.
	dtype := mlx.DTypeFloat32
	if grouped {
		dtype = groupedDType()
	}
	x := flat.ExpandDims(1).ExpandDims(1)
	var values, xmax *mlx.Array
	if nvfp4 {
		values, xmax = mlx.QuantizeNVFP4Activation4Over6(x, nvfp4ActivationDenominator)
		values = values.AsType(dtype)
	} else if values = mlx.MXFP8Quantize(x, dtype); values == nil {
		return nil
	}
	xmaxStride := e.topK
	var inverse *mlx.Array
	if grouped {
		flatIndices := indices.Reshape(-1)
		order := mlx.Argsort(flatIndices, 0)
		inverse = mlx.Argsort(order, 0)
		inputRows := mlx.FloorDivideScalar(order, int32(e.topK))
		indices = mlx.Take(flatIndices, order, 0).Reshape(-1, 1)
		weights = mlx.Take(weights.Reshape(-1), order, 0)
		values = mlx.Take(values, inputRows, 0)
		if nvfp4 {
			xmax = mlx.Take(xmax, inputRows, 0)
		}
		xmaxStride = 1
	}
	// The grouped NVFP4 kernel (M2-class prefill) shares one tile table between
	// the gate/up and down products.
	var tiles *mlx.Array
	if grouped && nvfp4 && groupedKernel() {
		tiles = groupedTiles(indices, e.GateUp.Weight.Dim(0))
	}
	product := func(bank expertBank, v *mlx.Array) *mlx.Array {
		if tiles != nil {
			if out := groupedGEMM(v.Reshape(routes, -1), bank.Weight, bank.BlockScales, tiles, dtype); out != nil {
				return out
			}
		}
		return bank.gather(v, indices, grouped)
	}
	var plan *nvfp4ExpertPlan
	var down, downMax *mlx.Array
	if nvfp4 && !grouped {
		if batch >= 4 && rows <= batch*shortTargetRows {
			plan = newNVFP4ExpertPlan(indices)
		}
		// The short gate/up gather finishes the SwiGLU in its epilogue, so
		// only the down quantizer remains.
		activated := plan.GateUp(values, e.GateUp.Weight, e.GateUp.BlockScales, xmax, e.GateUp.Maxima,
			e.GateUp.Denominator, weights, e.gateCap, e.upCap, nvfp4ActivationDenominator)
		if activated == nil {
			activated = shortGatherNVFP4SwiGLU(values, e.GateUp.Weight, e.GateUp.BlockScales, indices, xmax,
				e.GateUp.Maxima, e.GateUp.Denominator, weights, xmaxStride, e.gateCap, e.upCap,
				nvfp4ActivationDenominator)
		}
		if activated != nil {
			down, downMax = mlx.QuantizeNVFP4Activation4Over6(activated, nvfp4ActivationDenominator)
		}
	}
	if down == nil {
		inner := product(e.GateUp, values).Reshape(routes, -1)
		if nvfp4 {
			down, downMax = nvfp4SwiGLUQuantize(inner, xmax, e.GateUp.Maxima, e.GateUp.Denominator,
				indices, weights, xmaxStride, e.gateCap, e.upCap, nvfp4ActivationDenominator, dtype)
		} else {
			down = mxfp8SwiGLUQuantize(inner, weights, e.gateCap, e.upCap, dtype)
		}
		if down == nil {
			return nil
		}
	}
	if grouped {
		down = down.Reshape(routes, 1, 1, -1)
	} else {
		down = down.Reshape(rows, e.topK, 1, -1)
	}
	dots := plan.Down(down, e.Down.Weight, e.Down.BlockScales)
	if dots == nil {
		dots = product(e.Down, down)
	}
	return expertSum(dots.Reshape(routes, width), downMax, e.Down.Maxima, e.Down.Denominator,
		indices, inverse, e.topK, nvfp4ActivationDenominator)
}

// expertTail is routedExperts.forward followed by conv.forwardAdd, with the
// down products, expert sum and convolution in one launch. It returns nil
// where that launch cannot run, before building anything.
func (e routedExperts) expertTail(x, residual *mlx.Array, dtype mlx.DType, conv shortConv, b *batch.Batch, layerCache cache.Layer) *mlx.Array {
	batchSize, tokens, width := x.Dim(0), x.Dim(1), x.Dim(2)
	recurrent, ok := layerCache.(cache.Recurrent)
	if !ok || batchSize != 1 || tokens > 8 || e.GateUp.Maxima == nil || e.Down.Maxima == nil ||
		x.DType() != mlx.DTypeBFloat16 || !mlx.MetalIsAvailable() ||
		slices.ContainsFunc(b.SeqQueryLens, func(n int32) bool { return int(n) != tokens }) {
		return nil
	}
	rows := batchSize * tokens
	flat := x.Reshape(rows, width)
	indices, weights := routeExperts(e.routerLogits(x), e.Bias, e.topK, e.routeScale)
	values, xmax := mlx.QuantizeNVFP4Activation4Over6(flat.ExpandDims(1).ExpandDims(1), nvfp4ActivationDenominator)
	values = values.AsType(mlx.DTypeFloat32)
	activated := shortGatherNVFP4SwiGLU(values, e.GateUp.Weight, e.GateUp.BlockScales, indices, xmax,
		e.GateUp.Maxima, e.GateUp.Denominator, weights, e.topK, e.gateCap, e.upCap, nvfp4ActivationDenominator)
	if activated == nil {
		return nil
	}
	down, downMax := mlx.QuantizeNVFP4Activation4Over6(activated, nvfp4ActivationDenominator)
	history := recurrent.Get(b, mlx.DTypeBFloat16)
	scale := float32(1 / math.Sqrt(float64(conv.Weight.Dim(0)+1)))
	// Stock down gather, then the expert sum and convolution in one launch.
	inner := e.Down.gather(down.Reshape(rows, e.topK, 1, -1), indices, false).Reshape(rows*e.topK, width)
	out, sum, next := expertSumConv(inner, downMax, e.Down.Maxima, e.Down.Denominator, indices,
		history.ConvState(), conv.Weight, residual, e.topK, nvfp4ActivationDenominator, scale, dtype)
	if out == nil {
		return nil
	}
	putConvStates(recurrent, b, history, sum, next)
	return out
}

func (e routedExperts) gateUpInput(flat, indices, inputRows, scores *mlx.Array, grouped bool) *mlx.Array {
	x := flat.ExpandDims(1).ExpandDims(1)
	paired := e.GateUp.project(x, indices, inputRows, grouped).AsType(mlx.DTypeFloat32)
	gate, up := splitGateUp(paired)
	weighted := weightedSwiGLU(gate, up, scores, e.gateCap, e.upCap, flat.DType())
	return weighted
}

func splitGateUp(paired *mlx.Array) (gate, up *mlx.Array) {
	end := paired.Dim(-1)
	return paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, end, 2)),
		paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(1, end, 2))
}

// Routing weights apply before the down projection and its quantizer.
func weightedSwiGLU(gate, up, scores *mlx.Array, gateCap, upCap float32, dtype mlx.DType) *mlx.Array {
	if !cudaGraphFallbacks() || gateCap <= 0 || upCap <= 0 {
		return weightedSwiGLUGraph(gate, up, scores, gateCap, upCap, dtype)
	}
	return compiledWeightedSwiGLU(gate, up, scores, mlx.FromValue(gateCap), mlx.FromValue(upCap))[0].AsType(dtype)
}

func weightedSwiGLUGraph(gate, up, scores *mlx.Array, gateCap, upCap float32, dtype mlx.DType) *mlx.Array {
	return weightGatedExperts(gate, softcap(gate, gateCap), softcap(up, upCap), scores).AsType(dtype)
}

// Pass the positive softcaps as tensors so loading another model does not
// create a separate compiled closure for its softcap values.
var compiledWeightedSwiGLU = mlx.Compile("InklingWeightedSwiGLU", func(in ...*mlx.Array) []*mlx.Array {
	gate, up, scores, gateCap, upCap := in[0], in[1], in[2], in[3], in[4]
	return []*mlx.Array{weightGatedExperts(gate,
		mlx.Mul(mlx.Div(gate, gateCap).Tanh(), gateCap),
		mlx.Mul(mlx.Div(up, upCap).Tanh(), upCap), scores)}
}, mlx.Shapeless())

func weightGatedExperts(gate, cappedGate, cappedUp, scores *mlx.Array) *mlx.Array {
	activated := mlx.Mul(mlx.Mul(cappedGate, gate.Sigmoid()), cappedUp)
	return mlx.Mul(activated, scores.ExpandDims(-1).ExpandDims(-1))
}

func softcap(x *mlx.Array, cap float32) *mlx.Array {
	if cap <= 0 {
		return x
	}
	return mlx.MulScalar(mlx.DivScalar(x, cap).Tanh(), cap)
}
