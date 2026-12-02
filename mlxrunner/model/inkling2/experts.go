package inkling2

import (
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Inkling's SGLang reference sets the outer scale to the row maximum magnitude
// divided by 1536. Each block uses the 4- or 6-range scale with the smaller L1 error.
const nvfp4ActivationDenominator = 1536

type expertBank struct {
	Weight      *mlx.Array
	BlockScales *mlx.Array
	Maxima      *mlx.Array
	Denominator *mlx.Array
}

// project multiplies x by the selected experts without the Metal epilogues.
func (e expertBank) project(x, indices *mlx.Array) *mlx.Array {
	if e.BlockScales == nil {
		return mlx.GatherMM(x, e.Weight.Transpose(0, 2, 1), nil, indices, false)
	}
	if e.Maxima == nil {
		return e.gather(mxfp8ExpertInput(x), indices, false).AsType(x.DType())
	}
	values, activationMax := mlx.QuantizeNVFP4Activation4Over6(x, nvfp4ActivationDenominator)
	outerScale := nvfp4OuterScale(activationMax, e.Maxima, e.Denominator, indices)
	return mlx.Mul(e.gather(values, indices, false), outerScale).AsType(x.DType())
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
	indices, weights := routeFused(e, x)
	if indices == nil {
		indices, weights = routeExperts(e.routerLogits(x), e.Bias, e.topK, e.routeScale)
	}
	// The Metal grouped gather reuses each expert when there are at least
	// four routes per expert on average. Short verification batches keep
	// their original route order and may share a vector or matrix tile.
	grouped := e.GateUp.BlockScales != nil && e.Down.BlockScales != nil &&
		tokens >= 64 && batch*tokens*e.topK/e.Router.Dim(0) >= 4 && mlx.MetalIsAvailable()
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
	if out := e.combineQuantized(flat, indices, weights, batch, grouped); out != nil {
		return out
	}
	weighted := e.gateUpInput(flat, indices, weights)
	down := e.Down.project(weighted, indices).Squeeze(2).AsType(mlx.DTypeFloat32)
	return mlx.Sum(down, 1, false).AsType(flat.DType())
}

// combineQuantized runs NVFP4 or MXFP8 experts with fused Metal epilogues:
// the gate/up scaling, SwiGLU and down quantization, then the down scaling
// and the sum over routes. It returns nil where those kernels cannot run.
func (e routedExperts) combineQuantized(flat, indices, weights *mlx.Array, batch int, grouped bool) *mlx.Array {
	if !mlx.MetalIsAvailable() || e.GateUp.BlockScales == nil || e.Down.BlockScales == nil ||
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

// routeFused routes a short forward with the fused router and top-k
// launch, or returns nils.
func routeFused(e routedExperts, x *mlx.Array) (indices, weights *mlx.Array) {
	batch, tokens, width := x.Dim(0), x.Dim(1), x.Dim(2)
	if tokens > shortTargetRows || batch*tokens > shortTargetRows {
		return nil, nil
	}
	return routerTopKFused(x.Reshape(batch*tokens, width), e.Router, e.Bias, e.topK, e.routeScale)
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
	indices, weights := routeFused(e, x)
	if indices == nil {
		indices, weights = routeExperts(e.routerLogits(x), e.Bias, e.topK, e.routeScale)
	}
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

func (e routedExperts) gateUpInput(flat, indices, scores *mlx.Array) *mlx.Array {
	paired := e.GateUp.project(flat.ExpandDims(1).ExpandDims(1), indices).AsType(mlx.DTypeFloat32)
	gate, up := splitGateUp(paired)
	return weightedSwiGLU(gate, up, scores, e.gateCap, e.upCap, flat.DType())
}

func splitGateUp(paired *mlx.Array) (gate, up *mlx.Array) {
	end := paired.Dim(-1)
	return paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, end, 2)),
		paired.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(1, end, 2))
}

// Routing weights apply before the down projection and its quantizer.
func weightedSwiGLU(gate, up, scores *mlx.Array, gateCap, upCap float32, dtype mlx.DType) *mlx.Array {
	activated := mlx.Mul(mlx.Mul(softcap(gate, gateCap), gate.Sigmoid()), softcap(up, upCap))
	return mlx.Mul(activated, scores.ExpandDims(-1).ExpandDims(-1)).AsType(dtype)
}

func softcap(x *mlx.Array, cap float32) *mlx.Array {
	if cap <= 0 {
		return x
	}
	return mlx.MulScalar(mlx.DivScalar(x, cap).Tanh(), cap)
}
