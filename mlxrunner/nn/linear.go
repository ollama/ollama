package nn

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

// LinearLayer is an interface for linear layers (both regular and quantized).
type LinearLayer interface {
	Forward(x *mlx.Array) *mlx.Array
	OutputDim() int32
}

// Linear applies an affine transformation: y = x @ W.T + b
type Linear struct {
	Weight *mlx.Array
	Bias   *mlx.Array
}

func NewLinear(weight *mlx.Array, bias *mlx.Array) *Linear {
	if bias != nil && bias.DType() != weight.DType() {
		bias = bias.AsType(weight.DType())
	}
	return &Linear{Weight: weight, Bias: bias}
}

func (l *Linear) Forward(x *mlx.Array) *mlx.Array {
	w := l.Weight.Transpose(1, 0)
	if l.Bias != nil {
		return l.Bias.Addmm(x, w, 1.0, 1.0)
	}
	return x.Matmul(w)
}

func (l *Linear) OutputDim() int32 {
	return int32(l.Weight.Dim(0))
}

// QuantizedLinear applies an affine transformation using quantized weights.
type QuantizedLinear struct {
	Weight        *mlx.Array // Quantized weight data
	Scales        *mlx.Array // Scale factors for dequantization
	QBiases       *mlx.Array // Quantization biases (nil for nvfp4)
	Bias          *mlx.Array // Layer bias [output_dims] or nil
	GlobalScale   *mlx.Array // Per-tensor or per-row global scale for double-scale nvfp4 (nil for standard)
	InputScale    *mlx.Array // Optional scalar activation amax in MLX representation
	W4A4UnitScale *mlx.Array // Derived unit weight scale for marked per-row linears; retained by mlx.Collect
	GroupSize     int
	Bits          int
	Mode          string

	w4a4Ready bool
}

// PrepareW4A4 caches the complete linear readiness decision after loading.
func (ql *QuantizedLinear) PrepareW4A4() {
	ql.prepareW4A4(ql.InputScale != nil && mlx.QQMMAccelerated())
}

func (ql *QuantizedLinear) prepareW4A4(active bool) {
	ql.w4a4Ready = false
	ql.W4A4UnitScale = nil
	if !active || ql.InputScale == nil || ql.InputScale.Size() != 1 || ql.Mode != "nvfp4" || ql.QBiases != nil ||
		ql.Weight == nil || ql.Weight.NumDims() != 2 || ql.Bits != 4 {
		return
	}
	// A layer that was never calibrated can still ship a placeholder scale; quantizing
	// against a zero or non-finite amax would poison every activation it touches.
	if ql.InputScale.DType() != mlx.DTypeFloat32 {
		return
	}
	if amax := ql.InputScale.Float(); !(amax > 0) || math.IsInf(float64(amax), 0) {
		return
	}
	if ql.GlobalScale == nil || ql.GlobalScale.Size() != 1 &&
		(ql.GlobalScale.NumDims() != 1 || ql.GlobalScale.Dim(0) != ql.Weight.Dim(0)) {
		return
	}
	k := ql.Weight.Dim(1) * 32 / ql.Bits
	// VEC16 scales use four-column tiles, while data stays unpadded.
	kAligned := k%64 == 0
	// cuBLASLt's block-scaled FP4 heuristic returns NOT_SUPPORTED for N not a
	// multiple of 8 (the packed 8-value FP4 word; probed on cc=12). cc 10/11
	// are untested. A 128-row multiple is not required.
	nAligned := ql.Weight.Dim(0)%8 == 0
	if !kAligned || !nAligned {
		return
	}
	ql.w4a4Ready = true
	if ql.GlobalScale.Size() > 1 {
		ql.W4A4UnitScale = mlx.FromValue(float32(mlx.Nvfp4MaxProduct))
	}
}

func NewQuantizedLinear(weight *mlx.Array, bias *mlx.Array, groupSize, bits int, mode string) *QuantizedLinear {
	qw, scales, qbiases := mlx.Quantize(weight, groupSize, bits, mode)
	if qbiases != nil {
		mlx.Eval(qw, scales, qbiases)
	} else {
		mlx.Eval(qw, scales)
	}
	if bias != nil && bias.DType() != weight.DType() {
		bias = bias.AsType(weight.DType())
	}
	linear := &QuantizedLinear{
		Weight:    qw,
		Scales:    scales,
		QBiases:   qbiases,
		Bias:      bias,
		GroupSize: groupSize,
		Bits:      bits,
		Mode:      mode,
	}
	linear.PrepareW4A4()
	return linear
}

func (ql *QuantizedLinear) Forward(x *mlx.Array) *mlx.Array {
	out, _ := ql.matmul(x, ql.GlobalScale)
	if ql.Bias != nil {
		bias := ql.Bias
		if bias.DType() != out.DType() {
			bias = bias.AsType(out.DType())
		}
		out = out.Add(bias)
	}
	return out
}

func (ql *QuantizedLinear) matmul(x, globalScale *mlx.Array) (out *mlx.Array, scaleApplied bool) {
	if !ql.w4a4Ready {
		return ql.legacyMatmul(x, globalScale)
	}
	rows := x.Size() / x.Dim(-1)
	if rows < w4a4MinM {
		return ql.legacyMatmul(x, globalScale)
	}
	logW4A4Engaged()
	weightScale := ql.GlobalScale
	if weightScale.Size() > 1 {
		weightScale = ql.W4A4UnitScale
	}
	out = mlx.QQMM(x, ql.Weight, ql.Scales, ql.InputScale, weightScale, ql.GroupSize, ql.Bits, ql.Mode)
	if ql.GlobalScale.Size() > 1 {
		out = mlx.ApplyGlobalScale(out, ql.GlobalScale)
	}
	return out, true
}

func (ql *QuantizedLinear) legacyMatmul(x, globalScale *mlx.Array) (out *mlx.Array, scaleApplied bool) {
	var shape []int
	if x.NumDims() == 3 && x.Dim(0) > 1 {
		// All requests use the same weight matrix. Present their tokens as
		// matrix rows so MLX can reuse weights instead of dispatching a
		// separate batched matvec for each request.
		shape = x.Dims()
		x = x.Reshape(-1, shape[2])
	}
	out = mlx.QuantizedMatmul(x, ql.Weight, ql.Scales, ql.QBiases, true,
		ql.GroupSize, ql.Bits, ql.Mode, globalScale)
	if shape != nil {
		shape[2] = out.Dim(-1)
		out = out.Reshape(shape...)
	}
	return out, globalScale != nil
}

// SwiGLU applies gate and up projections followed by a SwiGLU activation.
// Quantized projections without bias defer their global scales so the scale
// and activation operations can be fused.
func SwiGLU(gate, up LinearLayer, x *mlx.Array) *mlx.Array {
	gateOut, gateScale := forwardDeferScale(gate, x)
	upOut, upScale := forwardDeferScale(up, x)
	return mlx.SwiGLUScaled(gateOut, gateScale, upOut, upScale)
}

func forwardDeferScale(l LinearLayer, x *mlx.Array) (out, pending *mlx.Array) {
	if ql, ok := l.(*QuantizedLinear); ok && ql.GlobalScale != nil && ql.Bias == nil {
		out, scaleApplied := ql.matmul(x, nil)
		if scaleApplied {
			return out, nil
		}
		return out, ql.GlobalScale
	}
	return l.Forward(x), nil
}

func (ql *QuantizedLinear) OutputDim() int32 {
	return int32(ql.Weight.Dim(0))
}
