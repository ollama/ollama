package nn

import "github.com/ollama/ollama/mlx"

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
	Weight      *mlx.Array // Quantized weight data
	Scales      *mlx.Array // Scale factors for dequantization
	QBiases     *mlx.Array // Quantization biases (nil for nvfp4)
	Bias        *mlx.Array // Layer bias [output_dims] or nil
	GlobalScale *mlx.Array // Per-tensor or per-row global scale for double-scale nvfp4 (nil for standard)
	InputScale  *mlx.Array // Calibrated scalar activation amax in MLX representation, set only where W4A4 can run
	GroupSize   int
	Bits        int
	Mode        string
}

// w4a4 reports whether the layer runs qqmm for large batches. Fused and sliced
// layers keep their parts' InputScale, so the shape is checked here.
func (ql *QuantizedLinear) w4a4() bool {
	if ql.InputScale == nil {
		return false
	}
	// K must fill MLX's 64-value scale tiles, and cuBLASLt rejects N not a multiple of 8.
	k := ql.Weight.Dim(1) * 32 / ql.Bits
	return k%64 == 0 && ql.Weight.Dim(0)%8 == 0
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
	return &QuantizedLinear{
		Weight:    qw,
		Scales:    scales,
		QBiases:   qbiases,
		Bias:      bias,
		GroupSize: groupSize,
		Bits:      bits,
		Mode:      mode,
	}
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
	if !ql.w4a4() || x.Size()/x.Dim(-1) < w4a4MinM {
		return ql.legacyMatmul(x, globalScale)
	}
	if ql.GlobalScale.Size() == 1 {
		return mlx.QQMM(x, ql.Weight, ql.Scales, ql.InputScale, ql.GlobalScale, ql.GroupSize, ql.Bits, ql.Mode), true
	}
	out = mlx.QQMM(x, ql.Weight, ql.Scales, ql.InputScale, nil, ql.GroupSize, ql.Bits, ql.Mode)
	return mlx.ApplyGlobalScale(out, ql.GlobalScale), true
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
