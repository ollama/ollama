package mlxrunner

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// loraLinear computes the low-rank branch without changing the base weights.
type loraLinear struct {
	nn.LinearLayer
	a, b *mlx.Array
	rows *mlx.Array // optional shared output vocabulary rows
}

func (l *loraLinear) Forward(x *mlx.Array) *mlx.Array {
	out := l.LinearLayer.Forward(x)
	update := x.Matmul(l.a).Matmul(l.b)
	if l.rows != nil {
		indices := mlx.BroadcastTo(l.rows, int32(x.Dim(0)), int32(l.rows.Dim(0)))
		return out.ScatterAddAxis(indices, update.AsType(out.DType()), 1)
	}
	return out.Add(update.AsType(out.DType()))
}

type loraOptimizer struct {
	scope                 *mlx.Scope
	params, first, second []*mlx.Array
	rows                  *mlx.Array
	steps                 int
}

func newLoRA(rng *rand.Rand, in, out int) *loraOptimizer {
	const rank = 16
	// One zero factor makes the initial update exactly zero.
	data := make([]float32, in*rank)
	scale := float32(1 / math.Sqrt(float64(in)))
	for i := range data {
		data[i] = (2*rng.Float32() - 1) * scale
	}
	opt := &loraOptimizer{
		scope:  mlx.NewScope(),
		params: []*mlx.Array{mlx.FromValues(data, in, rank), mlx.Zeros(mlx.DTypeFloat32, rank, out)},
	}
	for _, p := range opt.params {
		opt.first = append(opt.first, mlx.Zeros(p.DType(), p.Dims()...))
		opt.second = append(opt.second, mlx.Zeros(p.DType(), p.Dims()...))
	}
	opt.scope.Attach(opt.params...)
	opt.scope.Attach(opt.first...)
	opt.scope.Attach(opt.second...)
	return opt
}

// step applies Adam to the two factors. Only parameters and moments survive
// the step, so graph memory does not grow with the number of examples.
func (o *loraOptimizer) step(loss func(...*mlx.Array) *mlx.Array) float64 {
	const rate, beta1, beta2 = 0.001, 0.9, 0.999
	o.steps++
	var value float64
	mlx.Scoped(func() {
		outputs := mlx.ScopedEval(func() []*mlx.Array {
			l, grads := mlx.ValueAndGrad(loss, o.params...)
			o.scope.Detach(o.params...)
			o.scope.Detach(o.first...)
			o.scope.Detach(o.second...)
			next := []*mlx.Array{l}
			for i, g := range grads {
				o.first[i] = mlx.MulScalar(o.first[i], beta1).Add(mlx.MulScalar(g, 1-beta1))
				o.second[i] = mlx.MulScalar(o.second[i], beta2).Add(mlx.MulScalar(g.Multiply(g), 1-beta2))
				m := mlx.DivScalar(o.first[i], float32(1-math.Pow(beta1, float64(o.steps))))
				v := mlx.DivScalar(o.second[i], float32(1-math.Pow(beta2, float64(o.steps))))
				update := m.Divide(mlx.AddScalar(v.Sqrt(), 1e-8))
				o.params[i] = o.params[i].Subtract(mlx.MulScalar(update, rate))
				next = append(next, o.params[i], o.first[i], o.second[i])
			}
			return next
		})
		value = float64(outputs[0].Float())
		o.scope.Attach(outputs[1:]...)
	})
	return value
}

// Merge in floating point even for a quantized base. Rounding the update
// back to four bits can erase it. The on-disk weight has shape [out, in],
// while the adapter computes x @ A @ B.
func (o *loraOptimizer) merge(original nn.LinearLayer) (*nn.Linear, error) {
	var weight, bias *mlx.Array
	switch linear := original.(type) {
	case *nn.Linear:
		weight, bias = linear.Weight, linear.Bias
	case *nn.QuantizedLinear:
		bias = linear.Bias
		weight = mlx.Dequantize(linear.Weight, linear.Scales, linear.QBiases, linear.GroupSize, linear.Bits, linear.Mode, linear.GlobalScale)
	default:
		return nil, fmt.Errorf("unsupported projection %T", original)
	}
	delta := o.params[0].Matmul(o.params[1]).Transpose(1, 0)
	var merged *mlx.Array
	if o.rows != nil {
		selected := weight.TakeAxis(o.rows, 0).Add(delta).AsType(weight.DType())
		indices := mlx.BroadcastTo(o.rows.ExpandDims(1), int32(selected.Dim(0)), int32(selected.Dim(1)))
		merged = weight.PutAlongAxis(indices, selected, 0)
	} else {
		merged = weight.Add(delta).AsType(mlx.DTypeBFloat16)
	}
	mlx.Eval(merged)
	return nn.NewLinear(merged, bias), nil
}
