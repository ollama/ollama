package glm5

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type kimiDeltaAttention struct {
	Query, Key, Value          nn.LinearLayer
	ForgetDown, ForgetUp, Beta nn.LinearLayer
	GateDown, GateUp, Out      nn.LinearLayer
	Conv                       *nn.Conv1d
	DecayRate, TimeBias, Norm  *mlx.Array
	geometry                   linearAttentionConfig
	eps                        float32
}

func loadKimiDeltaAttention(w *weights, path string, cfg *flashConfig) *kimiDeltaAttention {
	g := cfg.Linear
	a := &kimiDeltaAttention{
		Query: w.linear(path + ".q_proj"), Key: w.linear(path + ".k_proj"), Value: w.linear(path + ".v_proj"),
		ForgetDown: w.linear(path + ".f_a_proj"), ForgetUp: w.linear(path + ".f_b_proj"), Beta: w.linear(path + ".b_proj"),
		GateDown: w.linear(path + ".g_a_proj"), GateUp: w.linear(path + ".g_b_proj"), Out: w.linear(path + ".o_proj"),
		TimeBias: w.tensor(path + ".dt_bias"), Norm: w.tensor(path + ".o_norm.weight"), geometry: g, eps: cfg.Epsilon,
	}
	decay := w.tensor(path + ".A_log")
	if w.err != nil {
		return a
	}
	if decay.Size() != g.Heads || a.TimeBias.Size() != g.Heads*g.Width || a.Norm.Size() != g.Width {
		w.err = fmt.Errorf("invalid GLM Kimi Delta Attention decay or normalization weights at %s", path)
		return a
	}
	var filters []*mlx.Array
	for _, name := range []string{"q_conv1d", "k_conv1d", "v_conv1d"} {
		filter := w.tensor(path + "." + name + ".weight")
		if w.err != nil {
			return a
		}
		if filter.NumDims() != 3 || filter.Dim(0) != g.Heads*g.Width || filter.Dim(1) != 1 || filter.Dim(2) != g.Kernel {
			w.err = fmt.Errorf("invalid GLM Kimi Delta Attention filter shape at %s.%s", path, name)
			return a
		}
		filters = append(filters, filter.AsType(mlx.DTypeFloat32).Transpose(0, 2, 1))
	}
	a.DecayRate = mlx.Exp(decay.AsType(mlx.DTypeFloat32)).Reshape(1, 1, g.Heads, 1)
	a.TimeBias = a.TimeBias.AsType(mlx.DTypeFloat32).Reshape(1, 1, g.Heads, g.Width)
	a.Conv = nn.NewConv1d(mlx.Concatenate(filters, 0), nil, 1, 0, 1, int32(3*g.Heads*g.Width))
	return a
}

func (a *kimiDeltaAttention) forward(x *mlx.Array, b *batch.Batch, cached cache.Recurrent) *mlx.Array {
	rows, length := x.Dim(0), x.Dim(1)
	g := a.geometry
	width := g.Heads * g.Width
	packed := mlx.Concatenate([]*mlx.Array{a.Query.Forward(x), a.Key.Forward(x), a.Value.Forward(x)}, -1)
	var state *mlx.Array
	var splits []int
	var opts []nn.RecurrentOption
	if cached != nil {
		history := cached.Get(b, mlx.DTypeFloat32)
		state = history.DeltaState()
		splits = cached.SnapshotSplits(length)
		opts = append(opts, nn.WithRecurrentHistory(history), nn.WithSnapshotSplits(splits))
	} else {
		conv := mlx.Zeros(mlx.DTypeFloat32, rows, g.Kernel-1, 3*width)
		state = mlx.Zeros(mlx.DTypeFloat32, rows, g.Heads, g.Width, g.Width)
		opts = append(opts, nn.WithRecurrentState(conv, state))
	}
	window, convStates := nn.CausalConvWindow(b, packed.AsType(mlx.DTypeFloat32), g.Kernel-1, opts...)
	convolved := mlx.SiLU(a.Conv.Forward(window)).AsType(x.DType()).AsType(mlx.DTypeFloat32)
	q := convolved.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, width)).Reshape(rows, length, g.Heads, g.Width)
	k := convolved.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(width, 2*width)).Reshape(rows, length, g.Heads, g.Width)
	v := convolved.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(2*width, 3*width)).Reshape(rows, length, g.Heads, g.Width)
	q = mlx.MulScalar(normalizeDeltaInput(q), attentionScale(g.Width))
	k = normalizeDeltaInput(k)
	forget := a.ForgetUp.Forward(a.ForgetDown.Forward(x)).AsType(mlx.DTypeFloat32).Reshape(rows, length, g.Heads, g.Width).Add(a.TimeBias)
	decay := mlx.Exp(mlx.MulScalar(mlx.Sigmoid(mlx.Mul(forget, a.DecayRate)), g.LowerBound))
	betaLogits := a.Beta.Forward(x)
	// The checkpoint rounds the FP32 sigmoid to the projection dtype before the recurrence.
	beta := mlx.Sigmoid(betaLogits.AsType(mlx.DTypeFloat32)).AsType(betaLogits.DType()).AsType(mlx.DTypeFloat32)

	out, stateAtBoundary, ran := kimiDeltaMetalScan(q, k, v, decay, beta, state, splits)
	if !ran {
		out, stateAtBoundary = kimiDeltaScan(q, k, v, decay, beta, state, splits)
	}
	if cached != nil {
		cached.Put(b, convStates, stateAtBoundary)
	}
	out = out.AsType(x.DType()).AsType(mlx.DTypeFloat32)
	out = mlx.RMSNormFn(out, a.Norm.AsType(mlx.DTypeFloat32), a.eps)
	gate := a.GateUp.Forward(a.GateDown.Forward(x)).AsType(mlx.DTypeFloat32).Reshape(rows, length, g.Heads, g.Width)
	out = mlx.Mul(out, mlx.Sigmoid(gate)).AsType(x.DType()).Reshape(rows, length, width)
	return a.Out.Forward(out)
}

func normalizeDeltaInput(x *mlx.Array) *mlx.Array {
	return mlx.Div(x, mlx.AddScalar(mlx.Mul(x, x).SumAxis(-1, true), 1e-6).Sqrt())
}

func kimiDeltaMetalScan(q, k, v, decay, beta, state *mlx.Array, splits []int) (*mlx.Array, []*mlx.Array, bool) {
	if !mlx.MetalIsAvailable() || q.Dim(3) < 32 || q.Dim(3)%32 != 0 {
		return nil, nil, false
	}
	output := make([]*mlx.Array, 0, len(splits)+1)
	states := make([]*mlx.Array, 0, len(splits)+1)
	start, length := 0, q.Dim(1)
	// The kernel keeps adjacent key channels together for its SIMD reduction.
	// Preserve the model's key-major state layout at cache boundaries.
	state = state.Transpose(0, 1, 3, 2)
	for i := 0; i <= len(splits); i++ {
		end := length
		if i < len(splits) {
			end = splits[i]
		}
		span := mlx.Slice(start, end)
		slice := func(x *mlx.Array) *mlx.Array {
			return x.Slice(mlx.Slice(), span, mlx.Slice(), mlx.Slice())
		}
		segmentBeta := beta.Slice(mlx.Slice(), span, mlx.Slice())
		result, ok := kimiDeltaMetalStep(slice(q), slice(k), slice(v), slice(decay), segmentBeta, state)
		if !ok {
			return nil, nil, false
		}
		output = append(output, result[0])
		state = result[1]
		states = append(states, state.Transpose(0, 1, 3, 2))
		start = end
	}
	if len(output) == 1 {
		return output[0], states, true
	}
	return mlx.Concatenate(output, 1), states, true
}

// The state is [batch, heads, key width, value width]. Each key coordinate
// has its own decay before the delta update and query readout.
func kimiDeltaScan(q, k, v, decay, beta, state *mlx.Array, splits []int) (*mlx.Array, []*mlx.Array) {
	length := q.Dim(1)
	const tileSize = 128
	if length <= tileSize {
		return kimiDeltaTile(q, k, v, decay, beta, state, 0, length, splits)
	}

	// A full prompt can otherwise leave thousands of matrix-sized state
	// intermediates in the lazy graph. Finish each tile before building the next.
	output := make([]*mlx.Array, 0, (length+tileSize-1)/tileSize)
	boundary := make([]*mlx.Array, 0, len(splits)+1)
	for start := 0; start < length; start += tileSize {
		end := min(start+tileSize, length)
		n := 0
		for n < len(splits) && splits[n] < end {
			n++
		}
		finished := mlx.ScopedEval(func() []*mlx.Array {
			y, states := kimiDeltaTile(q, k, v, decay, beta, state, start, end, splits[:n])
			return append([]*mlx.Array{y}, states...)
		})
		output = append(output, finished[0])
		boundary = append(boundary, finished[1:len(finished)-1]...)
		state = finished[len(finished)-1]
		splits = splits[n:]
		if len(splits) != 0 && splits[0] == end {
			boundary = append(boundary, state)
			splits = splits[1:]
		}
	}
	return mlx.Concatenate(output, 1), append(boundary, state)
}

func kimiDeltaTile(q, k, v, decay, beta, state *mlx.Array, start, end int, splits []int) (*mlx.Array, []*mlx.Array) {
	output := make([]*mlx.Array, 0, end-start)
	boundary := make([]*mlx.Array, 0, len(splits)+1)
	for i := start; i < end; i++ {
		span := mlx.Slice(i, i+1)
		qi := q.Slice(mlx.Slice(), span, mlx.Slice(), mlx.Slice()).Transpose(0, 2, 1, 3)
		ki := k.Slice(mlx.Slice(), span, mlx.Slice(), mlx.Slice()).Transpose(0, 2, 1, 3)
		vi := v.Slice(mlx.Slice(), span, mlx.Slice(), mlx.Slice()).Transpose(0, 2, 1, 3)
		d := decay.Slice(mlx.Slice(), span, mlx.Slice(), mlx.Slice()).Transpose(0, 2, 3, 1)
		bi := mlx.ExpandDims(beta.Slice(mlx.Slice(), span, mlx.Slice()).Transpose(0, 2, 1), -1)
		state = mlx.Mul(state, d)
		delta := mlx.Mul(vi.Subtract(ki.Matmul(state)), bi)
		state = state.Add(ki.Transpose(0, 1, 3, 2).Matmul(delta))
		output = append(output, qi.Matmul(state).Transpose(0, 2, 1, 3))
		if len(splits) != 0 && splits[0] == i+1 {
			boundary = append(boundary, state)
			splits = splits[1:]
		}
	}
	return mlx.Concatenate(output, 1), append(boundary, state)
}
