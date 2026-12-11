package qwen4_exp

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// TestSharedExpertMatchesDenseMLP checks the fused shared expert against the
// stock dense MLP and its own gate projection at the model's dimensions and
// every verify row count, with the gate folded into the launch when it is
// MXFP8, and projected separately for plain and biased gates.
func TestSharedExpertMatchesDenseMLP(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(5, 3))
		const hidden, mid = 2048, 512
		gate := randomMXFP8(random, mid, hidden)
		up := randomMXFP8(random, mid, hidden)
		down := randomMXFP8(random, hidden, mid)
		sharedGate := randomMXFP8(random, 1, hidden)
		m := &sparseMoE{
			Shared:     &denseMLP{GateProj: gate.linear(), UpProj: up.linear(), DownProj: down.linear()},
			SharedGate: sharedGate.linear(),
		}
		plainValues := make([]float32, hidden)
		for i := range plainValues {
			plainValues[i] = float32(random.NormFloat64()) * 0.02
		}
		plain := &sparseMoE{
			Shared:     m.Shared,
			SharedGate: nn.NewLinear(mlx.FromValues(plainValues, 1, hidden).AsType(mlx.DTypeBFloat16), nil),
		}
		biasValues := make([]float32, 1)
		biasValues[0] = float32(random.NormFloat64()) * 0.1
		biased := &sparseMoE{
			Shared:     m.Shared,
			SharedGate: nn.NewLinear(mlx.FromValues(plainValues, 1, hidden).AsType(mlx.DTypeBFloat16), mlx.FromValues(biasValues, 1).AsType(mlx.DTypeBFloat16)),
		}
		for rows := 1; rows <= mxfp8RowsMaxRows; rows++ {
			values := make([]float32, rows*hidden)
			for i := range values {
				values[i] = float32(random.NormFloat64())
			}
			x := mlx.FromValues(values, 1, rows, hidden).AsType(mlx.DTypeBFloat16)
			wantMid := nn.SwiGLU(m.Shared.GateProj, m.Shared.UpProj, x)
			wantShared := down.linear().Forward(wantMid)
			wantGate := mlx.Reshape(m.SharedGate.Forward(x), int32(rows), 1)
			// The wrapper can fall back to the dense MLP. Exercise the
			// fused launch itself for each gate layout.
			for _, layer := range []*sparseMoE{m, plain, biased} {
				mid, logit := mxfp8SharedExpert(x, layer.Shared.GateProj, layer.Shared.UpProj, layer.SharedGate)
				if mid == nil || (logit != nil) != (layer == m) {
					t.Fatalf("rows %d gate %T: unexpected fused outputs", rows, layer.SharedGate)
				}
				requireBF16Identical(t, "shared SwiGLU", mid, wantMid)
				if logit != nil {
					requireBF16Identical(t, "folded gate", logit, layer.SharedGate.Forward(x))
				}
			}

			shared, sg := m.sharedExpert(x)
			if shared == nil || sg == nil {
				t.Fatalf("rows %d: fused shared expert declined a supported shape", rows)
			}
			requireBF16Identical(t, fmt.Sprintf("fused shared rows %d", rows), shared, wantShared)
			requireBF16Identical(t, fmt.Sprintf("fused gate rows %d", rows), sg, wantGate)

			// The package layout leaves the shared expert gate unquantized:
			// the BF16 weight uses its own linear.
			shared, sg = plain.sharedExpert(x)
			if shared == nil || sg == nil {
				t.Fatalf("rows %d: BF16-gated shared expert declined a supported shape", rows)
			}
			requireBF16Identical(t, fmt.Sprintf("BF16-gated shared rows %d", rows), shared, wantShared)
			wantPlainGate := mlx.Reshape(plain.SharedGate.Forward(x), int32(rows), 1)
			requireBF16Identical(t, fmt.Sprintf("BF16-gated gate rows %d", rows), sg, wantPlainGate)

			// A gate the kernels cannot take keeps its own projection.
			shared, sg = biased.sharedExpert(x)
			if shared == nil || sg == nil {
				t.Fatalf("rows %d: biased-gate shared expert declined a supported shape", rows)
			}
			requireBF16Identical(t, fmt.Sprintf("biased-gate shared rows %d", rows), shared, wantShared)
			wantBiasedGate := mlx.Reshape(biased.SharedGate.Forward(x), int32(rows), 1)
			requireBF16Identical(t, fmt.Sprintf("biased gate rows %d", rows), sg, wantBiasedGate)
		}
	})
}

// TestSharedExpertDeclinesToDenseMLP checks the shared expert's full decline:
// a gate or up projection the launch cannot take must make it return nils,
// and sparseMoE.sharedExpert must serve the dense MLP and its own gate
// projection, byte for byte.
func TestSharedExpertDeclinesToDenseMLP(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		random := rand.New(rand.NewPCG(61, 15))
		const hidden, mid = 2048, 512
		up := randomMXFP8(random, mid, hidden)
		down := randomMXFP8(random, hidden, mid)
		sharedGate := randomMXFP8(random, 1, hidden)
		biased := func() *nn.Linear {
			values := make([]float32, mid*hidden)
			for i := range values {
				values[i] = float32(random.NormFloat64()) * 0.02
			}
			biasValues := make([]float32, mid)
			for i := range biasValues {
				biasValues[i] = float32(random.NormFloat64()) * 0.1
			}
			weight := mlx.FromValues(values, mid, hidden).AsType(mlx.DTypeBFloat16)
			return nn.NewLinear(weight, mlx.FromValues(biasValues, mid).AsType(mlx.DTypeBFloat16))
		}
		values := make([]float32, hidden)
		for i := range values {
			values[i] = float32(random.NormFloat64())
		}
		x := mlx.FromValues(values, 1, 1, hidden).AsType(mlx.DTypeBFloat16)
		for _, c := range []struct {
			name     string
			gate, up nn.LinearLayer
		}{
			{"biased gate", biased(), up.linear()},
			{"biased up", up.linear(), biased()},
		} {
			m := &sparseMoE{
				Shared:     &denseMLP{GateProj: c.gate, UpProj: c.up, DownProj: down.linear()},
				SharedGate: sharedGate.linear(),
			}
			if mid, logit := mxfp8SharedExpert(x, c.gate, c.up, m.SharedGate); mid != nil || logit != nil {
				t.Fatalf("%s: shared expert took a projection it must decline", c.name)
			}
			shared, sg := m.sharedExpert(x)
			requireBF16Identical(t, c.name+" shared", shared, down.linear().Forward(nn.SwiGLU(c.gate, c.up, x)))
			requireBF16Identical(t, c.name+" gate", sg, m.SharedGate.Forward(x))
		}
	})
}
