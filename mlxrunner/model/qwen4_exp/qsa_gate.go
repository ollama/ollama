package qwen4_exp

import "github.com/ollama/ollama/mlx"

// qsaGate is the attention output [B, heads, L, head dim] times the sigmoid of
// the gate half of each head in qg [B, L, heads * 2 * head dim], laid out as
// [B, L, heads * head dim] for the output projection, in one launch. The
// sigmoid rounds once where the graph path rounds each BF16 step, so it is
// never farther from the exact value. It returns nil when the kernel cannot
// take the inputs. The row length is read from the attention output's shape at
// runtime, so every prompt length shares one compiled pipeline.
func qsaGate(out, qg *mlx.Array) *mlx.Array {
	if !mlx.MetalIsAvailable() || out.NumDims() != 4 || qg.NumDims() != 3 || out.DType() != mlx.DTypeBFloat16 || qg.DType() != out.DType() {
		return nil
	}
	B, H, L, D := out.Dim(0), out.Dim(1), out.Dim(2), out.Dim(3)
	if qg.Dim(0) != B || qg.Dim(1) != L || qg.Dim(2) != H*2*D || D%4 != 0 {
		return nil
	}
	total := B * L * H * D
	res, ok := qsaGateKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:      []*mlx.Array{out, qg},
		DTypes:      []mlx.KernelDTypeArg{{Name: "T", DType: out.DType()}},
		Ints:        []mlx.KernelIntArg{{Name: "Heads", Value: H}, {Name: "Dim", Value: D}},
		Outputs:     []mlx.KernelOutput{{Name: "gated", Shape: []int32{int32(B), int32(L), int32(H * D)}, DType: out.DType()}},
		Grid:        [3]int{total, 1, 1},
		ThreadGroup: [3]int{min(256, total), 1, 1},
	})
	if !ok {
		return nil
	}
	return res[0]
}

var qsaGateKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "qwen4_exp_qsa_gate",
	Inputs:  []string{"attn", "qg"},
	Outputs: []string{"gated"},
	Metal: mlx.KernelSource{Header: mlxSigmoidMetal, Source: `
uint i = thread_position_in_grid.x;
uint d = i % Dim;
uint h = (i / Dim) % Heads;
uint row = i / (Dim * Heads);
uint seq_len = uint(attn_shape[2]);
uint b = row / seq_len, l = row % seq_len;
float g = float(qg[size_t(row) * (Heads * 2 * Dim) + h * 2 * Dim + Dim + d]);
T s = mlx_sigmoid<T>(g);
T a = attn[((size_t(b) * Heads + h) * seq_len + l) * Dim + d];
gated[i] = T(a * s);
`},
})
