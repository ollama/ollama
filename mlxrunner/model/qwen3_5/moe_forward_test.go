package qwen3_5

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The 35b-a3b MoE shape over a test-sized expert count. The fused expert
// kernels need a hidden width that is a multiple of 512.
const (
	moeTestHidden = 2048
	moeTestWidth  = 512
	moeTestTopK   = 8
	moeTestLayer  = "model.layers.0"
)

// nvfp4Expert is one expert bank in the layout the nvfp4 35b-a3b packages
// ship: E2M1 codes packed [experts, outputs, width/8], E4M3 block scales
// that are powers of two [experts, outputs, width/16], and no global scale.
func nvfp4Expert(seed, experts, outputs, width int) (weight, scales *mlx.Array) {
	random := rand.New(rand.NewPCG(uint64(seed), uint64(outputs)))
	packed := make([]uint32, experts*outputs*width/8)
	for i := range packed {
		packed[i] = random.Uint32()
	}
	blocks := make([]uint8, experts*outputs*width/16)
	for i := range blocks {
		// Exponent fields 1 to 3: the scales 2^-6, 2^-5 and 2^-4.
		blocks[i] = uint8(1+(i+seed)%3) << 3
	}
	return mlx.FromValues(packed, experts, outputs, width/8), mlx.FromValues(blocks, experts, outputs, width/16)
}

// moeTestTensors builds a layer's expert tensors as the separate gate, up and
// down stacks the qwen3.5 package ships.
func moeTestTensors(seed, experts int) map[string]*mlx.Array {
	tensors := make(map[string]*mlx.Array)
	for _, proj := range []struct {
		name            string
		outputs, inputs int
	}{
		{"gate_proj", moeTestWidth, moeTestHidden},
		{"up_proj", moeTestWidth, moeTestHidden},
		{"down_proj", moeTestHidden, moeTestWidth},
	} {
		weight, scales := nvfp4Expert(seed, experts, proj.outputs, proj.inputs)
		key := moeTestLayer + ".mlp.experts." + proj.name + ".weight"
		tensors[key], tensors[key+"_scale"] = weight, scales
	}
	return tensors
}

// moeTestConfig returns the MoE test config; normTopK false keeps the
// router's chosen probabilities unnormalized, as norm_topk_prob does.
func moeTestConfig(experts int32, normTopK bool) *Config {
	return &Config{
		HiddenSize:       moeTestHidden,
		NumExperts:       experts,
		NumExpertsPerTok: moeTestTopK,
		NormTopKProb:     normTopK,
		QuantGroupSize:   16,
		QuantBits:        4,
		QuantMode:        "nvfp4",
	}
}

// moeTestValues is a BF16 [rows, cols] pattern of unit-variance values
// scaled by scale.
func moeTestValues(random *rand.Rand, rows, cols int, scale float32) *mlx.Array {
	values := make([]float32, rows*cols)
	for i := range values {
		values[i] = float32(random.NormFloat64()) * scale
	}
	return mlx.FromValues(values, rows, cols).AsType(mlx.DTypeBFloat16)
}

func moeTestLinear(random *rand.Rand, outputs, inputs int, scale float32) nn.LinearLayer {
	return nn.NewLinear(moeTestValues(random, outputs, inputs, scale), nil)
}

// moeTestRouter is the graph's router for x: each row's top-k experts and
// their softmax probabilities, renormalized over the chosen experts unless
// the config keeps them raw.
func moeTestRouter(moe *SparseMoE, x *mlx.Array, cfg *Config) (indices, scores *mlx.Array) {
	topK := cfg.NumExpertsPerTok
	probs := mlx.SoftmaxAxis(moe.Gate.Forward(x), -1, true)
	indices = mlx.Argpartition(mlx.Neg(probs), int(topK)-1, -1)
	indices = mlx.SliceStartStop(indices, []int32{0, 0, 0}, []int32{int32(x.Dim(0)), int32(x.Dim(1)), topK})
	scores = mlx.TakeAlongAxis(probs, indices, -1)
	if cfg.NormTopKProb && topK > 1 {
		scores = mlx.Div(scores, mlx.Sum(scores, -1, true))
	}
	return indices, scores
}

// moeForward runs one forward of m and materializes it.
func moeForward(m *SparseMoE, x *mlx.Array, cfg *Config) *mlx.Array {
	out := m.Forward(x, cfg)
	mlx.Eval(out)
	return out
}

// requireMoEClose checks got against want by their relative distance over
// the whole output, the bf16 rounding the two paths' different stages leave.
// A routed output is a difference of larger expert outputs, so single values
// carry more rounding than the whole.
func requireMoEClose(t *mlxtest.T, label string, got, want *mlx.Array, rel float64) {
	t.Helper()
	mlx.Eval(got, want)
	g, w := got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()
	if len(g) != len(w) {
		t.Fatalf("%s: length %d, want %d", label, len(g), len(w))
	}
	var delta2, want2 float64
	for i := range w {
		if math.IsNaN(float64(g[i])) || math.IsInf(float64(g[i]), 0) {
			t.Fatalf("%s[%d] = %v, want finite", label, i, g[i])
		}
		d := float64(g[i] - w[i])
		delta2, want2 = delta2+d*d, want2+float64(w[i])*float64(w[i])
	}
	distance := math.Sqrt(delta2 / want2)
	t.Logf("%s: relative distance %.5f over %d values", label, distance, len(w))
	if distance > rel {
		t.Fatalf("%s: relative distance %v over %d values, want at most %v", label, distance, len(w), rel)
	}
}

// TestSparseMoEForwardMatchesGraphPath runs the sparse MoE over NVFP4 expert
// banks shipped without a global scale, the layout of the nvfp4 35b-a3b
// packages, and over the same banks dequantized at load. The reference is the
// graph's router and combine around the routed experts in route order. The
// quantized banks take the fused expert kernels on short forwards and the
// dense banks the combine kernel; both take the route scatter and the sorted
// combine on long ones.
func TestSparseMoEForwardMatchesGraphPath(t *testing.T) {
	mlxtest.SkipHeavy(t)
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		random := rand.New(rand.NewPCG(23, 29))
		const experts = 16
		cfg := moeTestConfig(experts, true)
		moe := func(useQuantized bool) *SparseMoE {
			switchMLP, err := loadSwitchMLP(moeTestTensors(3, experts), cfg, useQuantized, moeTestLayer)
			if err != nil {
				t.Fatalf("loadSwitchMLP(useQuantized=%v): %v", useQuantized, err)
			}
			return &SparseMoE{
				Gate:      moeTestLinear(random, experts, moeTestHidden, 0.05),
				SwitchMLP: switchMLP,
				SharedExpert: &DenseMLP{
					GateProj: moeTestLinear(random, moeTestWidth, moeTestHidden, 0.05),
					UpProj:   moeTestLinear(random, moeTestWidth, moeTestHidden, 0.05),
					DownProj: moeTestLinear(random, moeTestHidden, moeTestWidth, 0.05),
				},
				SharedExpertGate: moeTestLinear(random, 1, moeTestHidden, 0.2),
			}
		}
		quantized, dense := moe(true), moe(false)
		if quantized.SwitchMLP.GateUpWeightQ == nil || quantized.SwitchMLP.DownWeightQ == nil {
			t.Fatal("the quantized experts did not keep their NVFP4 banks")
		}
		if s := quantized.SwitchMLP; s.GateUpGlobalScales != nil || s.DownGlobalScales != nil ||
			s.GateUpKernelScale == nil || s.DownKernelScale == nil {
			t.Fatal("banks shipped without a global scale kept one, or lack the kernels' identity scale")
		}
		if dense.SwitchMLP.GateUpWeight == nil || dense.SwitchMLP.DownWeight == nil {
			t.Fatal("the dense reference kept quantized expert banks")
		}

		for _, banks := range []struct {
			name string
			moe  *SparseMoE
		}{{"quantized", quantized}, {"dense", dense}} {
			for _, shape := range [][2]int{{1, 1}, {2, 20}, {1, 64}, {4, 80}} {
				rows := shape[0] * shape[1]
				path := "combine"
				if banks.moe.SwitchMLP.GateUpWeightQ != nil {
					path = "fused"
				}
				if rows >= 64 {
					path = "sorted"
				}
				x := moeTestValues(random, rows, moeTestHidden, 1).Reshape(shape[0], shape[1], moeTestHidden)
				indices, scores := moeTestRouter(banks.moe, x, cfg)
				routed := banks.moe.SwitchMLP.Forward(x, indices, cfg)
				want := mlx.Sum(mlx.Mul(routed, mlx.ExpandDims(scores, -1)), 2, false)
				want = mlx.Add(want, mlx.Mul(banks.moe.SharedExpert.Forward(x, cfg),
					mlx.Sigmoid(banks.moe.SharedExpertGate.Forward(x))))
				requireMoEClose(t, banks.name+" "+path, moeForward(banks.moe, x, cfg), want, 0.01)
				if path == "fused" && mlx.MetalIsAvailable() {
					// The fused pair itself: the forward's result must come from
					// it, not from a fallback that happens to agree.
					fused := banks.moe.fusedExperts(x, indices, scores, banks.moe.SharedExpert.Forward(x, cfg),
						banks.moe.SharedExpertGate.Forward(x), moeTestTopK)
					if fused == nil {
						t.Fatalf("%s %s: the fused expert kernels declined", banks.name, path)
					}
					requireMoEClose(t, banks.name+" fused pair", fused, want, 0.01)
				}
			}
		}
	})
}

// TestSparseMoEForwardKeepsGraphOptions checks the call sites that must leave
// the graph running: a config that keeps the router's probabilities
// unnormalized, and a block without a shared expert, whose combine the fused
// and combine kernels cannot finish. The reference is the graph's router and
// weighted sum over the routed experts in route order.
func TestSparseMoEForwardKeepsGraphOptions(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		random := rand.New(rand.NewPCG(31, 37))
		const experts = 16
		cfg := moeTestConfig(experts, false)
		switchMLP, err := loadSwitchMLP(moeTestTensors(5, experts), cfg, true, moeTestLayer)
		if err != nil {
			t.Fatalf("loadSwitchMLP: %v", err)
		}
		moe := &SparseMoE{Gate: moeTestLinear(random, experts, moeTestHidden, 0.3), SwitchMLP: switchMLP}

		for _, shape := range [][2]int{{1, 1}, {2, 40}} {
			x := moeTestValues(random, shape[0]*shape[1], moeTestHidden, 1).Reshape(shape[0], shape[1], moeTestHidden)
			indices, scores := moeTestRouter(moe, x, cfg)
			want := mlx.Sum(mlx.Mul(switchMLP.Forward(x, indices, cfg), mlx.ExpandDims(scores, -1)), 2, false)
			requireMoEClose(t, "unnormalized scores, no shared expert", moeForward(moe, x, cfg), want, 0.01)
		}
	})
}

// TestSparseMoEForwardAfterLoadScope loads the block the way the runner
// loads a model: in a function scope that ends before the first forward and
// keeps only the arrays collected from the block by its fields. A forward
// in a later scope must still find every array the kernels read. The
// reference is the graph's router and combine around the routed experts.
func TestSparseMoEForwardAfterLoadScope(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !(mlx.MetalIsAvailable() || mlx.CUDAIsAvailable()) {
			t.Skip("GPU backend unavailable")
		}
		random := rand.New(rand.NewPCG(41, 43))
		const experts = 16
		cfg := moeTestConfig(experts, true)
		held := mlx.NewScope()
		defer held.Close()
		var moe *SparseMoE
		mlx.Scoped(func() {
			switchMLP, err := loadSwitchMLP(moeTestTensors(7, experts), cfg, true, moeTestLayer)
			if err != nil {
				t.Fatalf("loadSwitchMLP: %v", err)
			}
			moe = &SparseMoE{
				Gate:      moeTestLinear(random, experts, moeTestHidden, 0.05),
				SwitchMLP: switchMLP,
				SharedExpert: &DenseMLP{
					GateProj: moeTestLinear(random, moeTestWidth, moeTestHidden, 0.05),
					UpProj:   moeTestLinear(random, moeTestWidth, moeTestHidden, 0.05),
					DownProj: moeTestLinear(random, moeTestHidden, moeTestWidth, 0.05),
				},
				SharedExpertGate: moeTestLinear(random, 1, moeTestHidden, 0.2),
			}
			held.Attach(mlx.Collect(moe)...)
		})

		for _, shape := range [][2]int{{1, 1}, {1, 64}} {
			mlx.Scoped(func() {
				x := moeTestValues(random, shape[0]*shape[1], moeTestHidden, 1).Reshape(shape[0], shape[1], moeTestHidden)
				indices, scores := moeTestRouter(moe, x, cfg)
				want := mlx.Sum(mlx.Mul(moe.SwitchMLP.Forward(x, indices, cfg), mlx.ExpandDims(scores, -1)), 2, false)
				want = mlx.Add(want, mlx.Mul(moe.SharedExpert.Forward(x, cfg), mlx.Sigmoid(moe.SharedExpertGate.Forward(x))))
				requireMoEClose(t, fmt.Sprintf("loaded in an earlier scope %v", shape), moeForward(moe, x, cfg), want, 0.01)
			})
		}
	})
}
