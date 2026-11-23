package qwen3_5

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	modelpkg "github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The separate author saves physical sources and complete imported outputs.
type feedForwardNativeFixture struct {
	Config      Config
	MoE         bool
	ShiftNorms  bool
	Norm        string
	Projections []struct {
		Logical   string
		Name      string
		Scale     string
		Global    string
		Mode      string
		GroupSize int
		Bits      int
	}
}

func readFeedForwardNativeFixture(t *testing.T, root, mode string, moe bool) feedForwardNativeFixture {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, "fixture.json"))
	if err != nil {
		t.Fatal(err)
	}
	var f feedForwardNativeFixture
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	cfg := &f.Config
	if f.MoE != moe || (cfg.NumExperts > 0) != moe || f.Norm == "" || cfg.HiddenSize <= 0 || cfg.RMSNormEps <= 0 {
		t.Fatal("incomplete or mismatched feed-forward fixture config")
	}
	if moe {
		if cfg.NumExpertsPerTok <= 0 || cfg.NumExpertsPerTok > cfg.NumExperts || cfg.MoeIntermediateSize <= 0 || cfg.SharedExpertIntermediateSize <= 0 {
			t.Fatal("incomplete MoE fixture config")
		}
	} else if cfg.IntermediateSize <= 0 {
		t.Fatal("incomplete dense fixture config")
	}

	projections := []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
	if moe {
		projections = []string{
			"gate.weight", "experts.gate_up_proj", "experts.down_proj",
			"shared_expert.gate_proj.weight", "shared_expert.up_proj.weight",
			"shared_expert.down_proj.weight", "shared_expert_gate.weight",
		}
	}
	want := make(map[string]bool, len(projections))
	for _, name := range projections {
		want["layers.0.mlp."+name] = true
	}
	for _, p := range f.Projections {
		if !want[p.Logical] || p.Name == "" {
			t.Fatalf("unexpected, duplicate, or unnamed projection %q", p.Logical)
		}
		delete(want, p.Logical)
		if mode == "bf16" {
			if p.Mode != "" || p.Scale != "" || p.Global != "" || p.GroupSize != 0 || p.Bits != 0 {
				t.Fatalf("unexpected quantization for BF16 projection %s", p.Logical)
			}
			continue
		}
		_, bits, quantMode := modelpkg.QuantizationParams(mode)
		if p.Mode != quantMode || p.Bits != bits || p.GroupSize <= 0 || p.Scale == "" || (p.Global != "") != (mode == "nvfp4") {
			t.Fatalf("incomplete or mismatched %s projection %s", mode, p.Logical)
		}
	}
	if len(want) != 0 {
		t.Fatalf("missing feed-forward projections: %v", want)
	}
	return f
}

func referenceFeedForward(t *mlxtest.T, f feedForwardNativeFixture, source *mlx.SafetensorsFile) (MLPBlock, *nn.RMSNorm) {
	t.Helper()
	cfg := f.Config
	cfg.TensorQuant = make(map[string]*modelpkg.TensorQuantInfo)
	tensors := make(map[string]*mlx.Array)
	useQuantizedExperts := false
	for _, p := range f.Projections {
		tensors[p.Logical] = attentionArray(t, source, p.Name)
		if p.Scale != "" {
			tensors[p.Logical+"_scale"] = attentionArray(t, source, p.Scale)
			cfg.TensorQuant[p.Logical] = &modelpkg.TensorQuantInfo{QuantType: p.Mode, GroupSize: p.GroupSize}
			useQuantizedExperts = useQuantizedExperts || modelpkg.SupportsGatherQMM(p.Mode, p.Bits)
		}
		if p.Global != "" {
			tensors[p.Logical+".global_scale"] = attentionArray(t, source, p.Global)
		}
	}
	const normName = "layers.0.post_attention_layernorm.weight"
	tensors[normName] = attentionArray(t, source, f.Norm)
	if !slices.Equal(tensors[normName].Dims(), []int{int(cfg.HiddenSize)}) {
		t.Fatal("post-attention norm has incorrect shape")
	}
	norm := loadNorm(tensors, normName, f.ShiftNorms, cfg.RMSNormEps)
	factory := modelpkg.NewLinearFactory(tensors, 0, 0, "", cfg.TensorQuant)
	linear := func(name string) nn.LinearLayer {
		projection := factory.Make("layers.0.mlp." + name)
		if projection == nil {
			t.Fatalf("native loader did not bind projection %s", name)
		}
		return projection
	}
	dense := func(prefix string) *DenseMLP {
		return &DenseMLP{
			GateProj: linear(prefix + "gate_proj"),
			UpProj:   linear(prefix + "up_proj"),
			DownProj: linear(prefix + "down_proj"),
		}
	}

	var block MLPBlock
	if f.MoE {
		// The native loader prepares global scales and transposes dense banks.
		experts, err := loadSwitchMLP(tensors, &cfg, useQuantizedExperts, "layers.0")
		if err != nil {
			t.Fatal(err)
		}
		block = &SparseMoE{
			Gate:             linear("gate"),
			SwitchMLP:        experts,
			SharedExpert:     dense("shared_expert."),
			SharedExpertGate: linear("shared_expert_gate"),
		}
	} else {
		block = dense("")
	}
	// Match native load-time preparation without compiling the forward body.
	mlx.Eval(append(mlx.Collect(block), norm.Weight)...)
	return block, norm
}

func TestNativeFeedForwardPlanBoundary(t *testing.T) {
	root := os.Getenv("OLLAMA_GRAPH_FEEDFORWARD_FIXTURE_INPUT")
	if root == "" {
		t.Skip("set OLLAMA_GRAPH_FEEDFORWARD_FIXTURE_INPUT to retained author fixtures")
	}
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("feed-forward fixtures require MLX: %v", err)
	}

	queries := []int{1, 3, 5, 63, 3, 64, 65, 64}
	compared := 0
	for _, mode := range []string{"bf16", "mxfp8", "nvfp4"} {
		for _, moe := range []bool{false, true} {
			name := fmt.Sprintf("%s-moe-%t", mode, moe)
			t.Run(name, func(t *testing.T) {
				dir := filepath.Join(root, name)
				fixture := readFeedForwardNativeFixture(t, dir, mode, moe)
				files, err := filepath.Glob(filepath.Join(dir, "case-*.safetensors"))
				if err != nil {
					t.Fatal(err)
				}
				if len(files) != len(queries) {
					t.Fatalf("fixture has %d case files, want %d", len(files), len(queries))
				}
				for i, file := range files {
					if filepath.Base(file) != fmt.Sprintf("case-%03d.safetensors", i) {
						t.Fatalf("missing or unexpected case file %s", file)
					}
				}
				mlxtest.Run(t, func(t *mlxtest.T) {
					if !mlx.GPUIsAvailable() {
						t.Fatal("feed-forward fixtures require a native GPU backend")
					}
					mlx.Scoped(func() {
						source := loadAttentionArrays(t, dir, "source.safetensors")
						defer source.Free()
						block, norm := referenceFeedForward(t, fixture, source)
						for i, query := range queries {
							mlx.Scoped(func() {
								file := fmt.Sprintf("case-%03d.safetensors", i)
								arrays := loadAttentionArrays(t, dir, file)
								defer arrays.Free()
								hidden := attentionArray(t, arrays, "hidden")
								branch := attentionArray(t, arrays, "branch")
								imported := attentionArray(t, arrays, "output")
								shape := []int{1, query, int(fixture.Config.HiddenSize)}
								for j, a := range []*mlx.Array{hidden, branch, imported} {
									if a.DType() != mlx.DTypeBFloat16 || !slices.Equal(a.Dims(), shape) {
										t.Fatalf("%s tensor %d: got %v/%v, want BF16/%v", file, j, a.DType(), a.Dims(), shape)
									}
								}
								// Use the unchanged native norm and MLP forwards at the layer's residual boundary.
								h := mlx.Add(hidden, branch)
								normed := norm.Forward(h, fixture.Config.RMSNormEps)
								native := mlx.Add(h, block.Forward(normed, &fixture.Config))
								requireAttentionEqual(t, name+"/"+file, imported, native)
								compared++
								t.Logf("%s Q%d: full output matches unchanged native feed-forward", file, query)
							})
						}
					})
				})
			})
		}
	}
	if compared != 48 {
		t.Fatalf("compared %d complete feed-forward outputs, want all 48", compared)
	}
	t.Logf("compared all %d complete feed-forward outputs", compared)
}
