package qwen3_5

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/cache"
	modelpkg "github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// This fixture is produced by the separate Go author, not the serving schema.
type attentionImportFixture struct {
	Version    int
	Config     json.RawMessage
	ShiftNorms bool `json:"shift_norms"`
	Variants   []attentionImportVariant
}

type attentionImportVariant struct {
	Mode         string
	SourceFile   string               `json:"source_file"`
	PreparedFile string               `json:"prepared_file"`
	NativePlan   *attentionNativePlan `json:"native_plan"`
	Projections  []struct {
		Name        string
		Weight      string
		Scale       string
		GlobalScale string `json:"global_scale"`
		Mode        string
		GroupSize   int `json:"group_size"`
		Bits        int
	}
	Norms struct {
		QSource string `json:"q_source"`
		KSource string `json:"k_source"`
	}
	Stages   []struct{ Inputs, Outputs []string }
	Families []struct {
		Query       int
		PreArchive  string `json:"pre_archive"`
		PostArchive string `json:"post_archive"`
	}
	Cases []attentionImportCase
}

type attentionImportCase struct {
	Name        string
	Query       int
	History     int
	FamilyQuery int    `json:"family_query"`
	ArraysFile  string `json:"arrays_file"`
	Hidden      string
	Position    string
	KHistory    string `json:"k_history"`
	VHistory    string `json:"v_history"`
}

func loadAttentionArrays(t *mlxtest.T, root, file string) *mlx.SafetensorsFile {
	t.Helper()
	arrays, err := mlx.LoadSafetensorsNative(filepath.Join(root, file))
	if err != nil {
		t.Fatal(err)
	}
	return arrays
}

func attentionArray(t *mlxtest.T, arrays *mlx.SafetensorsFile, name string) *mlx.Array {
	t.Helper()
	a := arrays.Get(name)
	if a == nil {
		t.Fatalf("missing fixture tensor %s", name)
	}
	return a
}

func referenceAttention(t *mlxtest.T, v attentionImportVariant, cfg *Config, source *mlx.SafetensorsFile, shifted bool) *FullAttention {
	t.Helper()
	linears := make(map[string]nn.LinearLayer)
	for _, p := range v.Projections {
		tensors := map[string]*mlx.Array{"p.weight": attentionArray(t, source, p.Weight)}
		if p.Scale != "" {
			tensors["p.weight_scale"] = attentionArray(t, source, p.Scale)
		}
		if p.GlobalScale != "" {
			tensors["p.weight.global_scale"] = attentionArray(t, source, p.GlobalScale)
		}
		linears[p.Name] = modelpkg.MakeLinearLayer(tensors, "p", p.GroupSize, p.Bits, p.Mode, nil)
		if q, ok := linears[p.Name].(*nn.QuantizedLinear); ok && q.GlobalScale != nil {
			mlx.Eval(q.GlobalScale)
		}
	}
	norm := func(name string) *nn.RMSNorm {
		w := attentionArray(t, source, name)
		if shifted {
			w = mlx.AddScalar(w, 1)
		}
		mlx.Eval(w)
		return nn.NewRMSNorm(w, cfg.RMSNormEps)
	}
	return &FullAttention{
		QProj: linears["q"], KProj: linears["k"], VProj: linears["v"], OProj: linears["o"],
		QNorm: norm(v.Norms.QSource), KNorm: norm(v.Norms.KSource),
	}
}

func TestImportedAttentionBoundary(t *testing.T) {
	root := os.Getenv("OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT")
	if root == "" {
		t.Skip("set OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT to an exported fixture")
	}
	data, err := os.ReadFile(filepath.Join(root, "attention-fixture.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fixture attentionImportFixture
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	if fixture.Version != 1 || len(fixture.Variants) != 3 {
		t.Fatal("incomplete attention fixture")
	}
	var cfg Config
	if err := json.Unmarshal(fixture.Config, &cfg); err != nil {
		t.Fatal(err)
	}
	var computed struct {
		Scale   float32
		RopeDim int32 `json:"rope_dim"`
	}
	if err := json.Unmarshal(fixture.Config, &computed); err != nil {
		t.Fatal(err)
	}
	cfg.Scale, cfg.RopeDim = computed.Scale, computed.RopeDim
	for _, variant := range fixture.Variants {
		for _, mode := range []string{"raw", "fixed", "shapeless"} {
			t.Run(variant.Mode+"/"+mode, func(t *testing.T) {
				mlxtest.Run(t, func(t *mlxtest.T) {
					source := loadAttentionArrays(t, root, variant.SourceFile)
					defer source.Free()
					prepared := loadAttentionArrays(t, root, variant.PreparedFile)
					defer prepared.Free()
					ref := referenceAttention(t, variant, &cfg, source, fixture.ShiftNorms)
					if len(variant.Stages) != 2 || len(variant.Cases) != 8 {
						t.Fatal("incomplete stages or cases")
					}
					static := make(map[string]*mlx.Array)
					for _, stage := range variant.Stages {
						for _, name := range stage.Inputs {
							if key, ok := strings.CutPrefix(name, "weight:"); ok {
								static[name] = attentionArray(t, source, key)
							} else if key, ok := strings.CutPrefix(name, "prepared:"); ok {
								static[name] = attentionArray(t, prepared, key)
							}
						}
					}
					for _, a := range static {
						mlx.Eval(a)
					}
					functions := make(map[int][2]*mlx.Function)
					for _, family := range variant.Families {
						var pair [2]*mlx.Function
						for i, file := range []string{family.PreArchive, family.PostArchive} {
							fn, err := mlx.Import(filepath.Join(root, file))
							if err != nil {
								t.Fatal(err)
							}
							defer fn.Close()
							if mode == "fixed" {
								err = fn.CompileFixed()
							} else if mode == "shapeless" {
								err = fn.Compile()
							}
							if err != nil {
								t.Fatal(err)
							}
							pair[i] = fn
						}
						functions[family.Query] = pair
					}
					call := func(fn *mlx.Function, names []string, dynamic map[string]*mlx.Array) []*mlx.Array {
						args := make([]*mlx.Array, len(names))
						for i, name := range names {
							args[i] = dynamic[name]
							if args[i] == nil {
								args[i] = static[name]
							}
							if args[i] == nil {
								t.Fatalf("unbound operand %s", name)
							}
						}
						var out []*mlx.Array
						var err error
						if mode == "raw" {
							out, err = fn.Call(args...)
						} else {
							out, err = fn.CallCompiled(args...)
						}
						if err != nil {
							t.Fatal(err)
						}
						return out
					}
					for pass := range 2 {
						for _, c := range variant.Cases {
							func() {
								label := fmt.Sprintf("%s-%s-%s-pass%d", variant.Mode, mode, c.Name, pass)
								inputs := loadAttentionArrays(t, root, c.ArraysFile)
								defer inputs.Free()
								x, pos := attentionArray(t, inputs, c.Hidden), attentionArray(t, inputs, c.Position)
								k, v := attentionArray(t, inputs, c.KHistory), attentionArray(t, inputs, c.VHistory)
								mlx.Eval(x, pos, k, v)
								owner := &countedAttentionCache{KVCache: cache.NewKVCache()}
								native := &countedAttentionCache{KVCache: cache.NewKVCache()}
								defer owner.Free()
								defer native.Free()
								if c.History > 0 {
									for _, seed := range []*cache.KVCache{owner.KVCache, native.KVCache} {
										h := seed.Update(attentionBatch(0, c.History), k, v)
										mlx.Eval(h.K(), h.V())
									}
								}
								b := attentionBatch(c.History, c.Query)
								want := ref.Forward(x, b, native, pos, 1, int32(c.Query), &cfg, nil, nil)
								if observeAttentionBoundary != nil {
									if err := observeAttentionBoundary(label+"-native", []*mlx.Array{want, native.history.K(), native.history.V()}); err != nil {
										t.Fatal(err)
									}
								}
								fns := functions[c.FamilyQuery]
								pre := call(fns[0], variant.Stages[0].Inputs, map[string]*mlx.Array{"hidden": x, "position": pos})
								if len(pre) != 4 || owner.Offset() != c.History || owner.writes != 0 {
									t.Fatalf("%s: pre altered owner or output count", label)
								}
								history := owner.Update(b, pre[1], pre[2])
								dynamic := make(map[string]*mlx.Array)
								for i, a := range []*mlx.Array{pre[0], pre[3], history.K(), history.V()} {
									dynamic[variant.Stages[1].Inputs[i]] = a
								}
								post := call(fns[1], variant.Stages[1].Inputs, dynamic)
								if len(post) != 1 {
									t.Fatal("incorrect post output count")
								}
								if observeAttentionBoundary != nil {
									if err := observeAttentionBoundary(label+"-import", []*mlx.Array{post[0], history.K(), history.V()}); err != nil {
										t.Fatal(err)
									}
								}
								requireAttentionEqual(t, label+" hidden", post[0], want)
								requireAttentionEqual(t, label+" K", history.K(), native.history.K())
								requireAttentionEqual(t, label+" V", history.V(), native.history.V())
								if owner.writes != 1 || native.writes != 1 || owner.Offset() != c.History+c.Query || owner.Offset() != native.Offset() {
									t.Fatalf("%s: owner did not advance once", label)
								}
								t.Logf("exact attention arrays=3 mode=%s case=%s pass=%d", mode, c.Name, pass)
							}()
						}
					}
				})
			})
		}
	}
}
