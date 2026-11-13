package graph

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

func TestGraphMTPModelContract(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	if err := mlx.CheckInit(); err != nil {
		t.Fatal(err)
	}
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			root, d := tokenizerFixture(t, dir)
			d.Version, d.ContextLength = contract.MTPVersion, 32
			d.States = []contract.State{
				{Tensor: contract.Tensor{Name: "conv", DType: "BF16", Shape: []int{1, 1, 2}}, Init: "zero"},
				{Tensor: contract.Tensor{Name: "delta", DType: "F32", Shape: []int{1, 1, 1, 2}}, Init: "zero"},
			}
			d.Caches = []contract.Cache{{Name: "recurrent", Kind: "recurrent", Conv: "conv", Recurrent: "delta"}}
			export := func(name string, fn mlx.CompileFunc, args []*mlx.Array, outputs int) contract.Function {
				path := filepath.Join(dir, name)
				if err := mlx.ExportShapeless(path, fn, args...); err != nil {
					t.Fatal(err)
				}
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				l := addFixtureLayer(t, root, name, data, "application/vnd.ollama.image.graph")
				return contract.Function{File: name, SHA256: strings.TrimPrefix(l.Digest, "sha256:"), Shapeless: true, InputCount: len(args), OutputCount: outputs}
			}
			p := contract.Profile{
				QueryLength: 1, Shapeless: true,
				Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "weight", Name: "w"}, {Role: "state", Name: "conv"}, {Role: "state", Name: "delta"}},
				Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "state", Name: "conv"}, {Role: "state", Name: "delta"}},
			}
			target := func(in ...*mlx.Array) []*mlx.Array {
				hidden := in[2].TakeAxis(in[0].Squeeze(0), 0)
				rows := mlx.AddScalar(in[1].AsType(mlx.DTypeFloat32), 1).Reshape(-1, 1, 1, 1)
				convRows := mlx.Mul(mlx.FromValues([]float32{1, 1}, 1, 1, 1, 2), rows).AsType(mlx.DTypeBFloat16)
				deltaRows := convRows.AsType(mlx.DTypeFloat32).ExpandDims(1)
				conv := convRows.Slice(mlx.Slice(-1, mlx.End), mlx.Slice(), mlx.Slice(), mlx.Slice()).Squeeze(0)
				delta := deltaRows.Slice(mlx.Slice(-1, mlx.End), mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice()).Squeeze(0)
				return []*mlx.Array{hidden, conv, delta, mlx.Concatenate([]*mlx.Array{in[3].ExpandDims(0), convRows}, 0), mlx.Concatenate([]*mlx.Array{in[4].ExpandDims(0), deltaRows}, 0)}
			}
			args := []*mlx.Array{mlx.Zeros(mlx.DTypeInt32, 1, 3), mlx.Zeros(mlx.DTypeInt32, 3), mlx.Zeros(mlx.DTypeBFloat16, 3, 2), mlx.Zeros(mlx.DTypeBFloat16, 1, 1, 2), mlx.Zeros(mlx.DTypeFloat32, 1, 1, 1, 2)}
			ordinaryArgs := slices.Clone(args)
			ordinaryArgs[0], ordinaryArgs[1] = mlx.Zeros(mlx.DTypeInt32, 1, 1), mlx.Zeros(mlx.DTypeInt32, 1)
			f := export("mtp-ordinary.mlxfn", func(in ...*mlx.Array) []*mlx.Array { return target(in...)[:3] }, ordinaryArgs, 3)
			p.File, p.SHA256 = f.File, f.SHA256
			d.Forward = []contract.Profile{p}
			verify := p
			verify.File, verify.SHA256 = "", ""
			verify.QueryLength, verify.MinQueryLength, verify.MaxQueryLength = 3, 1, d.ContextLength
			verify.Outputs = append(slices.Clone(p.Outputs), contract.Port{Role: "boundary", Name: "conv"}, contract.Port{Role: "boundary", Name: "delta"})
			verifyFunction := export("mtp-verify.mlxfn", target, args, 5)
			verify.Program = &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2, 3, 4}, Call: &verifyFunction}}, Outputs: []int{5, 6, 7, 8, 9}}
			d.Verify = []contract.Profile{verify}
			f = export("mtp-head.mlxfn", func(in ...*mlx.Array) []*mlx.Array {
				return []*mlx.Array{in[0].ExpandDims(0).Matmul(in[1].Transpose(1, 0)).Squeeze(0)}
			}, []*mlx.Array{mlx.Zeros(mlx.DTypeBFloat16, 1, 2), args[2]}, 1)
			d.Head.File, d.Head.SHA256, d.Head.Shapeless = f.File, f.SHA256, true
			d.Head.MinQueryLength, d.Head.MaxQueryLength = 1, d.ContextLength
			axis := 2
			draft := &contract.Draft{Method: "mtp", Conditioning: "normalized_hidden", Caches: []contract.Cache{{Name: "draft", Kind: "kv", Key: "dk", Value: "dv"}}}
			dp := contract.Profile{
				QueryLength: 3, MinQueryLength: 1, MaxQueryLength: d.ContextLength, Shapeless: true,
				Inputs:  []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "positions", Name: "positions"}, {Role: "conditioning", Name: "hidden"}, {Role: "weight", Name: "w"}},
				Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}},
			}
			dargs := []*mlx.Array{args[0], args[1], mlx.Zeros(mlx.DTypeBFloat16, 3, 2), args[2]}
			for _, name := range []string{"dk", "dv"} {
				draft.States = append(draft.States, contract.State{Tensor: contract.Tensor{Name: name, DType: "F32", Shape: []int{1, 1, d.ContextLength, 1}}, HistoryAxis: &axis, Init: "zero"})
				dp.Inputs = append(dp.Inputs, contract.Port{Role: "state", Name: name}, contract.Port{Role: "history_write", Name: name}, contract.Port{Role: "history_positions", Name: name})
				dp.Outputs = append(dp.Outputs, contract.Port{Role: "state", Name: name})
				dargs = append(dargs, mlx.Zeros(mlx.DTypeFloat32, 1, 1, 3, 1), mlx.Zeros(mlx.DTypeInt32, 1), args[1])
			}
			f = export("mtp-draft.mlxfn", func(in ...*mlx.Array) []*mlx.Array {
				rows := in[1].AsType(mlx.DTypeFloat32).Reshape(1, 1, -1, 1)
				return []*mlx.Array{in[2].Add(in[3].TakeAxis(in[0].Squeeze(0), 0)), mlx.SliceUpdateDynamic(in[4], rows, in[5], 2), mlx.SliceUpdateDynamic(in[7], mlx.AddScalar(rows, 10), in[8], 2)}
			}, dargs, 3)
			dp.File, dp.SHA256 = f.File, f.SHA256
			draft.Forward, d.Draft = []contract.Profile{dp}, draft
			if err := d.Validate(d.NativeLibrarySHA256); err != nil {
				t.Fatalf("fixture admission: %v", err)
			}
			data, err := json.Marshal(d)
			if err != nil {
				t.Fatal(err)
			}
			addFixtureLayer(t, root, "graph.json", data, manifest.MediaTypeImageJSON)
			addFixtureLayer(t, root, "config.json", []byte(`{"architectures":["SerializedGraphModel"]}`), manifest.MediaTypeImageJSON)
			loaded, err := model.New(root)
			if err != nil {
				t.Fatalf("MTP constructor: %v", err)
			}
			m := loaded.(*Model)
			defer m.Close()
			sd, ok := loaded.(model.SelfDraft)
			if !ok || sd.SelfDraft() != nil {
				t.Fatal("inline draft must be exposed only after loading weights")
			}
			if err := m.LoadWeights(map[string]*mlx.Array{"w": mlx.FromValues([]float32{1, 0, 0, 1, 0, 0}, 3, 2).AsType(mlx.DTypeBFloat16)}); err != nil {
				t.Fatal(err)
			}
			dm := sd.SelfDraft()
			if dm == nil {
				t.Fatal("loaded graph has no inline draft")
			}
			owners, dc := m.NewCaches(), dm.NewCaches()
			for _, c := range append(slices.Clone(owners), dc...) {
				defer c.Free()
			}
			if _, ok := owners[0].(*cache.RecurrentCache); !ok {
				t.Fatal("target lacks concrete recurrent owner")
			}
			if _, ok := dc[0].(*cache.KVCache); !ok || dc[0] == owners[0] {
				t.Fatal("draft lacks independent concrete KV owner")
			}
			combined := append(slices.Clone(owners), dc...)
			if m.PrefillChunkSize(0, 3, combined) != 1 {
				t.Fatal("combined prefix owners changed ordinary prefill selection")
			}
			owners[0].PrepareSnapshots([]int{1, 2, 3})
			b := &batch.Batch{InputIDs: mlx.FromValues([]int32{0, 1, 0}, 1, 3), SeqOffsets: []int32{0}, SeqQueryLens: []int32{3}}
			hidden, aux := m.Forward(b, cache.Layers(combined))
			check := func(a *mlx.Array, shape []int, expected []float32) {
				if !slices.Equal(a.Dims(), shape) || !slices.Equal(mlx.Contiguous(a.AsType(mlx.DTypeFloat32), false).Floats(), expected) {
					t.Fatalf("output differs, shape=%v want=%v", a.Dims(), shape)
				}
			}
			check(hidden, []int{1, 3, 2}, []float32{1, 0, 0, 1, 1, 0})
			check(aux, []int{1, 3, 2}, []float32{1, 0, 0, 1, 1, 0})
			check(m.Unembed(hidden), []int{1, 3, 3}, []float32{1, 0, 0, 0, 1, 0, 1, 0, 0})
			b.Hidden, b.InputIDs = hidden, mlx.FromValues([]int32{1, 0, 1}, 1, 3)
			dh, da := dm.Forward(b, cache.Layers(owners), cache.Layers(dc))
			check(dh, []int{1, 3, 2}, []float32{1, 1, 1, 1, 1, 1})
			check(da, []int{1, 3, 2}, []float32{1, 1, 1, 1, 1, 1})
			check(dm.Unembed(dh), []int{1, 3, 3}, []float32{1, 1, 0, 1, 1, 0, 1, 1, 0})
			if owners[0].Offset() != 3 || dc[0].Offset() != 3 {
				t.Fatal("target/draft offsets must advance exactly once")
			}
			snapshots := owners[0].TakeSnapshots()
			if len(snapshots) != 3 {
				t.Fatal("missing interior snapshots")
			}
			for _, s := range snapshots {
				if s == nil {
					t.Fatal("missing snapshot")
				}
				defer s.Close()
			}
			if !owners[0].Restore(snapshots[0], 1) || dc[0].Offset() != 3 {
				t.Fatal("target restore changed independent draft cache")
			}
			check(owners[0].State()[0], []int{1, 1, 2}, []float32{1, 1})
			b = &batch.Batch{InputIDs: mlx.FromValues([]int32{2}, 1, 1), SeqOffsets: []int32{1}, SeqQueryLens: []int32{1}}
			hidden, _ = m.Forward(b, cache.Layers(owners))
			check(hidden, []int{1, 1, 2}, []float32{0, 0})
			check(owners[0].State()[0], []int{1, 1, 2}, []float32{2, 2})
		})
	})
}
