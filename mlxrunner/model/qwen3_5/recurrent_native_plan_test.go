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
	"github.com/ollama/ollama/mlxrunner/cache"
	modelpkg "github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Only retained sources and inputs reach the original Forward; leaf results are expectations.
type recurrentNativeFixture struct {
	Version  int
	Layer    int
	Variants []recurrentNativeVariant
}

type recurrentNativeVariant struct {
	Mode          string
	Config        Config
	SourceFile    string                  `json:"source_file"`
	SourceTensors []recurrentNativeTensor `json:"source_tensors"`
	Projections   []recurrentNativeProjection
	Cases         []recurrentNativeCase
}

type recurrentNativeTensor struct {
	Name  string
	Shape []int
	DType string
}

type recurrentNativeProjection struct {
	Name         string
	Weight       string
	Scale        string
	GlobalScale  string `json:"global_scale"`
	Mode         string
	GroupSize    int `json:"group_size"`
	Bits         int
	LogicalShape []int `json:"logical_shape"`
}

type recurrentNativeCase struct {
	Name       string
	Query      int
	Capture    bool
	Branch     string
	ArraysFile string `json:"arrays_file"`
}

type recurrentNativeCoverage struct {
	cases, interiors, snapshots int
}

func readRecurrentNativeFixture(t *testing.T, root string) recurrentNativeFixture {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(root, "recurrent-fixture.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fixture recurrentNativeFixture
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	if fixture.Version != 1 || fixture.Layer != 0 || len(fixture.Variants) != 4 {
		t.Fatal("incomplete recurrent fixture: require version 1, layer 0, four variants")
	}
	modes := map[string]bool{"bf16": false, "mxfp8": false, "nvfp4": false, "bf16-fast": false}
	for _, v := range fixture.Variants {
		seen, ok := modes[v.Mode]
		if !ok || seen {
			t.Fatalf("unexpected or duplicate recurrent variant %q", v.Mode)
		}
		modes[v.Mode] = true
		cfg := v.Config
		geometry := []int32{cfg.LinearNumKeyHeads, cfg.LinearNumValueHeads, cfg.LinearKeyHeadDim, cfg.LinearValueHeadDim}
		wantGeometry := []int32{1, 3, 32, 16}
		if v.Mode == "bf16-fast" {
			wantGeometry = []int32{16, 16, 128, 128}
		}
		if !slices.Equal(geometry, wantGeometry) || cfg.HiddenSize != 32 || cfg.LinearConvKernelDim != 4 || cfg.RMSNormEps != 1e-6 || cfg.PreciseGatedDeltaDecay {
			t.Fatalf("%s: unexpected recurrent configuration", v.Mode)
		}
		if len(v.Projections) != 5 || len(v.SourceTensors) == 0 {
			t.Fatalf("%s: incomplete physical source catalog", v.Mode)
		}
		want := make(map[string]recurrentNativeCase)
		add := func(query int, capture bool, branch string) {
			name := fmt.Sprintf("q%d_capture_%t", query, capture)
			want[name] = recurrentNativeCase{Name: name, Query: query, Capture: capture, Branch: branch}
		}
		if v.Mode == "bf16-fast" {
			add(16, false, "fast")
			add(17, false, "fast")
		} else {
			for query := 1; query <= 11; query++ {
				add(query, false, "short")
				if query > 1 {
					add(query, true, "short")
				}
			}
			add(12, false, "custom")
			add(13, false, "custom")
			add(13, true, "dense")
			add(16, false, "custom")
		}
		if len(v.Cases) != len(want) {
			t.Fatalf("%s: cases=%d, want %d", v.Mode, len(v.Cases), len(want))
		}
		files := []string{v.SourceFile}
		for _, c := range v.Cases {
			expected, ok := want[c.Name]
			if !ok || c.Query != expected.Query || c.Capture != expected.Capture || c.Branch != expected.Branch {
				t.Fatalf("%s: missing, duplicate or altered case %q", v.Mode, c.Name)
			}
			delete(want, c.Name)
			files = append(files, c.ArraysFile)
		}
		for _, file := range files {
			if !filepath.IsLocal(file) {
				t.Fatalf("%s: invalid fixture file %q", v.Mode, file)
			}
			info, err := os.Stat(filepath.Join(root, file))
			if err != nil {
				t.Fatal(err)
			}
			if !info.Mode().IsRegular() || info.Size() == 0 {
				t.Fatalf("%s: empty or nonregular fixture file %q", v.Mode, file)
			}
		}
	}
	return fixture
}

func requireRecurrentNativeShape(t *mlxtest.T, name string, a *mlx.Array, dtype mlx.DType, shape ...int) {
	t.Helper()
	if a == nil || a.DType() != dtype || !slices.Equal(a.Dims(), shape) {
		t.Fatalf("%s: expected dtype=%v shape=%v", name, dtype, shape)
	}
	n := 1
	for _, dim := range shape {
		n *= dim
	}
	if a.Size() != n {
		t.Fatalf("%s: size=%d, want %d", name, a.Size(), n)
	}
}

func referenceRecurrentNative(t *mlxtest.T, v recurrentNativeVariant, source *mlx.SafetensorsFile) *GatedDeltaNet {
	t.Helper()
	const prefix = "model.language_model.layers.0.linear_attn."
	cfg := &v.Config
	dtypes := map[string]mlx.DType{"BF16": mlx.DTypeBFloat16, "F32": mlx.DTypeFloat32, "U32": mlx.DTypeUint32, "U8": mlx.DTypeUint8}
	catalog := make(map[string]*mlx.Array)
	for _, spec := range v.SourceTensors {
		dtype, ok := dtypes[spec.DType]
		if !ok || spec.Name == "" || catalog[spec.Name] != nil {
			t.Fatalf("%s: invalid source tensor %q", v.Mode, spec.Name)
		}
		a := attentionArray(t, source, spec.Name)
		requireRecurrentNativeShape(t, spec.Name, a, dtype, spec.Shape...)
		catalog[spec.Name] = a
	}
	get := func(name string) *mlx.Array {
		a := catalog[name]
		if a == nil {
			t.Fatalf("%s: missing declared source %s", v.Mode, name)
		}
		return a
	}
	keyDim := int(cfg.LinearNumKeyHeads * cfg.LinearKeyHeadDim)
	valueDim := int(cfg.LinearNumValueHeads * cfg.LinearValueHeadDim)
	channels := 2*keyDim + valueDim
	shapes := map[string][]int{
		"in_proj_qkv": {channels, int(cfg.HiddenSize)},
		"in_proj_z":   {valueDim, int(cfg.HiddenSize)},
		"in_proj_b":   {int(cfg.LinearNumValueHeads), int(cfg.HiddenSize)},
		"in_proj_a":   {int(cfg.LinearNumValueHeads), int(cfg.HiddenSize)},
		"out_proj":    {int(cfg.HiddenSize), valueDim},
	}
	linears := make(map[string]nn.LinearLayer)
	for _, p := range v.Projections {
		shape, ok := shapes[p.Name]
		if !ok || linears[p.Name] != nil || !slices.Equal(p.LogicalShape, shape) || p.Weight != prefix+p.Name+".weight" {
			t.Fatalf("%s: invalid projection %q", v.Mode, p.Name)
		}
		mode := ""
		if (v.Mode == "mxfp8" || v.Mode == "nvfp4") && (p.Name == "in_proj_qkv" || p.Name == "in_proj_z" || v.Mode == "nvfp4" && p.Name == "out_proj") {
			mode = v.Mode
		}
		if p.Mode != mode || (mode == "" && (p.Scale != "" || p.GlobalScale != "" || p.Bits != 0 || p.GroupSize != 0)) ||
			(mode == "mxfp8" && (p.Scale == "" || p.GlobalScale != "" || p.Bits != 8 || p.GroupSize != 32)) ||
			(mode == "nvfp4" && (p.Scale == "" || p.GlobalScale == "" || p.Bits != 4 || p.GroupSize != 16)) {
			t.Fatalf("%s/%s: unexpected physical quantization", v.Mode, p.Name)
		}
		tensors := map[string]*mlx.Array{"p.weight": get(p.Weight)}
		if p.Scale != "" {
			tensors["p.weight_scale"] = get(p.Scale)
		}
		if p.GlobalScale != "" {
			tensors["p.weight.global_scale"] = get(p.GlobalScale)
		}
		// MakeLinearLayer uses ReadGlobalScale's original F32/flatten/multiply conversion.
		linears[p.Name] = modelpkg.MakeLinearLayer(tensors, "p", p.GroupSize, p.Bits, p.Mode, nil)
	}
	qkvz, ba, err := packGatedDeltaProjections(linears["in_proj_qkv"], linears["in_proj_z"], linears["in_proj_b"], linears["in_proj_a"], nil, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	conv := get(prefix + "conv1d.weight")
	requireRecurrentNativeShape(t, "source conv", conv, mlx.DTypeBFloat16, channels, 1, int(cfg.LinearConvKernelDim))
	norm, dt, aLog := get(prefix+"norm.weight"), get(prefix+"dt_bias"), get(prefix+"A_log")
	requireRecurrentNativeShape(t, "source norm", norm, mlx.DTypeFloat32, int(cfg.LinearValueHeadDim))
	requireRecurrentNativeShape(t, "source dt_bias", dt, mlx.DTypeBFloat16, int(cfg.LinearNumValueHeads))
	requireRecurrentNativeShape(t, "source A_log", aLog, mlx.DTypeFloat32, int(cfg.LinearNumValueHeads))
	ref := &GatedDeltaNet{
		InProjQKVZ: qkvz, InProjBA: ba, OutProj: linears["out_proj"],
		Conv1D:     nn.NewConv1d(mlx.ExpandDims(sanitizeConvWeight(conv), 2), nil, 1, 0, 1, int32(channels)),
		NormWeight: norm, DtBias: dt, ALog: aLog, AExp: mlx.Exp(aLog.AsType(mlx.DTypeFloat32)),
	}
	roots := []*mlx.Array{ref.Conv1D.Weight, ref.NormWeight, ref.DtBias, ref.AExp}
	for _, layer := range []nn.LinearLayer{ref.InProjQKVZ, ref.InProjBA, ref.OutProj} {
		switch l := layer.(type) {
		case *nn.Linear:
			roots = append(roots, l.Weight)
		case *nn.QuantizedLinear:
			roots = append(roots, l.Weight, l.Scales)
			if l.GlobalScale != nil {
				roots = append(roots, l.GlobalScale)
			}
		default:
			t.Fatalf("unexpected native projection %T", layer)
		}
	}
	mlx.Eval(roots...)
	return ref
}

func compareRecurrentNativeCase(t *mlxtest.T, root string, v recurrentNativeVariant, c recurrentNativeCase, ref *GatedDeltaNet, coverage *recurrentNativeCoverage) {
	t.Helper()
	label := v.Mode + "/" + c.Name
	cfg := &v.Config
	h, tail := int(cfg.HiddenSize), int(cfg.LinearConvKernelDim-1)
	hv, dv, dk := int(cfg.LinearNumValueHeads), int(cfg.LinearValueHeadDim), int(cfg.LinearKeyHeadDim)
	channels := 2*int(cfg.LinearNumKeyHeads)*dk + hv*dv
	arrays := loadAttentionArrays(t, root, c.ArraysFile)
	defer arrays.Free()
	get := func(name string, dtype mlx.DType, shape ...int) *mlx.Array {
		a := attentionArray(t, arrays, name)
		requireRecurrentNativeShape(t, label+"/"+name, a, dtype, shape...)
		return a
	}
	x := get("hidden", mlx.DTypeBFloat16, 1, c.Query, h)
	conv := get("conv", mlx.DTypeBFloat16, 1, tail, channels)
	state := get("state", mlx.DTypeFloat32, 1, hv, dv, dk)
	output := get("output", mlx.DTypeBFloat16, 1, c.Query, h)
	final := get("next_state", mlx.DTypeFloat32, 1, hv, dv, dk)
	concat := get("concat", mlx.DTypeBFloat16, 1, tail+c.Query, channels)
	for _, name := range []string{"qkv", "activated"} {
		get(name, mlx.DTypeBFloat16, 1, c.Query, channels)
	}
	get("ba", mlx.DTypeBFloat16, 1, c.Query, 2*hv)
	get("z", mlx.DTypeBFloat16, 1, c.Query, hv, dv)
	get("y", mlx.DTypeBFloat16, 1, c.Query, hv, dv)
	interiors := make([]*mlx.Array, 0)
	if c.Capture {
		for i := 1; i < c.Query; i++ {
			interiors = append(interiors, get(fmt.Sprintf("interior.%d", i), mlx.DTypeFloat32, 1, hv, dv, dk))
		}
	}
	newOwner := func() *cache.RecurrentCache {
		return cache.NewRecurrentCache(int32(tail), int32(channels), int32(hv), int32(dv), int32(dk))
	}
	owner := newOwner()
	defer func() {
		for _, snapshot := range owner.TakeSnapshots() {
			if snapshot != nil {
				snapshot.Close()
			}
		}
		owner.Free()
	}()
	const start = 1
	// Seed through the normal writer, never from a candidate-produced state.
	owner.Put(attentionBatch(0, start), []*mlx.Array{conv}, []*mlx.Array{state})
	if owner.Offset() != start {
		t.Fatalf("%s: seed offset=%d", label, owner.Offset())
	}
	offsets := []int{start}
	var splits []int
	for i := range interiors {
		splits = append(splits, i+1)
		offsets = append(offsets, start+i+1)
	}
	offsets = append(offsets, start+c.Query)
	owner.PrepareSnapshots(offsets)
	if !slices.Equal(owner.SnapshotSplits(c.Query), splits) {
		t.Fatalf("%s: snapshot splits differ", label)
	}
	mlx.Eval(x, conv, state)
	got := ref.Forward(x, attentionBatch(start, c.Query), owner, 1, int32(c.Query), cfg)
	if owner.Offset() != start+c.Query {
		t.Fatalf("%s: final offset=%d, want %d", label, owner.Offset(), start+c.Query)
	}
	snapshots := owner.TakeSnapshots()
	defer func() {
		for _, snapshot := range snapshots {
			if snapshot != nil {
				snapshot.Close()
			}
		}
	}()
	if len(snapshots) != len(offsets) || len(owner.TakeSnapshots()) != 0 || len(owner.SnapshotSplits(c.Query)) != 0 {
		t.Fatalf("%s: incomplete or undrained snapshot schedule", label)
	}
	// The candidate concat is comparison-only, including each boundary's conv tail.
	wantConv := func(relative int) *mlx.Array {
		return mlx.SliceStartStop(concat, []int32{0, int32(relative), 0}, []int32{1, int32(relative + tail), int32(channels)})
	}
	requireAttentionEqual(t, label+"/output", got, output)
	live := owner.State()
	if len(live) != 2 {
		t.Fatalf("%s: live state count=%d", label, len(live))
	}
	requireAttentionEqual(t, label+"/final-conv", live[0], wantConv(c.Query))
	requireAttentionEqual(t, label+"/final-delta", live[1], final)
	for i, snapshot := range snapshots {
		mlx.Scoped(func() {
			if snapshot == nil {
				t.Fatalf("%s: missing snapshot at %d", label, offsets[i])
			}
			restored := newOwner()
			defer restored.Free()
			if !restored.Restore(snapshot, offsets[i]) || restored.Offset() != offsets[i] {
				t.Fatalf("%s: restore failed at %d", label, offsets[i])
			}
			relative := offsets[i] - start
			wantState, wantTail := final, wantConv(relative)
			switch relative {
			case 0:
				wantState, wantTail = state, conv
			case c.Query:
			default:
				wantState = interiors[relative-1]
			}
			pair := restored.State()
			if len(pair) != 2 {
				t.Fatalf("%s: restored state count=%d", label, len(pair))
			}
			requireAttentionEqual(t, fmt.Sprintf("%s/boundary%d-conv", label, relative), pair[0], wantTail)
			requireAttentionEqual(t, fmt.Sprintf("%s/boundary%d-delta", label, relative), pair[1], wantState)
			coverage.snapshots++
			if relative > 0 && relative < c.Query {
				coverage.interiors++
			}
		})
	}
	coverage.cases++
	t.Logf("exact original Forward case=%s output=1 final_states=2 interior_snapshots=%d restored_snapshots=%d", label, len(interiors), len(snapshots))
}

func TestNativeRecurrentPlanBoundary(t *testing.T) {
	root, enabled := os.LookupEnv("OLLAMA_GRAPH_RECURRENT_FIXTURE_INPUT")
	if !enabled {
		t.Skip("set OLLAMA_GRAPH_RECURRENT_FIXTURE_INPUT to a complete retained recurrent fixture")
	}
	if root == "" {
		t.Fatal("OLLAMA_GRAPH_RECURRENT_FIXTURE_INPUT is set but empty")
	}
	fixture := readRecurrentNativeFixture(t, root)
	var coverage recurrentNativeCoverage
	defer func() {
		// An enabled fixture must fail even if mlxtest's backend setup skips.
		if coverage != (recurrentNativeCoverage{cases: 77, interiors: 201, snapshots: 355}) {
			t.Errorf("incomplete independent recurrent coverage: cases=%d/77 interiors=%d/201 snapshots=%d/355", coverage.cases, coverage.interiors, coverage.snapshots)
		}
	}()
	mlxtest.Run(t, func(t *mlxtest.T) {
		for _, v := range fixture.Variants {
			mlx.Scoped(func() {
				if v.Mode == "bf16-fast" && !mlx.MetalIsAvailable() {
					t.Fatal("bf16-fast fixture requires the original Metal fast path")
				}
				source := loadAttentionArrays(t, root, v.SourceFile)
				defer source.Free()
				ref := referenceRecurrentNative(t, v, source)
				for _, c := range v.Cases {
					mlx.Scoped(func() {
						compareRecurrentNativeCase(t, root, v, c, ref, &coverage)
					})
				}
			})
		}
		t.Logf("independent recurrent parity: cases=%d interiors=%d restored_snapshots=%d", coverage.cases, coverage.interiors, coverage.snapshots)
	})
}
