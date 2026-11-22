package graph

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	contract "github.com/ollama/ollama/model/graph"
)

func TestBoundRecurrentReadWriteOrder(t *testing.T) {
	x := newRecurrentTestFixture(t, 1, nil)
	if err := x.bind(); err != nil {
		t.Fatalf("bind recurrent program: %v", err)
	}
	out, err := x.call()
	if err != nil || len(out) != 1 || out[0] != x.projected {
		t.Fatalf("recurrent forward failed: %v", err)
	}
	want := []string{"before", "get", "splits", "conv", "slice:window:1:3", "short:1", "after", "splits", "put", "residual"}
	if !slices.Equal(x.events, want) {
		t.Fatalf("Get/compute/Put ordering: %v, want %v", x.events, want)
	}
	if x.owner.gets != 1 || x.owner.puts != 1 || x.owner.position != 1 || len(x.owner.writtenConv) != 1 || !slices.Equal(x.owner.writtenDelta, x.ends) {
		t.Fatal("owner did not receive the final boundaries exactly once")
	}
	if got := x.arrays[x.owner.writtenConv[0]].name; got != "window[1:3]" {
		t.Fatalf("conv boundary = %s", got)
	}
}

func TestBoundRecurrentSchedules(t *testing.T) {
	for _, tc := range []struct {
		name   string
		query  int
		splits []int
		work   []string
		conv   []string
	}{
		{"short", 3, nil, []string{"slice:window:3:5", "contiguous:window[3:5]", "short:3"}, []string{"copy:window[3:5]"}},
		{"capture", 3, []int{1, 2}, []string{"slice:window:1:3", "contiguous:window[1:3]", "slice:window:2:4", "contiguous:window[2:4]", "slice:window:3:5", "contiguous:window[3:5]", "capture:3"}, []string{"copy:window[1:3]", "copy:window[2:4]", "copy:window[3:5]"}},
		{"long", 5, nil, []string{"slice:window:5:7", "contiguous:window[5:7]", "prepare:5", "length:5", "long:5"}, []string{"copy:window[5:7]"}},
		{"fast", 9, nil, []string{"slice:window:9:11", "contiguous:window[9:11]", "prepare:9", "fast:9"}, []string{"copy:window[9:11]"}},
		{"sparse", 9, []int{2, 7}, []string{"slice:window:2:4", "contiguous:window[2:4]", "slice:window:7:9", "contiguous:window[7:9]", "slice:window:9:11", "contiguous:window[9:11]", "slice:activated:0:2", "slice:ba:0:2", "short:2", "slice:activated:2:7", "slice:ba:2:7", "prepare:5", "length:5", "long:5", "slice:activated:7:9", "slice:ba:7:9", "short:2", "concat:3"}, []string{"copy:window[2:4]", "copy:window[7:9]", "copy:window[9:11]"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := newRecurrentTestFixture(t, tc.query, tc.splits)
			if err := x.bind(); err != nil {
				t.Fatal(err)
			}
			out, err := x.call()
			if err != nil || len(out) != 1 || out[0] != x.projected {
				t.Fatalf("scheduled recurrent call: %v", err)
			}
			want := append([]string{"before", "get", "splits", "conv"}, tc.work...)
			want = append(want, "after", "splits", "put", "residual")
			if !slices.Equal(x.events, want) {
				t.Fatalf("schedule events: %v, want %v", x.events, want)
			}
			var got []string
			for _, a := range x.owner.writtenConv {
				got = append(got, x.arrays[a].name)
			}
			if !slices.Equal(got, tc.conv) || !slices.Equal(x.owner.writtenDelta, x.ends) || x.owner.puts != 1 || x.owner.position != tc.query {
				t.Fatal("boundary identities/order or publication differs")
			}
		})
	}
}

func TestBoundRecurrentDenseLong(t *testing.T) {
	x := newRecurrentTestFixture(t, 5, []int{1, 2, 3, 4})
	row := x.functions["row"]
	x.functions["row"] = func(in ...*mlx.Array) ([]*mlx.Array, error) {
		out, err := row(in...)
		if err == nil {
			m := x.arrays[out[0]]
			m.dtype = mlx.DTypeFloat32
			x.arrays[out[0]] = m
		}
		return out, err
	}
	if err := x.bind(); err != nil {
		t.Fatal(err)
	}
	out, err := x.call()
	if err != nil || len(out) != 1 || out[0] != x.projected {
		t.Fatalf("dense long call: %v", err)
	}
	want := []string{"before", "get", "splits", "conv", "slice:window:1:3", "contiguous:window[1:3]", "slice:window:2:4", "contiguous:window[2:4]", "slice:window:3:5", "contiguous:window[3:5]", "slice:window:4:6", "contiguous:window[4:6]", "slice:window:5:7", "contiguous:window[5:7]", "prepare:5"}
	for row := range 5 {
		for _, name := range []string{"q", "k", "v", "g", "beta"} {
			want = append(want, fmt.Sprintf("slice:%s:%d:%d", name, row, row+1))
		}
		want = append(want, "row:1")
	}
	want = append(want, "concat:5", "cast", "after", "splits", "put", "residual")
	if !slices.Equal(x.events, want) {
		t.Fatalf("dense events: %v, want %v", x.events, want)
	}
	if len(x.owner.writtenConv) != 5 || !slices.Equal(x.owner.writtenDelta, x.ends) || x.owner.writtenDelta[4] != x.lastState {
		t.Fatal("dense states were packed, reordered, or lost")
	}
}

func TestNativeRegionRecurrentPreflight(t *testing.T) {
	recurrentTestNativeState(t)
	states := []contract.State{
		{Tensor: contract.Tensor{Name: "conv", DType: "BF16", Shape: []int{1, 2, 8}}},
		{Tensor: contract.Tensor{Name: "delta", DType: "F32", Shape: []int{1, 2, 2, 2}}},
		{Tensor: contract.Tensor{Name: "k", DType: "BF16", Shape: []int{1, 1, 32, 2}}},
		{Tensor: contract.Tensor{Name: "v", DType: "BF16", Shape: []int{1, 1, 32, 2}}},
	}
	declared := []contract.Cache{{Name: "r", Kind: "recurrent", Conv: "conv", Recurrent: "delta"}, {Name: "kv", Kind: "kv", Key: "k", Value: "v"}}
	f := contract.Function{File: "identity.mlxfn", InputCount: 1, OutputCount: 1, Compile: "raw"}
	profile := contract.Profile{QueryLength: 1, MinQueryLength: 1, MaxQueryLength: 32, Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}}, Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0}, Call: &f}}, Outputs: []int{1}}}
	m := &Model{descriptor: contract.Descriptor{ContextLength: 32}, calls: map[string]arrayCall{f.File: func(...*mlx.Array) ([]*mlx.Array, error) { panic("preflight executed a numerical call") }}}
	r, err := m.bindNativeRegion([]contract.Profile{profile}, states, declared, nil)
	if err != nil {
		t.Fatalf("mixed recurrent region binding: %v", err)
	}
	recurrent, kv := cache.NewRecurrentCache(2, 8, 2, 2, 2), cache.NewKVCache()
	b := &batch.Batch{SeqOffsets: []int32{0}, SeqQueryLens: []int32{3}}
	owners := []cache.Cache{recurrent, kv}
	p, err := r.selectProgram(b, owners, 0, 3)
	if err != nil || p == nil {
		t.Fatalf("mixed owner selection: %v", err)
	}
	for _, tc := range []struct {
		name     string
		owners   []cache.Cache
		position int
		want     string
	}{
		{"last-kind", []cache.Cache{recurrent, cache.NewRecurrentCache(2, 8, 2, 2, 2)}, 0, "owner/offset mismatch"},
		{"last-nil", []cache.Cache{recurrent, (*cache.KVCache)(nil)}, 0, "owner/offset mismatch"},
		{"first-kind", []cache.Cache{kv, kv}, 0, "owner/offset mismatch"},
		{"offset", owners, 1, "owner/offset mismatch"},
		{"count", owners[:1], 0, "count mismatch"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := r.selectProgram(b, tc.owners, tc.position, 3)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("preflight rejection: %v", err)
			}
			for _, a := range recurrent.State() {
				if a != nil {
					t.Fatal("preflight initialized an earlier recurrent owner")
				}
			}
		})
	}
}
