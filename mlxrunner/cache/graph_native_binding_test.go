package cache

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/mlx"
	contract "github.com/ollama/ollama/model/graph"
)

func TestGraphPreflightNativeMetadata(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("preflight initialized native arrays")
		}
	}()
	states := []contract.State{
		{Tensor: contract.Tensor{Name: "k", Shape: []int{1, 2, 32, 4}}},
		{Tensor: contract.Tensor{Name: "v", Shape: []int{1, 2, 32, 4}}},
		{Tensor: contract.Tensor{Name: "conv", Shape: []int{1, 3, 4}}},
		{Tensor: contract.Tensor{Name: "delta", Shape: []int{1, 2, 4, 5}}},
	}
	g := newGraphBindings(32, states, []contract.Cache{
		{Name: "first", Kind: "kv", Key: "k", Value: "v"},
		{Name: "window", Kind: "rotating_kv", Key: "k", Value: "v", Window: 17},
		{Name: "last", Kind: "recurrent", Conv: "conv", Recurrent: "delta"},
	})
	fresh := func() []Cache {
		return []Cache{&KVCache{}, &RotatingKVCache{maxSize: 17}, &RecurrentCache{convTail: 3, convDim: 4, numVHeads: 2, headVDim: 4, headKDim: 5}}
	}
	if err := g.PreflightNative(fresh(), 0); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"count", "last-kind", "last-nil", "last-offset", "geometry", "window", "ordered", "duplicate", "negative", "capacity"} {
		t.Run(name, func(t *testing.T) {
			owners := fresh()
			offset := 0
			switch name {
			case "count":
				owners = owners[:2]
			case "last-kind":
				owners[2] = &KVCache{}
			case "last-nil":
				owners[2] = (*RecurrentCache)(nil)
			case "last-offset":
				owners[2].(*RecurrentCache).offset = 1
			case "geometry":
				owners[2].(*RecurrentCache).headKDim++
			case "window":
				owners[1].(*RotatingKVCache).maxSize++
			case "ordered":
				owners[1].(*RotatingKVCache).ordered = true
			case "duplicate":
				g2 := newGraphBindings(32, states, []contract.Cache{{Name: "a", Kind: "kv", Key: "k", Value: "v"}, {Name: "b", Kind: "kv", Key: "k", Value: "v"}})
				if err := g2.PreflightNative([]Cache{owners[0], owners[0]}, 0); err == nil {
					t.Fatal("duplicate owner accepted")
				}
				return
			case "negative":
				offset = -1
			case "capacity":
				offset = 33
			}
			if err := g.PreflightNative(owners, offset); err == nil {
				t.Fatal("invalid metadata admitted")
			}
			first := owners[0].(*KVCache)
			if first.offset != 0 || first.keys != nil || first.values != nil || first.scope != nil {
				t.Fatal("preflight changed earlier owner")
			}
		})
	}
}

func TestGraphBindingsVersion7TargetAndDraft(t *testing.T) {
	d := graphBindingDescriptor(t)
	d.Version = contract.BlockDraftVersion
	f := contract.Function{File: "forward.mlxfn", SHA256: d.NativeLibrarySHA256, Shapeless: true, Compile: "raw", InputCount: 3, OutputCount: 3}
	p := contract.Profile{QueryLength: 1, MinQueryLength: 1, MaxQueryLength: d.ContextLength, Inputs: []contract.Port{{Role: "tokens", Name: "tokens"}, {Role: "offset", Name: "offset"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "hidden", Name: "hidden"}}, Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2}, Call: &f}, {Inputs: []int{4, 5}, Effect: &contract.Effect{Kind: "attention_update", Cache: "attention"}}}, Outputs: []int{3}}}
	d.Forward = []contract.Profile{p}
	d.Verify = []contract.Profile{p}
	head := contract.Function{File: "head.mlxfn", SHA256: d.NativeLibrarySHA256, Shapeless: true, Compile: "raw", InputCount: 2, OutputCount: 1}
	d.Head = contract.Profile{QueryLength: 1, MinQueryLength: 1, MaxQueryLength: d.ContextLength, Inputs: []contract.Port{{Role: "hidden", Name: "hidden"}, {Role: "weight", Name: "w"}}, Outputs: []contract.Port{{Role: "logits", Name: "logits"}}, Program: &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1}, Call: &head}}, Outputs: []int{2}}}
	draftF := f
	draftF.File = "draft.mlxfn"
	draftF.InputCount = 4
	draftP := p
	draftP.Inputs = append([]contract.Port(nil), p.Inputs...)
	draftP.Inputs = append(draftP.Inputs, contract.Port{Role: "conditioning", Name: "hidden"})
	draftP.Program = &contract.Program{Steps: []contract.Step{{Inputs: []int{0, 1, 2, 3}, Call: &draftF}, {Inputs: []int{5, 6}, Effect: &contract.Effect{Kind: "attention_update", Cache: "attention"}}}, Outputs: []int{4}}
	d.Draft = &contract.Draft{Method: "mtp", Conditioning: "normalized_hidden", States: d.States, Caches: d.Caches, Forward: []contract.Profile{draftP}}
	if err := d.Validate(d.NativeLibrarySHA256); err != nil {
		t.Fatalf("test metadata invalid: %v", err)
	}
	target, err := NewGraphBindings(d)
	if err != nil {
		t.Fatal(err)
	}
	draft, err := NewGraphDraftBindings(d)
	if err != nil {
		t.Fatal(err)
	}
	if target == draft || len(target.owners) != 1 || len(draft.owners) != 1 {
		t.Fatal("cache partitions differ")
	}
	d.Version = contract.BlockDraftVersion + 1
	if _, err := NewGraphBindings(d); err == nil {
		t.Fatal("future target cache binding admitted")
	}
	if _, err := NewGraphDraftBindings(d); err == nil {
		t.Fatal("future draft cache binding admitted")
	}
}
