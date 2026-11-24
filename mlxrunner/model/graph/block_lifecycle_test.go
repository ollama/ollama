package graph

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	contract "github.com/ollama/ollama/model/graph"
)

// No arrays are inspected: admission/weights have already been checked by the
// constructor. These tests isolate publication at the real LoadWeights boundary.
func blockLifecycleModel() *Model {
	m := blockBindingModel()
	m.functions = map[string]*mlx.Function{}
	m.bindings = &cache.GraphBindings{}
	m.draftBindings = &cache.GraphBindings{}
	m.descriptor.Head = m.descriptor.Draft.Block.Head
	m.descriptor.Forward = []contract.Profile{{Inputs: []contract.Port{{Role: "tokens", Name: "tokens"}}, Program: &contract.Program{Outputs: []int{0}}}}
	return m
}

func TestBlockLoadBindingRetryAtomic(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("library state changed")
		}
	}()
	m := blockLifecycleModel()
	defer m.Close()
	if m.SelfDraft() != nil {
		t.Fatal("draft published before load")
	}
	missing := "after-2"
	saved := m.calls[missing]
	delete(m.calls, missing)
	if err := m.LoadWeights(nil); err == nil || !strings.Contains(err.Error(), "missing graph function") {
		t.Fatalf("incomplete block bind succeeded: %v", err)
	}
	if m.loaded || m.nativeTarget != nil || m.nativeDraft != nil || m.nativeHead != nil || m.SelfDraft() != nil || m.prepared != nil || m.preparation != nil || len(m.Weights) != 0 || len(m.parameters) != 0 {
		t.Fatal("failed bind published partial state")
	}
	m.calls[missing] = saved
	if err := m.LoadWeights(nil); err != nil {
		t.Fatal(err)
	}
	draft, ok := m.SelfDraft().(model.BlockSelector)
	if !ok || draft == nil {
		t.Fatal("successful retry did not publish block selector")
	}
	if _, ok := m.SelfDraft().(interface{ AdaptiveDraftDepth() bool }); ok {
		t.Fatal("unexpected adaptive policy")
	}
	if m.nativeTarget == nil || m.nativeHead == nil || m.nativeDraft != nil {
		t.Fatal("wrong target/block partition")
	}
	if err := m.LoadWeights(nil); err == nil {
		t.Fatal("second weight load accepted")
	}
	m.Close()
	m.Close()
	retained := draft.(*blockDraft)
	if retained.head != nil || retained.forward != nil || retained.before != nil || retained.after != nil {
		t.Fatal("borrowed block adapter retained closed plans")
	}
	if m.SelfDraft() != nil || m.loaded || m.nativeTarget != nil || m.nativeHead != nil || m.calls != nil || m.functions != nil {
		t.Fatal("close retained loaded state")
	}
	if err := m.LoadWeights(nil); err == nil {
		t.Fatal("closed model accepted retry")
	}
}

func TestBlockLoadMissingPreparationCallable(t *testing.T) {
	before := fmt.Sprint(mlx.CheckInit())
	defer func() {
		if fmt.Sprint(mlx.CheckInit()) != before {
			t.Fatal("library state changed")
		}
	}()
	m := blockLifecycleModel()
	defer m.Close()
	m.descriptor.Preparation = &contract.Preparation{File: "missing-prepare.mlxfn"}
	if err := m.LoadWeights(nil); err == nil || !strings.Contains(err.Error(), "missing graph preparation") {
		t.Fatalf("missing preparation binding: %v", err)
	}
	if m.loaded || m.SelfDraft() != nil || m.preparation != nil || m.prepared != nil {
		t.Fatal("missing preparation published state")
	}
}

func TestBlockLoadKeepsNativeTargetAndMTP(t *testing.T) {
	for _, version := range []int{contract.NativeVersion, contract.BlockDraftVersion} {
		for _, withDraft := range []bool{false, true} {
			m := blockLifecycleModel()
			m.descriptor.Version = version
			if withDraft {
				m.descriptor.Draft = &contract.Draft{Method: "mtp", Conditioning: "normalized_hidden", Forward: m.descriptor.Forward}
			} else {
				m.descriptor.Draft = nil
				m.draftBindings = nil
			}
			if err := m.LoadWeights(nil); err != nil {
				t.Fatal(err)
			}
			if m.nativeTarget == nil || m.nativeHead == nil {
				t.Fatal("target not bound")
			}
			if withDraft {
				if _, ok := m.SelfDraft().(*inlineDraft); !ok {
					t.Fatal("MTP adapter changed")
				}
				if m.nativeDraft == nil {
					t.Fatal("MTP forward not bound")
				}
			} else if m.SelfDraft() != nil {
				t.Fatal("target-only published draft")
			}
			m.Close()
		}
	}
}
