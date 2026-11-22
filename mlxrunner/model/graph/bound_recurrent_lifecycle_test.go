package graph

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	contract "github.com/ollama/ollama/model/graph"
)

func TestBoundTokenShapePort(t *testing.T) {
	profile := contract.Profile{Inputs: []contract.Port{{Role: "shape", Name: "tokens"}}, Program: &contract.Program{Outputs: []int{0}}}
	if _, err := bindProgram(profile, nil, nil, nil, nil); err != nil {
		t.Fatalf("bind current token dimensions: %v", err)
	}
}

func TestBoundRecurrentChangedOwner(t *testing.T) {
	x := newRecurrentTestFixture(t, 3, []int{1})
	x.profile.Program.Steps = x.profile.Program.Steps[:6]
	x.profile.Program.Outputs = []int{11}
	replacement := *x.owner
	ctx := &boundContext{batch: &batch.Batch{InputIDs: x.hidden, SeqOffsets: []int32{0}, SeqQueryLens: []int32{3}}, caches: []cache.Cache{x.owner}}
	after := x.functions["after"]
	x.functions["after"] = func(in ...*mlx.Array) ([]*mlx.Array, error) {
		out, err := after(in...)
		ctx.caches[0] = &replacement
		return out, err
	}
	if err := x.bind(); err != nil {
		t.Fatal(err)
	}
	_, err := x.program.call(ctx, boundInputs{hidden: x.hidden})
	if err == nil || !strings.Contains(err.Error(), "owner changed") {
		t.Fatalf("changed recurrent owner accepted: %v", err)
	}
	if x.owner.puts != 0 || replacement.puts != 0 {
		t.Fatal("changed owner was published")
	}
}

func TestBoundRecurrentScratchCleanup(t *testing.T) {
	for _, outcome := range []string{"success", "error", "panic", "schedule"} {
		t.Run(outcome, func(t *testing.T) {
			x := newRecurrentTestFixture(t, 3, []int{1})
			after := x.functions["after"]
			x.functions["after"] = func(in ...*mlx.Array) ([]*mlx.Array, error) {
				if outcome == "panic" {
					panic("expected test panic")
				}
				if outcome == "error" {
					return nil, fmt.Errorf("expected test error")
				}
				if outcome == "schedule" {
					x.owner.splits = []int{2}
				}
				return after(in...)
			}
			if err := x.bind(); err != nil {
				t.Fatal(err)
			}
			frame := x.program.pool.New().(*boundFrame)
			x.program.pool.New = func() any { return frame }
			var err error
			var recovered any
			func() { defer func() { recovered = recover() }(); _, err = x.call() }()
			if (outcome == "panic") != (recovered != nil) {
				t.Fatalf("unexpected panic state: %v", recovered)
			}
			if (outcome == "error" || outcome == "schedule") != (err != nil) {
				t.Fatalf("unexpected error: %v", err)
			}
			if outcome == "schedule" && !strings.Contains(err.Error(), "schedule changed") {
				t.Fatal(err)
			}
			for _, s := range frame.recurrent {
				if s.owner != nil || s.prior != nil || s.read || s.ready {
					t.Fatal("request state retained in frame")
				}
				for _, arrays := range [][]*mlx.Array{s.conv[:cap(s.conv)], s.delta[:cap(s.delta)], s.values[:cap(s.values)]} {
					for _, a := range arrays {
						if a != nil {
							t.Fatal("boundary handle retained at high water")
						}
					}
				}
			}
			for _, a := range frame.slots[len(x.program.initial):] {
				if a != nil {
					t.Fatal("temporary array retained")
				}
			}
			if outcome != "success" && x.owner.puts != 0 {
				t.Fatal("failed call published state")
			}
		})
	}
}
