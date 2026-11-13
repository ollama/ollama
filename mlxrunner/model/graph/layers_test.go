package graph

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/mlxrunner/cache"
)

func TestRequestCachesPreservesOwners(t *testing.T) {
	if got := requestCaches(nil); got != nil {
		t.Fatalf("nil layers returned %v", got)
	}
	owners := []cache.Cache{cache.NewKVCache(), cache.NewRecurrentCache(3, 4, 1, 2, 2)}
	defer func() {
		for _, owner := range owners {
			owner.Free()
		}
	}()
	got := requestCaches(cache.Layers(owners))
	if len(got) != len(owners) {
		t.Fatalf("got %d owners, want %d", len(got), len(owners))
	}
	for i, owner := range owners {
		if got[i] != owner || owner.Offset() != 0 {
			t.Fatalf("owner %d changed", i)
		}
	}
}

func TestRequestCachesRejectsBatchedViews(t *testing.T) {
	first, second := cache.NewKVCache(), cache.NewKVCache()
	defer first.Free()
	defer second.Free()
	layers, err := cache.Batch([][]cache.Cache{{first}, {second}})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		failure := recover()
		message, ok := failure.(string)
		if !ok || !strings.Contains(message, "single-request cache layers") {
			t.Fatalf("expected single-request rejection, got %v", failure)
		}
		if first.Offset() != 0 || second.Offset() != 0 {
			t.Fatal("rejection changed cache offsets")
		}
	}()
	requestCaches(layers)
}
