package qwen3_5

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// An optional test overlay observes existing roots before evaluation.
var observeAttentionBoundary func(string, []*mlx.Array) error

type countedAttentionCache struct {
	*cache.KVCache
	writes  int
	history *nn.KVHistory
}

func (c *countedAttentionCache) Update(b *batch.Batch, k, v *mlx.Array) *nn.KVHistory {
	c.writes++
	c.history = c.KVCache.Update(b, k, v)
	return c.history
}

type attentionOutputProbe struct {
	nn.LinearLayer
	before func()
}

func (p attentionOutputProbe) Forward(x *mlx.Array) *mlx.Array {
	p.before()
	return p.LinearLayer.Forward(x)
}

func attentionValues(seed int, shape ...int) *mlx.Array {
	n := 1
	for _, size := range shape {
		n *= size
	}
	values := make([]float32, n)
	for i := range values {
		values[i] = float32((i*37+seed*11)%113-56) * .01
	}
	return mlx.FromValues(values, shape...).AsType(mlx.DTypeBFloat16)
}

func nativeAttentionFixture() (*FullAttention, *Config) {
	cfg := &Config{
		HiddenSize: 64, NumAttentionHeads: 2, NumKeyValueHeads: 1,
		HeadDim: 256, RopeDim: 128, RopeTheta: 10000, RMSNormEps: 1e-6,
	}
	cfg.Scale = float32(1 / math.Sqrt(float64(cfg.HeadDim)))
	h, qh, kh, d := int(cfg.HiddenSize), int(cfg.NumAttentionHeads), int(cfg.NumKeyValueHeads), int(cfg.HeadDim)
	weights := []*mlx.Array{
		attentionValues(1, 2*qh*d, h), attentionValues(2, kh*d, h),
		attentionValues(3, kh*d, h), attentionValues(4, h, qh*d),
		mlx.AddScalar(attentionValues(5, d), 1), mlx.AddScalar(attentionValues(6, d), 1),
	}
	mlx.Eval(weights...)
	return &FullAttention{
		QProj: nn.NewLinear(weights[0], nil), KProj: nn.NewLinear(weights[1], nil),
		VProj: nn.NewLinear(weights[2], nil), OProj: nn.NewLinear(weights[3], nil),
		QNorm: nn.NewRMSNorm(weights[4], cfg.RMSNormEps), KNorm: nn.NewRMSNorm(weights[5], cfg.RMSNormEps),
	}, cfg
}

func attentionBatch(offset, query int) *batch.Batch {
	return &batch.Batch{
		InputIDs:   mlx.Zeros(mlx.DTypeInt32, 1, query),
		SeqOffsets: []int32{int32(offset)}, SeqQueryLens: []int32{int32(query)},
	}
}

func seedAttentionCache(c *cache.KVCache, cfg *Config, prefix int) {
	if prefix == 0 {
		return
	}
	k := attentionValues(7, 1, int(cfg.NumKeyValueHeads), prefix, int(cfg.HeadDim))
	v := attentionValues(8, 1, int(cfg.NumKeyValueHeads), prefix, int(cfg.HeadDim))
	history := c.Update(attentionBatch(0, prefix), k, v)
	mlx.Eval(history.K(), history.V())
}

func requireAttentionEqual(t *mlxtest.T, name string, got, want *mlx.Array) {
	t.Helper()
	if got == nil || want == nil {
		t.Fatalf("%s: missing array", name)
	}
	if got.DType() != want.DType() || !slices.Equal(got.Dims(), want.Dims()) {
		t.Fatalf("%s: dtype or shape differs: %v/%v vs %v/%v", name, got.DType(), got.Dims(), want.DType(), want.Dims())
	}
	a := mlx.Contiguous(got.AsType(mlx.DTypeFloat32), false)
	b := mlx.Contiguous(want.AsType(mlx.DTypeFloat32), false)
	mlx.Eval(a, b)
	av, bv := a.Floats(), b.Floats()
	if len(av) == 0 || len(av) != len(bv) {
		t.Fatalf("%s: invalid value counts %d and %d", name, len(av), len(bv))
	}
	for i := range av {
		if math.Float32bits(av[i]) != math.Float32bits(bv[i]) {
			t.Fatalf("%s[%d] = %g, want %g", name, i, av[i], bv[i])
		}
	}
}

func TestNativeAttentionCachePlacement(t *testing.T) {
	for _, prefix := range []int{0, 16, 255, 256} {
		for _, query := range []int{1, 3} {
			name := fmt.Sprintf("prefix%d-query%d", prefix, query)
			mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
				a, cfg := nativeAttentionFixture()
				c := &countedAttentionCache{KVCache: cache.NewKVCache()}
				defer c.Free()
				seedAttentionCache(c.KVCache, cfg, prefix)
				reachedOutput := false
				a.OProj = attentionOutputProbe{LinearLayer: a.OProj, before: func() {
					reachedOutput = true
					if c.writes != 1 || c.Offset() != prefix+query || c.history == nil {
						t.Fatalf("output projection: writes=%d offset=%d, want 1/%d", c.writes, c.Offset(), prefix+query)
					}
				}}
				splits := []int{prefix, prefix + 1}
				if query > 1 {
					splits = append(splits, prefix+query)
				}
				c.PrepareSnapshots(splits)
				x := attentionValues(9, 1, query, int(cfg.HiddenSize))
				positions := mlx.FromValues([]int32{int32(prefix)}, 1)
				mlx.Eval(x, positions)
				out := a.Forward(x, attentionBatch(prefix, query), c, positions, 1, int32(query), cfg, nil, nil)
				if !reachedOutput {
					t.Fatal("output projection was not reached")
				}
				roots := []*mlx.Array{out, c.history.K(), c.history.V()}
				if observeAttentionBoundary != nil {
					if err := observeAttentionBoundary("native-"+name, roots); err != nil {
						t.Fatal(err)
					}
				}
				mlx.Eval(roots...)
				snapshots := c.TakeSnapshots()
				if len(snapshots) != len(splits) || snapshots[0] != nil {
					t.Fatal("scheduled snapshot boundaries differ")
				}
				for i, snapshot := range snapshots[1:] {
					if snapshot == nil {
						t.Fatalf("snapshot %d was not captured", i+1)
					}
					defer snapshot.Close()
					if snapshot.Size() != 0 {
						t.Fatalf("snapshot %d materialized before overwrite", i+1)
					}
				}
				if c.writes != 1 || c.Offset() != prefix+query {
					t.Fatal("evaluation changed the write count or offset")
				}
			})
		}
	}
}

func TestNativeAttentionLateFailure(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		a, cfg := nativeAttentionFixture()
		const prefix, query = 16, 3
		c := &countedAttentionCache{KVCache: cache.NewKVCache()}
		defer c.Free()
		seedAttentionCache(c.KVCache, cfg, prefix)
		snapshot := c.Snapshot(0)
		if snapshot == nil {
			t.Fatal("missing prefix snapshot")
		}
		defer snapshot.Close()
		originalProjection := a.OProj
		const failure = "injected output projection failure"
		a.OProj = attentionOutputProbe{LinearLayer: originalProjection, before: func() { panic(failure) }}
		x := attentionValues(9, 1, query, int(cfg.HiddenSize))
		positions := mlx.FromValues([]int32{prefix}, 1)
		var recovered any
		func() {
			defer func() { recovered = recover() }()
			a.Forward(x, attentionBatch(prefix, query), c, positions, 1, query, cfg, nil, nil)
		}()
		if recovered != failure {
			t.Fatalf("unexpected failure: %v", recovered)
		}
		if c.writes != 1 || c.Offset() != prefix+query {
			t.Fatalf("native failure state: writes=%d offset=%d", c.writes, c.Offset())
		}
		if snapshot.Size() != 0 || !c.Restore(snapshot, prefix) {
			t.Fatal("prefix snapshot did not survive the late failure")
		}
		c.writes = 0
		a.OProj = originalProjection
		got := a.Forward(x, attentionBatch(prefix, query), c, positions, 1, query, cfg, nil, nil)
		ref := cache.NewKVCache()
		defer ref.Free()
		seedAttentionCache(ref, cfg, prefix)
		want := a.Forward(x, attentionBatch(prefix, query), ref, positions, 1, query, cfg, nil, nil)
		requireAttentionEqual(t, "retry hidden", got, want)
		for i, state := range c.State() {
			requireAttentionEqual(t, fmt.Sprintf("retry state%d", i), state, ref.State()[i])
		}
		if c.writes != 1 || c.Offset() != prefix+query {
			t.Fatal("retry did not advance exactly once")
		}
	})
}
