package dflash

import (
	"fmt"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type bucketTestTarget struct {
	model.Model
	draftAttentionBucket
	shape model.DraftAttentionShape
}

func (t *bucketTestTarget) DraftAttentionKeyBucket(shape model.DraftAttentionShape) (int, int) {
	t.shape = shape
	return t.minKeys, t.multiple
}

func TestDraftAttentionBucketOptIn(t *testing.T) {
	causal, bidirectional := true, false
	config := Config{
		HiddenSize: 140, NumHiddenLayers: 1, NumAttentionHeads: 4, NumKeyValueHeads: 2, HeadDim: 32,
		SlidingWindow: 512, BlockSize: 6, LayerTypes: []string{"sliding_attention"}, Causal: &bidirectional,
	}
	bucket := draftAttentionBucket{minKeys: 64, multiple: 128}
	target := &bucketTestTarget{draftAttentionBucket: bucket}
	if got := draftAttentionBucketFor(target, &config); got != bucket {
		t.Fatalf("opted-in bucket = %+v, want %+v", got, bucket)
	}
	if want := (model.DraftAttentionShape{
		HiddenSize: 140, Layers: 1, QueryHeads: 4, KVHeads: 2, HeadDim: 32, SlidingWindow: 512, BlockSize: 6,
	}); target.shape != want {
		t.Fatalf("target saw %+v, want %+v", target.shape, want)
	}
	if got := draftAttentionBucketFor(struct{ model.Model }{}, &config); got.multiple != 0 {
		t.Fatalf("enabled bucket %+v without a target opt-in", got)
	}
	for _, tt := range []struct {
		name   string
		change func(*Config, *bucketTestTarget)
	}{
		{"causal", func(c *Config, _ *bucketTestTarget) { c.Causal = &causal }},
		{"full attention", func(c *Config, _ *bucketTestTarget) { c.LayerTypes = []string{"full_attention"} }},
		{"target declines", func(_ *Config, target *bucketTestTarget) { target.draftAttentionBucket = draftAttentionBucket{} }},
		{"bucket exceeds window", func(_ *Config, target *bucketTestTarget) { target.multiple = 1024 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, target := config, *target
			tt.change(&c, &target)
			if got := draftAttentionBucketFor(&target, &c); got.multiple != 0 {
				t.Fatalf("enabled bucket %+v", got)
			}
		})
	}
}

func TestDraftAttentionBucketPrefix(t *testing.T) {
	const block, queryHeads, kvHeads, headDim, window = 8, 32, 8, 128, 2048
	for _, keys := range []int{128, 256, 257, window} {
		t.Run(fmt.Sprint(keys), func(t *testing.T) {
			mlxtest.Run(t, func(t *mlxtest.T) {
				if !mlx.CUDAIsAvailable() || mlx.KernelArchitecture() != "sm_121" {
					t.Skip("requires CUDA SM121")
				}
				values := func(rows, heads, seed int) *mlx.Array {
					data := make([]float32, rows*heads*headDim)
					for i := range data {
						n := (i*619 + i*i*59 + seed) % 997
						data[i] = float32(n-498) / 512
					}
					return mlx.FromValues(data, 1, rows, heads, headDim).AsType(mlx.DTypeBFloat16).Transpose(0, 2, 1, 3)
				}
				b := &batch.Batch{
					InputIDs:     mlx.Zeros(mlx.DTypeInt32, 1, block),
					SeqOffsets:   []int32{int32(keys - block)},
					SeqQueryLens: []int32{block},
				}
				q := values(block, queryHeads, 1)
				kv := cache.NewOrderedWindowKVCacheAppending(window, 2*block)
				defer kv.Free()
				kv.Update(&batch.Batch{}, values(keys-block, kvHeads, 11), values(keys-block, kvHeads, 23))
				history := kv.Update(b, values(block, kvHeads, 47), values(block, kvHeads, 79))
				k, v := history.K(), history.V()
				cfg := &Config{
					NumAttentionHeads: queryHeads, NumKeyValueHeads: kvHeads, HeadDim: headDim,
					BlockSize: block, SlidingWindow: window, Scale: 0.08838835,
					draftAttentionBucket: draftAttentionBucket{minKeys: 128, multiple: 256},
				}
				got := bucketedDraftAttention(cfg, b, q, history, nn.AttentionMask{})
				if got == nil {
					t.Fatal("eligible prefix declined bucketed attention")
				}
				want := nn.ScaledDotProductAttention(b, q, cfg.Scale, nn.WithKVHistory(history))
				if got.DType() != want.DType() || !slices.Equal(got.Dims(), want.Dims()) ||
					!slices.Equal(got.AsType(mlx.DTypeFloat32).Floats(), want.AsType(mlx.DTypeFloat32).Floats()) {
					t.Fatal("bucketed prefix differs from the unpadded attention")
				}
				if history.K() != k || history.V() != v || kv.Offset() != keys {
					t.Fatal("bucketed attention replaced the cache history")
				}
			})
		})
	}
}
