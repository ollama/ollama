package dflash

import (
	"math"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

type draftAttentionBucket struct {
	minKeys  int
	multiple int
}

// draftAttentionBucketFor allows an opt-in only for bidirectional sliding
// drafts. The target selects which geometries and devices it supports.
func draftAttentionBucketFor(target model.Model, cfg *Config) draftAttentionBucket {
	policy, ok := target.(interface {
		DraftAttentionKeyBucket(model.DraftAttentionShape) (minKeys, multiple int)
	})
	if !ok || cfg.Causal == nil || *cfg.Causal || cfg.SlidingWindow <= 0 ||
		len(cfg.LayerTypes) != int(cfg.NumHiddenLayers) ||
		slices.ContainsFunc(cfg.LayerTypes, func(layer string) bool { return layer != "sliding_attention" }) {
		return draftAttentionBucket{}
	}
	minKeys, multiple := policy.DraftAttentionKeyBucket(model.DraftAttentionShape{
		HiddenSize:    cfg.HiddenSize,
		Layers:        cfg.NumHiddenLayers,
		QueryHeads:    cfg.NumAttentionHeads,
		KVHeads:       cfg.NumKeyValueHeads,
		HeadDim:       cfg.HeadDim,
		SlidingWindow: cfg.SlidingWindow,
		BlockSize:     cfg.BlockSize,
	})
	window := int(cfg.SlidingWindow)
	if minKeys <= 0 || minKeys > window || multiple <= 1 || window%multiple != 0 {
		return draftAttentionBucket{}
	}
	return draftAttentionBucket{minKeys: minKeys, multiple: multiple}
}

func (bucket draftAttentionBucket) extent(b *batch.Batch, keys, blockSize, window int) int {
	if b == nil || len(b.SeqOffsets) != 1 || len(b.SeqQueryLens) != 1 ||
		b.SeqOffsets[0] <= 0 || int(b.SeqQueryLens[0]) != blockSize ||
		keys != int(b.SeqOffsets[0])+blockSize || keys < bucket.minKeys || keys > window {
		return 0
	}
	return (keys-1)/bucket.multiple*bucket.multiple + bucket.multiple
}

// bucketedDraftAttention keeps the complete chronological prefix admitted
// by the existing bidirectional attention. Only physical right-pad keys are
// masked. The cache receives the original unpadded K/V from the caller.
func bucketedDraftAttention(cfg *Config, b *batch.Batch, q *mlx.Array, history *nn.KVHistory, mask nn.AttentionMask) *mlx.Array {
	bucket := cfg.draftAttentionBucket
	blockSize, headDim := cfg.BlockSize, int(cfg.HeadDim)
	if history == nil || history.Rows() != nil || !mask.IsZero() ||
		q == nil || q.DType() != mlx.DTypeBFloat16 || !slices.Equal(q.Dims(), []int{1, int(cfg.NumAttentionHeads), blockSize, headDim}) {
		return nil
	}
	k, v := history.K(), history.V()
	if k == nil || v == nil || k.DType() != mlx.DTypeBFloat16 || v.DType() != mlx.DTypeBFloat16 {
		return nil
	}
	kDims := k.Dims()
	if len(kDims) != 4 {
		return nil
	}
	keys := kDims[2]
	shape := []int{1, int(cfg.NumKeyValueHeads), keys, headDim}
	if !slices.Equal(kDims, shape) || !slices.Equal(v.Dims(), shape) {
		return nil
	}
	extent := bucket.extent(b, keys, blockSize, int(cfg.SlidingWindow))
	if extent == 0 || !history.Mask(mask).IsZero() {
		return nil
	}
	trailing := extent - keys
	if trailing > 0 {
		k = mlx.PadConstant(k, []int{2}, []int{0}, []int{trailing})
		v = mlx.PadConstant(v, []int{2}, []int{0}, []int{trailing})
	} else {
		k = mlx.Contiguous(k, false)
		v = mlx.Contiguous(v, false)
	}
	// Aligned histories use the same dense mask shape and dispatch as padded ones.
	values := make([]float32, blockSize*extent)
	for query := range blockSize {
		for key := keys; key < extent; key++ {
			values[query*extent+key] = float32(math.Inf(-1))
		}
	}
	padding := mlx.FromValues(values, 1, 1, blockSize, extent).AsType(mlx.DTypeBFloat16)
	return mlx.FastScaledDotProductAttention(q, k, v, cfg.Scale, mlx.FastSDPANoWindow, "array", padding)
}
