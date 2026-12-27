package qwen4_exp

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// qsaIndexCache backs one full-attention layer's sparse indexer.
//
// Attention reads compressed keys: the mean of each run of
// IndexerCompressRatio raw keys, RMS-normalized and rotated at the run's first
// position. A compressed block is a pure function of the raw tokens in its own
// run, so raw keys are kept only to rebuild after a rewind and the compressed
// set grows by the blocks a forward completes instead of being recomputed over
// the whole cache on every step. Nothing is compressed while the history fits
// the indexer budget: below it attention runs dense and never reads the
// compressed set.
type qsaIndexCache struct {
	raw     *cache.KVCache
	out     *cache.KVCache
	indexer *attentionIndexer
	cfg     *Config
	blocks  int
}

func newQSAIndexCache(indexer *attentionIndexer, cfg *Config) *qsaIndexCache {
	return &qsaIndexCache{
		raw:     cache.NewKVCache(),
		out:     cache.NewKVCache(),
		indexer: indexer,
		cfg:     cfg,
	}
}

// Update stores the new raw keys and positions, compresses any runs they
// complete, and returns the compressed history attention consumes.
func (c *qsaIndexCache) Update(b *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	c.raw.Update(b, keys, values)
	c.sync()
	return c.View(b)
}

// View is empty until the history outgrows the indexer budget, and an empty
// history is what the dense attention path expects.
func (c *qsaIndexCache) View(b *batch.Batch) *nn.KVHistory {
	if c.blocks == 0 {
		return nn.NewKVHistory(nil, nil, nil)
	}
	return c.out.View(b)
}

// sync brings the compressed set to every complete run in the raw history.
// A rewind can leave it long (rejected draft) or short (restored prefix); both
// are handled from the raw cache, which stays the single source of truth.
func (c *qsaIndexCache) sync() {
	total := c.raw.Offset()
	want := 0
	if total > int(c.cfg.IndexerBudget) {
		want = total / int(c.cfg.IndexerCompressRatio)
	}
	if want < c.blocks {
		c.out.Restore(nil, want)
		c.blocks = want
	}
	if want > c.blocks {
		c.extend(c.blocks, want)
		c.blocks = want
	}
}

// extend compresses complete runs [from, to) exactly as a whole-history
// recompute would: the same mean, norm and rotation per run.
func (c *qsaIndexCache) extend(from, to int) {
	ratio := int(c.cfg.IndexerCompressRatio)
	history := c.raw.View(nil)
	rawKeys := history.K().Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from*ratio, to*ratio), mlx.Slice())
	positions := history.V().Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(from*ratio, to*ratio), mlx.Slice())
	compressed := qsaCompressedKeys(rawKeys, positions, c.indexer, c.cfg)
	// The compressed keys are the only value attention reads from this cache;
	// the KV buffer needs a value tensor of matching length to grow by.
	placeholder := mlx.Zeros(mlx.DTypeInt32, compressed.Dim(0), compressed.Dim(1), compressed.Dim(2), 1)
	c.out.Update(nil, compressed, placeholder)
}

// State returns the live roots of both histories, so the compressed set's
// updates settle every forward even though attention reads only its keys.
// Snapshots keep only the raw history; Restore re-derives the compressed set.
func (c *qsaIndexCache) State() []*mlx.Array { return append(c.raw.State(), c.out.State()...) }

func (c *qsaIndexCache) Offset() int { return c.raw.Offset() }

// EstimateMemory bounds the compressed set by the raw history: it holds one
// row per IndexerCompressRatio raw rows, each no wider than a raw row.
func (c *qsaIndexCache) EstimateMemory(tokens, checkpoints int) (int64, bool) {
	raw, ok := cache.EstimateMemory(c.raw, tokens, checkpoints)
	if !ok {
		return 0, false
	}
	return raw + raw/int64(c.cfg.IndexerCompressRatio), true
}

func (c *qsaIndexCache) Free() {
	c.raw.Free()
	c.out.Free()
	c.blocks = 0
}

func (c *qsaIndexCache) Snapshot(fromOffset int) cache.Snapshot { return c.raw.Snapshot(fromOffset) }

func (c *qsaIndexCache) PrepareSnapshots(offsets []int) { c.raw.PrepareSnapshots(offsets) }

func (c *qsaIndexCache) TakeSnapshots() []cache.Snapshot { return c.raw.TakeSnapshots() }

// Persist only raw keys and exact positions; the compressed index is derived.
func (c *qsaIndexCache) SnapshotData(snapshot cache.Snapshot) cache.SnapshotData {
	return c.raw.SnapshotData(snapshot)
}

func (c *qsaIndexCache) RestoreData(data cache.SnapshotData, target int) bool {
	if len(data.Arrays) != 2 || slices.Contains(data.Arrays, nil) {
		return false
	}
	k, v := data.Arrays[0], data.Arrays[1]
	if !slices.Equal(k.Dims(), []int{1, int(c.cfg.IndexerKVHeads), data.End - data.Start, int(c.cfg.IndexerHeadDim)}) ||
		!slices.Equal(v.Dims(), []int{1, int(c.cfg.IndexerKVHeads), data.End - data.Start, 3}) || v.DType() != mlx.DTypeInt32 ||
		(k.DType() != mlx.DTypeFloat32 && k.DType() != mlx.DTypeBFloat16 && k.DType() != mlx.DTypeFloat16) {
		return false
	}
	if !c.raw.RestoreData(data, target) {
		return false
	}
	// Keep only complete blocks preceding the replaced segment. Appended
	// segments retain their prefix; a different conversation rebuilds from zero.
	c.blocks = min(c.blocks, data.Start/int(c.cfg.IndexerCompressRatio))
	c.out.Restore(nil, c.blocks)
	c.sync()
	return true
}

// Restore rewinds the raw history and re-derives the compressed set from it.
func (c *qsaIndexCache) Restore(snapshot cache.Snapshot, target int) bool {
	if !c.raw.Restore(snapshot, target) {
		return false
	}
	c.sync()
	return true
}

func (c *qsaIndexCache) Merge(parent, child cache.Snapshot) cache.Snapshot {
	return c.raw.Merge(parent, child)
}

func (c *qsaIndexCache) Split(snapshot cache.Snapshot, at int) (parent, child cache.Snapshot) {
	return c.raw.Split(snapshot, at)
}

// Batch borrows one request's index cache per row for a shared forward.
func (c *qsaIndexCache) Batch(owners []cache.Cache) (cache.Layer, error) {
	view := &qsaBatch{rows: make([]*qsaIndexCache, len(owners))}
	for i, owner := range owners {
		row, ok := owner.(*qsaIndexCache)
		if !ok {
			return nil, fmt.Errorf("incompatible QSA index cache in row %d", i)
		}
		view.rows[i] = row
	}
	return view, nil
}

// qsaBatch is the shared-forward view of several requests' index caches. Rows
// keep their own histories, so each row's compressed set and its dense/sparse
// decision stay independent of its neighbours' lengths. A packed batch slices
// each request's segment out of the shared projections.
type qsaBatch struct {
	rows []*qsaIndexCache
}

// RowCaches exposes the per-request index caches for packed forwards.
func (c *qsaBatch) RowCaches() []cache.Cache { return rowCaches(c.rows) }

func (c *qsaBatch) State() []*mlx.Array {
	var state []*mlx.Array
	for _, row := range c.rows {
		state = append(state, row.State()...)
	}
	return state
}

func (c *qsaBatch) check(b *batch.Batch) {
	if len(b.SeqOffsets) != len(c.rows) || len(b.SeqQueryLens) != len(c.rows) {
		panic("QSA index batch: expected one query row per cache")
	}
	if b.Packed() {
		return
	}
	if b.InputIDs.Dim(0) != len(c.rows) {
		panic("QSA index batch: expected one query row per cache")
	}
	for _, n := range b.SeqQueryLens {
		if int(n) != b.InputIDs.Dim(1) {
			panic("QSA index batch: padded cache rows are not supported")
		}
	}
}

func (c *qsaBatch) Update(b *batch.Batch, keys, values *mlx.Array) *nn.KVHistory {
	c.check(b)
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		_, count := b.RowExtent(i)
		var k, v *mlx.Array
		if row.Offset() == 0 && count > 1 {
			// An empty cache may retain its first prompt directly, so a snapshot
			// cannot pin the whole batch. A packed segment is a view of the
			// shared buffer, so copy it out.
			if b.Packed() {
				k, v = b.RowSlice(keys, i, 2), b.RowSlice(values, i, 2)
				k, v = mlx.Contiguous(k, false), mlx.Contiguous(v, false)
			} else {
				index := mlx.FromValues([]int32{int32(i)}, 1)
				k, v = keys.TakeAxis(index, 0), values.TakeAxis(index, 0)
			}
		} else {
			k, v = b.RowSlice(keys, i, 2), b.RowSlice(values, i, 2)
		}
		histories[i] = row.Update(b.Row(i), k, v)
	}
	return nn.NewRowKVHistory(histories)
}

func (c *qsaBatch) View(b *batch.Batch) *nn.KVHistory {
	c.check(b)
	histories := make([]*nn.KVHistory, len(c.rows))
	for i, row := range c.rows {
		histories[i] = row.View(b.Row(i))
	}
	return nn.NewRowKVHistory(histories)
}
