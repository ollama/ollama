package batch

import "github.com/ollama/ollama/mlx"

// Batch is the per-forward-pass input handed to a model.
type Batch struct {
	// InputIDs is the input token IDs for this forward pass, shape (B, L).
	InputIDs *mlx.Array

	// SeqOffsets gives each row's current position within its sequence —
	// where the chunk in InputIDs starts. Length equals the batch dimension
	// of InputIDs.
	SeqOffsets []int32

	// SeqQueryLens is each row's real query length in this forward. Values
	// less than L mean the row's tail is padding that must be masked out.
	// Length equals the batch dimension of InputIDs.
	SeqQueryLens []int32

	// Hidden is the draft-conditioning state for a draft model's forward.
	// It is nil for ordinary forward passes.
	Hidden *mlx.Array

	// Media lists a row's media items, on prefill forwards and draft
	// forwards that embed prompt tokens; items outside the query range
	// ride featureless. Nil at decode and for text-only requests.
	Media []MediaItem

	// Layout carries each row's opaque model-owned metadata,
	// identical on every forward of the request; the runner never reads
	// it. Nil entries derive nothing from layout.
	Layout []any

	// Memo is per-forward memoization used to cache results, such as masks,
	// which are often the same across layers.
	Memo Memo

	// Attention, if set, is called with the queries, keys and values of each
	// attention over the whole context.
	Attention func(q, k, v *mlx.Array)
}

// Packed reports whether this forward carries several requests' rows
// concatenated along the token axis of a single-row input: request i
// occupies the rows [RowExtent(i)] and has its own SeqOffsets and
// SeqQueryLens entries. Per-request state (caches, attention) reads each
// request's own segment; row-parallel computation sees every real row once.
// A context-only draft flush (no InputIDs) is packed the same way over its
// Hidden rows; a batch carrying no rows at all — positions only — is not.
func (b *Batch) Packed() bool {
	if b.InputIDs == nil && b.Hidden == nil {
		return false
	}
	rows, _ := b.Rows()
	return rows == 1 && len(b.SeqOffsets) > 1
}

// Rows reports this forward's batch and token dimensions: from InputIDs for
// block and verify forwards, from Hidden for a context-only draft flush, or
// zero when the batch carries no rows.
func (b *Batch) Rows() (rows, length int) {
	if b.InputIDs != nil {
		return b.InputIDs.Dim(0), b.InputIDs.Dim(1)
	}
	if b.Hidden != nil {
		return b.Hidden.Dim(0), b.Hidden.Dim(1)
	}
	return 0, 0
}

// RowExtent returns request i's row range within the forward's token axis:
// the packed segment [start, start+count) for a packed batch, or the
// rectangular row i (its full width) otherwise. count is the request's real
// query length.
func (b *Batch) RowExtent(i int) (start, count int) {
	if b.Packed() {
		start = 0
		for _, n := range b.SeqQueryLens[:i] {
			start += int(n)
		}
		return start, int(b.SeqQueryLens[i])
	}
	_, length := b.Rows()
	return i * length, length
}

// RowConcatenateAxis is the axis along which per-request row outputs join:
// the token axis seqAxis for a packed batch, as in RowSlice, the batch axis
// otherwise.
func (b *Batch) RowConcatenateAxis(seqAxis int) int {
	if b.Packed() {
		return seqAxis
	}
	return 0
}

// RowSlice returns request i's rows of a tensor laid out like this batch's
// activations: [rows, tokens, ...] rectangularly, or [1, tokens, ...] packed,
// where seqAxis is the token axis (1 for [B, L, D], 2 for [B, H, L, D]). The
// result keeps the tensor's remaining axes whole.
func (b *Batch) RowSlice(a *mlx.Array, i, seqAxis int) *mlx.Array {
	if b.Packed() {
		start, count := b.RowExtent(i)
		rank := a.NumDims()
		from, to := make([]int32, rank), make([]int32, rank)
		for d := range rank {
			from[d], to[d] = 0, int32(a.Dim(d))
		}
		from[0], to[0] = 0, 1
		from[seqAxis], to[seqAxis] = int32(start), int32(start+count)
		return mlx.SliceStartStop(a, from, to)
	}
	rank := a.NumDims()
	from, to := make([]int32, rank), make([]int32, rank)
	for d := range rank {
		from[d], to[d] = 0, int32(a.Dim(d))
	}
	from[0], to[0] = int32(i), int32(i+1)
	return mlx.SliceStartStop(a, from, to)
}

type rowKey int

// Row returns a single row with its own per-forward memo. Repeated calls reuse
// the same view, so cache mask dispatch remains memoized across model layers.
// For a packed batch the row is request i's segment.
func (b *Batch) Row(i int) *Batch {
	if v, ok := b.Memo.Get(rowKey(i)); ok {
		return v.(*Batch)
	}
	var row *Batch
	if b.Packed() {
		start, count := b.RowExtent(i)
		row = &Batch{
			SeqOffsets:   b.SeqOffsets[i : i+1],
			SeqQueryLens: b.SeqQueryLens[i : i+1],
		}
		if b.InputIDs != nil {
			row.InputIDs = b.InputIDs.Slice(mlx.Slice(0, 1), mlx.Slice(start, start+count))
		}
		if b.Hidden != nil {
			row.Hidden = b.Hidden.Slice(mlx.Slice(0, 1), mlx.Slice(start, start+count), mlx.Slice())
		}
	} else {
		row = &Batch{
			InputIDs:     b.InputIDs.Slice(mlx.Slice(i, i+1), mlx.Slice()),
			SeqOffsets:   b.SeqOffsets[i : i+1],
			SeqQueryLens: b.SeqQueryLens[i : i+1],
		}
		if b.Hidden != nil {
			row.Hidden = b.Hidden.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
		}
	}
	if len(b.Layout) > 0 {
		row.Layout = b.Layout[i : i+1]
	}
	for _, item := range b.Media {
		if item.Seq == i {
			item.Seq = 0
			row.Media = append(row.Media, item)
		}
	}
	b.Memo.Put(rowKey(i), row)
	return row
}

// MediaItem is one media occurrence in a row's sequence. The runner
// knows only where the expansion was spliced; which positions bear
// features is the model's, derived from Pos and Opaque.
type MediaItem struct {
	// Seq is the batch row the item belongs to.
	Seq int

	// Pos is the absolute sequence position of the expansion's first token.
	Pos int

	// Features is the item's whole feature-row array, attached only while
	// the item's token range overlaps this forward's query range.
	Features *mlx.Array

	// Opaque is the item's PreparedMedia.Opaque, round-tripped untouched.
	Opaque any
}

type Memo struct {
	entries map[any]any
}

// Get returns the memoized value for key and true if present, or nil
// and false otherwise.
func (m *Memo) Get(key any) (any, bool) {
	v, ok := m.entries[key]
	return v, ok
}

// Put stores value under key, allocating on first use.
func (m *Memo) Put(key, value any) {
	if m.entries == nil {
		m.entries = map[any]any{}
	}
	m.entries[key] = value
}
