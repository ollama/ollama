package mlxrunner

import (
	"fmt"
	"slices"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

// mtpPendingFlushTokens caps how many committed look-ahead tokens wait in the
// pending buffer before a batched flush, bounding the held hidden states
// regardless of what else triggers a flush.
const mtpPendingFlushTokens = 256

// mtpDrafter drafts with a model's multi-token-prediction head. Constructed
// at load, it fixes the trie keys' draft look-ahead for the model's lifetime
// and opens each request's drafting session.
type mtpDrafter struct {
	spec *speculation
}

func newMTPDrafter(s *speculation) *mtpDrafter {
	if len(s.draftKV) > 0 {
		// The pairing references one token past each slot; trie keys carry
		// that look-ahead so a match verifies it (see prefixCache.draftLookahead).
		s.r.cache.draftLookahead = 1
	}
	return &mtpDrafter{spec: s}
}

// draftLimit reports no bound; the head makes one call per draft token, so
// any depth is reachable.
func (d *mtpDrafter) draftLimit() int { return 0 }

// open returns the drafting session for one request, its pairing frontier
// synced to the draft caches' restored offset.
func (d *mtpDrafter) open(layout []any) draftSession {
	s := &mtpDraftSession{drafter: d, layout: layout, scope: mlx.NewScope()}
	if kv := d.spec.draftKV; len(kv) > 0 {
		// A restored prefix arrives with the draft caches already written;
		// pairing resumes from their absolute offset.
		s.committedDraftOffset = kv[0].Offset()
		s.frontier = s.committedDraftOffset
	}
	return s
}

// mtpDraftSession runs one request's drafting, fed through the
// committed-stream reports. The draft KV pairs each slot S with the
// look-ahead token at S+1 fused with the target hidden at S, so a pair
// completes only when the next token arrives.
type mtpDraftSession struct {
	drafter *mtpDrafter
	layout  []any
	scope   *mlx.Scope

	// frontier is the slot after the last reported token; frontierHidden is
	// the held target hidden at frontier-1, fused into the next pair.
	frontier       int
	frontierHidden *mlx.Array

	// committedDraftOffset is the slot after the last pair written to the
	// draft caches; later pairs wait held in the pending lists until
	// flushed. pendingCount is the look-ahead tokens those lists hold, summed
	// across the buffered runs.
	committedDraftOffset int
	pendingTokens        []*mlx.Array
	pendingHiddens       []*mlx.Array
	pendingCount         int
	pending              *mlx.Scope // holds the lists' arrays until the flush

	// heldHidden is the frontier row's pre-unembed hidden and heldAuxHidden
	// its fusion hidden, carried from the last flush so the first proposal
	// reuses them without a head call.
	heldHidden    *mlx.Array
	heldAuxHidden *mlx.Array

	// pendingMedia holds manifest rows the deferred flush may still embed,
	// on their own handles since prefill releases them after the target's chunk;
	// lastDelivered marks each row's newest delivered end.
	pendingMedia  map[int]batch.MediaItem
	lastDelivered map[int]int
}

func (d *mtpDraftSession) committed(tokens, hiddens *mlx.Array, position int, media []batch.MediaItem) {
	n := tokens.Dim(1)
	d.captureMedia(media, position+n)
	if len(d.drafter.spec.draftKV) > 0 {
		// The pair at slot S fuses token[S+1] with hidden[S], so a run pairs its
		// tokens with its own hiddens shifted one slot back: the first writable
		// token takes the carried frontier hidden, each later token the row
		// before it. Leading tokens whose slot is already buffered or written
		// through (a proposal consumed the run's first token, or a restored
		// prefix sits at the run start) are skipped; a slot below the frontier
		// is a gap bug.
		start := d.committedDraftOffset + d.pendingCount - position + 1
		if start < 0 {
			panic(fmt.Sprintf("mtp: committed run at %d leaves a pair gap at %d", position, d.committedDraftOffset+d.pendingCount))
		}
		if start < n {
			ids := tokens.Slice(mlx.Slice(), mlx.Slice(start, n))
			var h *mlx.Array
			if start == 0 {
				h = mlx.Concatenate([]*mlx.Array{d.frontierHidden, hiddens.Slice(mlx.Slice(), mlx.Slice(0, n-1), mlx.Slice())}, 1)
			} else {
				h = hiddens.Slice(mlx.Slice(), mlx.Slice(start-1, n-1), mlx.Slice())
			}
			d.queueCacheWrites(ids, h)
		}
	}

	d.frontier = position + n
	d.setFrontierHidden(lastHiddenRow(hiddens))
}

// captureMedia holds the run's feature-bearing rows for the deferred
// flush, which embeds them after prefill has released the features. A row
// spanning chunks arrives once per chunk.
func (d *mtpDraftSession) captureMedia(media []batch.MediaItem, end int) {
	if len(d.drafter.spec.draftKV) == 0 {
		return
	}
	for _, item := range media {
		if item.Features == nil {
			continue
		}
		if _, ok := d.pendingMedia[item.Pos]; !ok {
			if d.pendingMedia == nil {
				d.pendingMedia = make(map[int]batch.MediaItem)
				d.lastDelivered = make(map[int]int)
			}
			item.Features = item.Features.Clone()
			d.scope.Attach(item.Features)
			d.pendingMedia[item.Pos] = item
		}
		d.lastDelivered[item.Pos] = end
	}
}

// flushMedia returns the held rows for a flush batch and drops rows the
// flush finishes: fully delivered below embedEnd means never embedded
// again.
func (d *mtpDraftSession) flushMedia(embedEnd int) []batch.MediaItem {
	if len(d.pendingMedia) == 0 {
		return nil
	}
	manifest := make([]batch.MediaItem, 0, len(d.pendingMedia))
	for _, item := range d.pendingMedia {
		manifest = append(manifest, item)
	}
	slices.SortFunc(manifest, func(a, b batch.MediaItem) int { return a.Pos - b.Pos })
	for pos, last := range d.lastDelivered {
		if last <= embedEnd {
			// The flush's forward still reads the row; it dies with the build.
			d.scope.Detach(d.pendingMedia[pos].Features)
			delete(d.pendingMedia, pos)
			delete(d.lastDelivered, pos)
		}
	}
	return manifest
}

func (d *mtpDraftSession) closeMedia() {
	for pos, item := range d.pendingMedia {
		d.scope.Discard(item.Features)
		delete(d.pendingMedia, pos)
		delete(d.lastDelivered, pos)
	}
}

// settle completes any open frontier pair with next — the token after the
// last committed slot — and flushes, leveling the draft caches with the
// target.
func (d *mtpDraftSession) settle(next *mlx.Array) {
	if len(d.drafter.spec.draftKV) == 0 {
		return
	}
	d.queueFrontier(next)
	d.flush()
}

func (d *mtpDraftSession) queueFrontier(next *mlx.Array) {
	if d.frontierHidden != nil && d.frontier-1 == d.committedDraftOffset+d.pendingCount {
		d.queueCacheWrites(next.ExpandDims(-1), d.frontierHidden.Clone())
	}
}

func (d *mtpDraftSession) close() {
	d.flush()
	d.discard()
}

func (d *mtpDraftSession) discard() {
	d.pending.Close()
	d.pending, d.pendingTokens, d.pendingHiddens, d.pendingCount = nil, nil, nil, 0
	d.closeMedia()
	d.setFrontierHidden(nil)
	d.setHeld(nil, nil)
	d.scope.Close()
}

// queueCacheWrites buffers completed draft-cache writes — look-ahead tokens
// fused with their target hiddens — flushing once the buffer reaches the token
// cap so the held hiddens stay bounded. flush coalesces the buffered writes
// into one head forward, so a contiguous run lands in a single draft-cache extend.
func (d *mtpDraftSession) queueCacheWrites(tokens, hiddens *mlx.Array) {
	if d.pending == nil {
		d.pending = mlx.NewScope()
	}
	d.pending.Attach(tokens, hiddens)
	d.pendingTokens = append(d.pendingTokens, tokens)
	d.pendingHiddens = append(d.pendingHiddens, hiddens)
	d.pendingCount += tokens.Dim(1)
	if d.pendingCount >= mtpPendingFlushTokens {
		d.flush()
	}
}

// flush writes the pending pairs to the draft caches in one head forward,
// holding the last row's logits and aux hidden for the next proposal chain.
// The speculative entries a proposal writes past the committed range are
// dropped first, with or without a pending pair: a request can end with a
// proposal whose round never verified, and its draft caches must still end
// level with the target's.
func (d *mtpDraftSession) flush() {
	spec := d.drafter.spec
	for _, c := range spec.draftKV {
		if c.Offset() > d.committedDraftOffset {
			if !c.Restore(nil, d.committedDraftOffset) {
				panic(fmt.Sprintf("mtp: draft cache rewind to %d failed", d.committedDraftOffset))
			}
		}
	}
	if len(d.pendingTokens) == 0 {
		return
	}

	// Evaluating the state forces the draft writes: a session that never
	// drafts would otherwise leave the flush chain unevaluated, holding
	// every hidden until close.
	n := d.pendingCount
	out := mlx.ScopedAsyncEval(func() []*mlx.Array {
		ids, hiddens := d.takePending()
		// The pair at slot S embeds the look-ahead token S+1, so this flush
		// embeds prompt tokens up to committedDraftOffset+len+1.
		hidden, auxHidden := spec.draft.Forward(&batch.Batch{
			InputIDs:     ids,
			SeqOffsets:   []int32{int32(d.committedDraftOffset)},
			SeqQueryLens: []int32{int32(n)},
			Hidden:       hiddens,
			Media:        d.flushMedia(d.committedDraftOffset + n + 1),
			Layout:       d.layout,
		}, cache.Layers(spec.targets), cache.Layers(spec.draftKV))
		out := []*mlx.Array{lastHiddenRow(hidden), lastHiddenRow(auxHidden)}
		for _, c := range spec.draftKV {
			out = append(out, c.State()...)
		}
		return out
	})
	d.setHeld(out[0], out[1])
	d.committedDraftOffset += n
}

// flushMTPBatch coalesces equal-length pending runs without padding their caches.
// Unequal runs and the pending-token cap keep the ordinary one-row flush.
func flushMTPBatch(sessions []*mtpDraftSession) {
	if len(sessions) == 1 {
		sessions[0].flush()
		return
	}
	n := sessions[0].pendingCount
	for _, d := range sessions {
		if d.pendingCount != n {
			panic("mtp: flush rows have different lengths")
		}
	}
	targets, drafts := mtpBatchLayers(sessions)
	for _, d := range sessions {
		for _, c := range d.drafter.spec.draftKV {
			if c.Offset() > d.committedDraftOffset && !c.Restore(nil, d.committedDraftOffset) {
				panic(fmt.Sprintf("mtp: draft cache rewind to %d failed", d.committedDraftOffset))
			}
		}
	}
	out := mlx.ScopedAsyncEval(func() []*mlx.Array {
		rows := make([]*batch.Batch, len(sessions))
		for i, d := range sessions {
			ids, hidden := d.takePending()
			rows[i] = &batch.Batch{
				InputIDs: ids, Hidden: hidden,
				SeqOffsets: []int32{int32(d.committedDraftOffset)}, SeqQueryLens: []int32{int32(n)},
				Media: d.flushMedia(d.committedDraftOffset + n + 1), Layout: d.layout,
			}
		}
		hidden, aux := forwardMTPBatch(sessions, rows, targets, drafts)
		hidden, aux = lastHiddenRow(hidden), lastHiddenRow(aux)
		var out []*mlx.Array
		for i := range sessions {
			index := mlx.FromValues([]int32{int32(i)}, 1)
			out = append(out, hidden.TakeAxis(index, 0), aux.TakeAxis(index, 0))
		}
		for _, d := range sessions {
			for _, c := range d.drafter.spec.draftKV {
				out = append(out, c.State()...)
			}
		}
		return out
	})
	for i, d := range sessions {
		d.setHeld(out[2*i], out[2*i+1])
		d.committedDraftOffset += n
	}
}

// mtpBatchLayers validates both bundles before pending state or owners change.
// The views borrow the owners and remain valid while the cohort stays the same.
func mtpBatchLayers(sessions []*mtpDraftSession) ([]cache.Layer, []cache.Layer) {
	targets, drafts := make([][]cache.Cache, len(sessions)), make([][]cache.Cache, len(sessions))
	for i, d := range sessions {
		targets[i], drafts[i] = d.drafter.spec.targets, d.drafter.spec.draftKV
	}
	targetLayers, err := cache.Batch(targets)
	if err != nil {
		panic(err)
	}
	draftLayers, err := cache.Batch(drafts)
	if err != nil {
		panic(err)
	}
	return targetLayers, draftLayers
}

// forwardMTPBatch uses prevalidated cache views for equal-length input rows.
// Target caches remain read-only; the draft writes only its own cache bundle.
func forwardMTPBatch(sessions []*mtpDraftSession, rows []*batch.Batch, targets, drafts []cache.Layer) (*mlx.Array, *mlx.Array) {
	b := &batch.Batch{}
	ids, hidden := make([]*mlx.Array, len(rows)), make([]*mlx.Array, len(rows))
	for i, row := range rows {
		ids[i], hidden[i] = row.InputIDs, row.Hidden
		b.SeqOffsets = append(b.SeqOffsets, row.SeqOffsets[0])
		b.SeqQueryLens = append(b.SeqQueryLens, row.SeqQueryLens[0])
		if len(row.Layout) > 0 {
			if b.Layout == nil {
				b.Layout = make([]any, len(rows))
			}
			b.Layout[i] = row.Layout[0]
		}
		for _, item := range row.Media {
			item.Seq = i
			b.Media = append(b.Media, item)
		}
	}
	b.InputIDs, b.Hidden = mlx.Concatenate(ids, 0), mlx.Concatenate(hidden, 0)
	return sessions[0].drafter.spec.draft.Forward(b, targets, drafts)
}

// takePending returns the buffered pairs as one batch, advancing past them.
func (d *mtpDraftSession) takePending() (ids, hiddens *mlx.Array) {
	ids = mlx.Concatenate(d.pendingTokens, 1)
	hiddens = mlx.Concatenate(d.pendingHiddens, 1)
	d.pending.Close()
	d.pending, d.pendingTokens, d.pendingHiddens, d.pendingCount = nil, nil, nil, 0
	return ids, hiddens
}

func (d *mtpDraftSession) setFrontierHidden(h *mlx.Array) {
	d.scope.Attach(h)
	d.scope.Discard(d.frontierHidden)
	d.frontierHidden = h
}

// setHeld replaces the held flush outputs, kept until the next flush or close.
func (d *mtpDraftSession) setHeld(hidden, auxHidden *mlx.Array) {
	d.scope.Attach(hidden, auxHidden)
	d.scope.Discard(d.heldHidden, d.heldAuxHidden)
	d.heldHidden, d.heldAuxHidden = hidden, auxHidden
}

// propose drafts a token chain after the not-yet-validated current token.
// A head with draft caches settles the frontier pair first, so its first step
// reuses the held frontier row with no head call; a cacheless head re-attends
// the target caches read-only, anchored at the last committed slot.
func (d *mtpDraftSession) propose(current *mlx.Array, maxTokens int) *draftCandidates {
	if maxTokens <= 0 || d.frontierHidden == nil {
		return nil
	}
	spec := d.drafter.spec
	r := spec.r

	if len(spec.draftKV) > 0 {
		d.settle(current)
		if d.heldHidden == nil {
			return nil
		}
	}

	var candidates *draftCandidates
	mlx.ScopedArrays(func() []*mlx.Array {
		lastToken := current.ExpandDims(-1)
		lastHidden := d.frontierHidden
		draftDists := make([]sampler.Distribution, 0, maxTokens)
		var prefix *mlx.Array

		for i := range maxTokens {
			var hidden, auxHidden *mlx.Array
			if i == 0 && len(spec.draftKV) > 0 {
				// The settle flush already produced the frontier row; reuse it
				// instead of re-running the head.
				hidden, auxHidden = d.heldHidden, d.heldAuxHidden
			} else {
				// A head with draft caches writes each draft token to the next
				// draft-cache slot, advancing one per step from the last committed
				// slot (the held i==0 step stands in for that slot). A cacheless
				// head stays at the last committed slot every step, re-attending
				// the committed prefix read-only ("single-position").
				pos := d.frontier - 1
				if len(spec.draftKV) > 0 {
					pos = d.frontier - 1 + i
				}
				hidden, auxHidden = spec.draft.Forward(&batch.Batch{
					InputIDs:     lastToken,
					SeqOffsets:   []int32{int32(pos)},
					SeqQueryLens: []int32{1},
					Hidden:       lastHidden,
					Layout:       d.layout,
				}, cache.Layers(spec.targets), cache.Layers(spec.draftKV))
			}
			// Unembed only the row being sampled, never the batch.
			stepLogits := spec.draft.Unembed(hidden).Squeeze(1)
			lastHidden = auxHidden
			// The chain's earlier drafts ride along as the row's history, so
			// penalties shape proposals the same way they shape validation.
			dist := r.Sampler.Distribution(spec.slotID, stepLogits, prefix)
			nextToken := r.Sampler.SampleDistribution(spec.slotID, dist)

			lastToken = nextToken.ExpandDims(-1)
			draftDists = append(draftDists, dist)
			if prefix == nil {
				prefix = lastToken
			} else {
				prefix = prefix.Concatenate(1, lastToken)
			}
		}
		candidates = &draftCandidates{
			tokens: prefix,
			dist:   sampler.ConcatenateDistributions(draftDists),
		}
		return candidates.Arrays()
	})
	return candidates
}

func lastHiddenRow(hidden *mlx.Array) *mlx.Array {
	return hidden.Slice(mlx.Slice(), mlx.Slice(hidden.Dim(1)-1), mlx.Slice())
}

// proposeMTPBatch advances every row one draft position at a time. Sampling
// history, RNG and the speculative cache frontier still belong to each session.
func proposeMTPBatch(sessions []*mtpDraftSession, current []*mlx.Array, n int) []*draftCandidates {
	targets, drafts := mtpBatchLayers(sessions)
	cached := len(sessions[0].drafter.spec.draftKV) > 0
	if cached {
		for i, d := range sessions {
			d.queueFrontier(current[i])
		}
		for i, d := range sessions {
			if d.pendingCount == 0 {
				continue
			}
			group := []*mtpDraftSession{d}
			for _, peer := range sessions[i+1:] {
				if peer.pendingCount == d.pendingCount {
					group = append(group, peer)
				}
			}
			flushMTPBatch(group)
		}
	}
	candidates := make([]*draftCandidates, len(sessions))
	mlx.ScopedAsyncEval(func() []*mlx.Array {
		rows := make([]*batch.Batch, len(sessions))
		prefix := make([]*mlx.Array, len(sessions))
		dists := make([][]sampler.Distribution, len(sessions))
		for i, d := range sessions {
			rows[i] = &batch.Batch{
				InputIDs: current[i].ExpandDims(-1), Hidden: d.frontierHidden,
				SeqOffsets: []int32{int32(d.frontier - 1)}, SeqQueryLens: []int32{1}, Layout: d.layout,
			}
		}
		for step := range n {
			var hidden, aux *mlx.Array
			if step == 0 && cached {
				h, a := make([]*mlx.Array, len(sessions)), make([]*mlx.Array, len(sessions))
				for i, d := range sessions {
					h[i], a[i] = d.heldHidden, d.heldAuxHidden
				}
				hidden, aux = mlx.Concatenate(h, 0), mlx.Concatenate(a, 0)
			} else {
				hidden, aux = forwardMTPBatch(sessions, rows, targets, drafts)
			}
			logits := sessions[0].drafter.spec.draft.Unembed(hidden)
			for i, d := range sessions {
				spec := d.drafter.spec
				rowLogits := logits.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice()).Squeeze(1)
				dist := spec.r.Sampler.Distribution(spec.slotID, rowLogits, prefix[i])
				token := spec.r.Sampler.SampleDistribution(spec.slotID, dist).ExpandDims(-1)
				dists[i] = append(dists[i], dist)
				if prefix[i] == nil {
					prefix[i] = token
				} else {
					prefix[i] = prefix[i].Concatenate(1, token)
				}
				rows[i].InputIDs = token
				rows[i].Hidden = aux.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
				if cached {
					rows[i].SeqOffsets[0] = int32(d.frontier + step)
				}
			}
		}
		var arrays []*mlx.Array
		for i := range sessions {
			candidates[i] = &draftCandidates{tokens: prefix[i], dist: sampler.ConcatenateDistributions(dists[i])}
			arrays = append(arrays, candidates[i].Arrays()...)
		}
		return arrays
	})
	return candidates
}
