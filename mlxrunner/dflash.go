package mlxrunner

import (
	"fmt"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// dflashPendingFlushTokens bounds the held feature rows between flushes.
const dflashPendingFlushTokens = 256

// DFlash2's learned selector uses seven proposals per round.
const dflash2Depth = 7

// dflashBatchSelector advances independent selector states together. Each
// choose call receives an equal, contiguous run of candidate rows per request.
// Results follow BlockSelector.Select: candidate IDs may be nil only for
// probabilities in full vocabulary order.
type dflashBatchSelector interface {
	SelectBatch(hidden, logits, anchor *mlx.Array, choose func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array)) (tokens, ids, probs *mlx.Array)
}

type dflashBatchModel interface {
	ForwardBatch([]*batch.Batch, [][]cache.Cache) *mlx.Array
}

// dflashDrafter drafts with a block-diffusion draft model (DFlash): one
// forward proposes a whole block. A context-cache entry depends only on its
// own position, so the trie keys need no look-ahead.
type dflashDrafter struct {
	spec      *speculation
	blockSize int
	maskToken int32
}

func newDFlashDrafter(s *speculation, draft model.BlockDraft) *dflashDrafter {
	blockSize, maskToken := draft.BlockParams()
	return &dflashDrafter{spec: s, blockSize: blockSize, maskToken: maskToken}
}

func (d *dflashDrafter) draftLimit() int { return d.blockSize - 1 }

// open returns a session synced to the draft caches' restored offset.
func (d *dflashDrafter) open(layout []any) draftSession {
	s := &dflashDraftSession{drafter: d, layout: layout}
	if kv := d.spec.draftKV; len(kv) > 0 {
		s.ctxOffset = kv[0].Offset()
	}
	return s
}

// dflashDraftSession runs one request's drafting. A context entry at slot S
// derives only from the features at S; ctxOffset+pendingCount is the slot
// after the last reported token.
type dflashDraftSession struct {
	drafter *dflashDrafter
	layout  []any

	// ctxOffset is the slot after the last feature row written; pendingCount
	// rows are buffered past it.
	ctxOffset       int
	pendingFeatures []*mlx.Array
	pendingCount    int
	pending         *mlx.Scope // holds the rows until the flush

	// blockOutstanding tracks the proposal's scheduled rollback point, which
	// commitBlock has to drain even when it needs no rewind.
	blockOutstanding bool

	// ahead is the next proposal, drafted behind the verification that
	// decides its context.
	ahead *dflashAhead
	// verified is every row of the lone verification whose accepted rows are
	// all that is pending, or nil.
	verified *mlx.Array
}

var _ aheadSession = (*dflashDraftSession)(nil)

// dflashAheadModel is a block draft that can propose before the host knows
// how many of the verified rows were accepted.
type dflashAheadModel interface {
	ForwardAhead(b *batch.Batch, count *mlx.Array, caches []cache.Layer) (hidden *mlx.Array, keys, values []*mlx.Array)
	CommitContext(offset, rows int, keys, values []*mlx.Array, caches []cache.Layer)
}

// dflashVerifiedModel drafts after a verification from every row it
// verified, as a block drafted ahead does.
type dflashVerifiedModel interface {
	ForwardVerified(b *batch.Batch, rows int, caches []cache.Layer) *mlx.Array
}

// dflashAhead is a proposal built on a verification's unread outcome.
type dflashAhead struct {
	scope      *mlx.Scope
	candidates *draftCandidates
	// keys and values are every layer's context rows for the verified rows;
	// count of them were accepted, and current is the token after them.
	keys, values   []*mlx.Array
	count, current *mlx.Array
	position, n    int
	// draws spans the proposal's place in the seeded RNG stream, which it
	// takes only on adoption.
	draws [2]uint64
}

func (a *dflashAhead) arrays() []*mlx.Array {
	arrays := append(a.candidates.Arrays(), a.count, a.current)
	return append(append(arrays, a.keys...), a.values...)
}

// proposeAhead drafts the next round's block from a verification still on
// the device. features are every verified row's taps; the accepted prefix,
// which the host has not read, masks them and picks the token the block
// follows. The GPU then runs the proposal right behind the verification
// instead of idling while the host reads the outcome and builds it. n is the
// next round's draft count and cut its confidence cut. It returns the
// proposal's count and token, queued before its draft so adoption reads them
// without waiting for it, and the draft's arrays; nils when the round cannot
// take the path.
func (d *dflashDraftSession) proposeAhead(features, accepted, residual, bonus *mlx.Array, position, n int, cut bool) (outcome, drafted []*mlx.Array) {
	d.dropAhead()
	spec := d.drafter.spec
	draft, ok := spec.draft.(dflashAheadModel)
	if !ok || d.pendingCount != 0 || d.ctxOffset != position || features.Dim(0) != 1 {
		return nil, nil
	}
	n = min(n, d.drafter.blockSize-1)
	d.commitBlock()
	// The first rejected draft's place is how many were accepted.
	one := mlx.FromValues([]int32{1}, 1)
	rejected := one.Subtract(mlx.Flatten(accepted).AsType(mlx.DTypeInt32))
	keep := rejected.Concatenate(0, one).Argmax(0, false).AsType(mlx.DTypeInt32).Reshape(1)
	count := keep.Add(one)
	current := mlx.Flatten(residual).Concatenate(0, mlx.Flatten(bonus)).AsType(mlx.DTypeInt32).TakeAxis(keep, 0)
	mlx.AsyncEval(count, current)
	hidden, keys, values := draft.ForwardAhead(d.block(current, features, position, n), count, cache.Layers(spec.draftKV))
	if hidden == nil {
		return nil, nil
	}
	// The proposal's draws are provisional: a dropped proposal leaves the
	// seeded stream where drafting after the verification would find it.
	sampler, slot := spec.r.Sampler, spec.slotID
	from := sampler.RandomPosition(slot)
	defer sampler.SetRandomPosition(slot, from)
	candidates := d.selectBlock(hidden, current, n)
	to := sampler.RandomPosition(slot)
	if cut && candidates.dist.IDs != nil && candidates.dist.Probs != nil {
		candidates.chosen = chosenProbsGraph(candidates)
	}
	d.ahead = &dflashAhead{candidates: candidates, keys: keys, values: values, count: count, current: current, position: position, n: n, draws: [2]uint64{from, to}}
	return []*mlx.Array{count, current}, d.ahead.arrays()
}

// holdAhead keeps the proposal's arrays past the round that built them.
func (d *dflashDraftSession) holdAhead() {
	if d.ahead != nil && d.ahead.scope == nil {
		d.ahead.scope = mlx.NewScope()
		d.ahead.scope.Attach(d.ahead.arrays()...)
	}
}

func (d *dflashDraftSession) dropAhead() {
	if d.ahead != nil {
		a := d.ahead
		d.ahead = nil
		a.scope.Close()
	}
}

// adoptAhead returns the proposal drafted behind the last verification when
// the round it assumed is the one that happened: the same accepted rows, the
// same next token, the same block, and no draw from the seeded stream since.
// Its context rows then go to the caches and its draws to the stream.
func (d *dflashDraftSession) adoptAhead(current *mlx.Array, n int) *draftCandidates {
	a := d.ahead
	if a == nil || a.scope == nil {
		return nil
	}
	spec := d.drafter.spec
	sampler, slot := spec.r.Sampler, spec.slotID
	if n != a.n || d.ctxOffset != a.position || d.blockOutstanding || sampler.RandomPosition(slot) != a.draws[0] ||
		d.pendingCount != int(a.count.Int()) || a.current.Int() != current.Int() {
		d.dropAhead()
		return nil
	}
	rows := d.pendingCount
	d.ahead = nil
	scope := a.scope
	defer func() {
		if scope != nil {
			closeIgnoringPanic(scope.Close)
		}
	}()
	spec.draft.(dflashAheadModel).CommitContext(d.ctxOffset, rows, a.keys, a.values, cache.Layers(spec.draftKV))
	sampler.SetRandomPosition(slot, a.draws[1])
	d.dropPending()
	// The caller owns the proposal as it owns one drafted the usual way.
	a.scope.Detach(a.candidates.Arrays()...)
	s := scope
	scope = nil
	s.Close()
	return a.candidates
}

// committed ignores the media manifest: a context row derives from the
// target hidden at its slot, which already carries any image content.
func (d *dflashDraftSession) committed(tokens, features *mlx.Array, position int, _ []batch.MediaItem) {
	d.verified = nil
	n := tokens.Dim(1)
	// Skip leading rows the session already has (a restored prefix). A run
	// that starts past the frontier would leave a gap, which is a bug.
	start := d.ctxOffset + d.pendingCount - position
	if start < 0 {
		panic(fmt.Sprintf("dflash: committed run at %d leaves a context gap at %d", position, d.ctxOffset+d.pendingCount))
	}
	if start < n {
		f := features.Slice(mlx.Slice(), mlx.Slice(start, n), mlx.Slice())
		if d.pending == nil {
			d.pending = mlx.NewScope()
		}
		d.pending.Attach(f)
		d.pendingFeatures = append(d.pendingFeatures, f)
		d.pendingCount += n - start
		if d.pendingCount >= dflashPendingFlushTokens {
			d.flush()
		}
	}
}

// committedVerified is committed for a lone verification's accepted rows,
// with every row it verified. While those rows are all that is pending, the
// next block projects every verified row and keeps the accepted ones, as a
// block drafted ahead does, so drafting ahead or after gives the same bits.
func (d *dflashDraftSession) committedVerified(tokens, features, verified *mlx.Array, position int) {
	fresh := d.pendingCount == 0 && d.ctxOffset == position
	d.committed(tokens, features, position, nil)
	if fresh && d.pendingCount == tokens.Dim(1) && verified.Dim(0) == 1 {
		d.pending.Attach(verified)
		d.verified = verified
	}
}

// settle writes buffered rows through, leveling the draft caches with the
// target's; next is unused.
func (d *dflashDraftSession) settle(_ *mlx.Array) {
	d.flush()
}

func (d *dflashDraftSession) close() {
	d.dropAhead()
	d.flush()
}

// takePending returns the buffered rows, advancing ctxOffset past them.
func (d *dflashDraftSession) takePending() *mlx.Array {
	if len(d.pendingFeatures) == 0 {
		return nil
	}
	features := mlx.Concatenate(d.pendingFeatures, 1)
	d.dropPending()
	return features
}

// dropPending advances ctxOffset past the buffered rows and releases them.
func (d *dflashDraftSession) dropPending() {
	p := d.pending
	d.pending, d.pendingFeatures, d.verified = nil, nil, nil
	d.ctxOffset += d.pendingCount
	d.pendingCount = 0
	p.Close()
}

// abort releases owned scopes and any unconsumed block schedule while
// unwinding a panic, without flushing pending rows into partially updated
// caches.
func (d *dflashDraftSession) abort() {
	if d.ahead != nil {
		closeIgnoringPanic(d.dropAhead)
	}
	if d.pending != nil || len(d.pendingFeatures) > 0 || d.verified != nil || d.pendingCount != 0 {
		p := d.pending
		d.pending, d.pendingFeatures, d.verified, d.pendingCount = nil, nil, nil, 0
		closeIgnoringPanic(p.Close)
	}
	if d.blockOutstanding {
		d.blockOutstanding = false
		discardScheduledSnapshots(d.drafter.spec.draftKV)
	}
}

// commitBlock rewinds the round's block out of the draft caches; the caches
// keep only context rows, and accepted tokens arrive as context later. Every
// write path must run this first, otherwise the new rows land after the block
// and the cache contents no longer match their positions.
func (d *dflashDraftSession) commitBlock() {
	if !d.blockOutstanding {
		return
	}
	d.blockOutstanding = false
	commitSpeculation(d.drafter.spec.draftKV, 0, 1, d.ctxOffset)
}

// flush rewinds the round's block, then writes the pending rows in one
// context-only forward. The block is rewound even when nothing is pending.
func (d *dflashDraftSession) flush() {
	completed := false
	defer func() {
		if !completed {
			d.abort()
		}
	}()
	spec := d.drafter.spec
	d.commitBlock()

	if len(d.pendingFeatures) == 0 {
		completed = true
		return
	}
	offset := d.ctxOffset
	// Evaluating the cache state forces the writes: a session that never
	// drafts would otherwise leave the flush chain unevaluated, holding
	// every feature until close.
	mlx.ScopedAsyncEval(func() []*mlx.Array {
		spec.draft.Forward(&batch.Batch{
			SeqOffsets: []int32{int32(offset)},
			Hidden:     d.takePending(),
			Layout:     d.layout,
		}, cache.Layers(spec.targets), cache.Layers(spec.draftKV))
		state := make([]*mlx.Array, 0, 2*len(spec.draftKV))
		for _, c := range spec.draftKV {
			state = append(state, c.State()...)
		}
		return state
	})
	completed = true
}

// propose drafts a block after the not-yet-validated current token, one
// forward filling every mask position.
func (d *dflashDraftSession) propose(current *mlx.Array, maxTokens int) *draftCandidates {
	spec := d.drafter.spec
	blockSize := d.drafter.blockSize

	n := min(maxTokens, blockSize-1)
	if n <= 0 || d.ctxOffset+d.pendingCount == 0 {
		return nil
	}
	completed := false
	defer func() {
		if !completed {
			d.abort()
		}
	}()
	if adopted := d.adoptAhead(current, n); adopted != nil {
		completed = true
		return adopted
	}
	var candidates *draftCandidates
	mlx.ScopedArrays(func() []*mlx.Array {
		hidden := d.forwardVerified(current, n)
		if hidden == nil {
			hidden, _ = spec.draft.Forward(d.prepareBlock(current, n), cache.Layers(spec.targets), cache.Layers(spec.draftKV))
		}
		// The GPU runs the draft layer while the host builds the head and
		// the selection.
		mlx.AsyncEval(hidden)
		candidates = d.selectBlock(hidden, current, n)
		return candidates.Arrays()
	})
	completed = true
	return candidates
}

// forwardVerified drafts the block from every row of the verification whose
// accepted rows are pending, writing those rows, or returns nil.
func (d *dflashDraftSession) forwardVerified(current *mlx.Array, n int) *mlx.Array {
	spec := d.drafter.spec
	draft, ok := spec.draft.(dflashVerifiedModel)
	if !ok || d.verified == nil {
		return nil
	}
	d.dropAhead()
	d.commitBlock()
	hidden := draft.ForwardVerified(d.block(current, d.verified, d.ctxOffset, n), d.pendingCount, cache.Layers(spec.draftKV))
	if hidden != nil {
		d.dropPending()
	}
	return hidden
}

// block is the draft input for n drafts after current, with context
// features at position.
func (d *dflashDraftSession) block(current, features *mlx.Array, position, n int) *batch.Batch {
	// Changing the mask count changes a bidirectional draft's predictions.
	// An adaptive selector consumes a prefix after the full draft forward.
	if d.drafter.spec.depth.block {
		n = d.drafter.blockSize - 1
	}
	masks := make([]int32, n)
	for i := range masks {
		masks[i] = d.drafter.maskToken
	}
	return &batch.Batch{
		InputIDs:     current.ExpandDims(-1).Concatenate(1, mlx.FromValues(masks, 1, n)),
		SeqOffsets:   []int32{int32(position)},
		SeqQueryLens: []int32{int32(n + 1)},
		Hidden:       features,
		Layout:       d.layout,
	}
}

func (d *dflashDraftSession) prepareBlock(current *mlx.Array, n int) *batch.Batch {
	d.dropAhead()
	d.commitBlock()
	offset := d.ctxOffset
	b := d.block(current, d.takePending(), offset, n)
	scheduleSpeculation(d.drafter.spec.draftKV, d.ctxOffset, 1)
	d.blockOutstanding = true
	return b
}

// proposeDFlashBatch shares the forward and vocabulary projection, while each
// row keeps its own selector sampling stream and rollback boundary. The
// forward drafts n masks; only the first selected are projected and proposed.
func proposeDFlashBatch(sessions []*dflashDraftSession, current []*mlx.Array, n, selected int) []*draftCandidates {
	spec := sessions[0].drafter.spec
	draft := spec.draft.(dflashBatchModel)
	candidates := make([]*draftCandidates, len(sessions))
	completed := false
	entered := 0
	defer func() {
		if completed {
			return
		}
		for _, session := range sessions[:entered] {
			session.abort()
		}
	}()
	mlx.ScopedAsyncEval(func() []*mlx.Array {
		rows := make([]*batch.Batch, len(sessions))
		caches := make([][]cache.Cache, len(sessions))
		for i, session := range sessions {
			entered = i + 1
			rows[i] = session.prepareBlock(current[i], n)
			caches[i] = session.drafter.spec.draftKV
		}
		hidden := draft.ForwardBatch(rows, caches).Slice(mlx.Slice(), mlx.Slice(1, selected+1), mlx.Slice())
		logits := spec.draft.Unembed(hidden)
		if selector, ok := draft.(dflashBatchSelector); ok {
			anchor := mlx.Concatenate(current, 0)
			tokens, ids, probabilities := selector.SelectBatch(hidden, logits, anchor, func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
				tokens, distributions := make([]*mlx.Array, len(sessions)), make([]*mlx.Array, len(sessions))
				per := ids.Dim(0) / len(sessions)
				for i, session := range sessions {
					row := mlx.Slice(i*per, (i+1)*per)
					tokens[i], distributions[i] = spec.r.selectorChoice(session.drafter.spec.slotID,
						ids.Slice(row, mlx.Slice()), scores.Slice(row, mlx.Slice()))
				}
				return mlx.Concatenate(tokens, 0), mlx.Concatenate(distributions, 0)
			})
			var arrays []*mlx.Array
			for i := range sessions {
				row := mlx.Slice(i, i+1)
				var candidateIDs *mlx.Array
				if ids != nil {
					candidateIDs = ids.Slice(row, mlx.Slice(), mlx.Slice()).Squeeze(0)
				}
				candidates[i] = spec.r.selectorCandidates(sessions[i].drafter.spec.slotID,
					tokens.Slice(row, mlx.Slice()), candidateIDs,
					probabilities.Slice(row, mlx.Slice(), mlx.Slice()).Squeeze(0))
				arrays = append(arrays, candidates[i].Arrays()...)
			}
			return arrays
		}
		var arrays []*mlx.Array
		for i, session := range sessions {
			h := hidden.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
			l := logits.Slice(mlx.Slice(i, i+1), mlx.Slice(), mlx.Slice())
			candidates[i] = session.selectCandidates(h, l, current[i])
			arrays = append(arrays, candidates[i].Arrays()...)
		}
		return arrays
	})
	completed = true
	return candidates
}

// selectBlock samples the proposal from a draft forward's block rows.
func (d *dflashDraftSession) selectBlock(hidden, current *mlx.Array, n int) *draftCandidates {
	// Row i predicts the token at its own position; the anchor row is unused.
	// An adaptive selector consumes only the first n rows, so only they are
	// projected onto the vocabulary.
	hidden = hidden.Slice(mlx.Slice(), mlx.Slice(1, n+1), mlx.Slice())
	return d.selectCandidates(hidden, d.drafter.spec.draft.Unembed(hidden), current)
}

func (d *dflashDraftSession) selectCandidates(hidden, logits, current *mlx.Array) *draftCandidates {
	spec := d.drafter.spec
	r := spec.r
	if selector, ok := spec.draft.(model.BlockSelector); ok {
		tokens, ids, probs := selector.Select(hidden, logits, current, func(ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
			return r.selectorChoice(spec.slotID, ids, scores)
		})
		if ids != nil {
			ids = ids.Squeeze(0)
		}
		return r.selectorCandidates(spec.slotID, tokens, ids, probs.Squeeze(0))
	}
	// Independent DFlash rows see the committed history, without the other
	// rows of the block contributing to penalties.
	dist := r.Sampler.Distribution(spec.slotID, logits, nil)
	tokens := r.Sampler.SampleDistribution(spec.slotID, dist)
	return &draftCandidates{
		tokens: tokens.ExpandDims(0),
		dist:   dist,
	}
}

// selectorChoice draws one request's tokens from a selector's candidate scores.
// A greedy draw is a point mass, so its probabilities are the drafter's
// softmax, which the confidence cut reads in place of the point mass.
func (r *Runner) selectorChoice(slotID int, ids, scores *mlx.Array) (*mlx.Array, *mlx.Array) {
	tokens, dist := r.Sampler.SampleCandidates(slotID, ids, scores)
	if r.Sampler.Greedy(slotID) {
		return tokens, mlx.SoftmaxAxis(scores.AsType(mlx.DTypeFloat32), -1, true)
	}
	return tokens, dist.Probs
}

// selectorCandidates keeps the proposal distribution separate from the
// drafter confidence used to shorten a block before verification.
// Under greedy decoding the point mass is rebuilt from the chosen tokens
// wherever the selector reports its candidate IDs.
func (r *Runner) selectorCandidates(slotID int, tokens, ids, probs *mlx.Array) *draftCandidates {
	c := &draftCandidates{tokens: tokens}
	if ids != nil && r.Sampler.Greedy(slotID) {
		c.confidence = probs
		chosen := ids.Equal(tokens.Reshape(-1, 1)).AsType(mlx.DTypeInt32).Argmax(-1, true)
		probs = mlx.Arange(0, float64(ids.Dim(-1)), 1, mlx.DTypeInt32).Equal(chosen).AsType(mlx.DTypeFloat32)
	}
	c.dist = sample.Distribution{IDs: ids, Probs: probs}
	return c
}
