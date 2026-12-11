package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// A checkpoint is self-contained: a disk eviction cannot strand the suffix of
// another conversation without its prefix. Files contain exact cache state,
// token keys, and strong media identities, never model weights or MLX handles.
type checkpointRecord struct {
	Identity  string
	Lookahead int
	User      bool
	Keys      []trieKey
	Media     []checkpointMedia
	Layers    []checkpointLayer
}

type checkpointMedia struct {
	Position, Length int
	Digest           [32]byte
}

type checkpointLayer struct {
	Kind     string
	Segments []checkpointSegment
}

type checkpointSegment struct {
	State   cache.SnapshotData
	Tensors []mlx.TensorExtent
}

type savedCheckpoint struct {
	file     *mlx.TensorFile
	record   checkpointRecord
	used     time.Time
	pins     int
	size     int64
	metadata int
}

// touch also protects a resident cache hit from racing disk expiration.
func (s *savedCheckpoint) touch() bool {
	lease, err := lockCheckpoint(s.file.Path(), false)
	if err != nil || lease == nil {
		return false
	}
	defer lease.Close()
	now := time.Now()
	if err := os.Chtimes(lease.Name(), now, now); err != nil {
		return false
	}
	s.used = now
	return true
}

// checkpointCache owns only disk metadata. Request slots keep their existing
// resident tries and share this index, so increasing parallelism does not
// multiply recovery metadata or disk quotas.
type checkpointCache struct {
	store    *cacheDiskStore
	identity string
	saved    []*savedCheckpoint
	bytes    int64
	metadata int
	ready    chan struct{}
	job      *checkpointWrite
}

func openCheckpointCache(ctx context.Context, store *cacheDiskStore, identity string, caches []cache.Cache, ready chan struct{}) (*checkpointCache, error) {
	guard, err := store.lock(ctx)
	if err != nil {
		return nil, err
	}
	defer guard.Close()
	d := &checkpointCache{store: store, identity: identity, ready: ready}
	entries, err := os.ReadDir(store.dir)
	if err != nil {
		return nil, err
	}
	var metadataBytes int
	type checkpointFile struct {
		name string
		info os.FileInfo
	}
	var files []checkpointFile
	for _, entry := range entries {
		if entry.IsDir() || entry.Type()&os.ModeSymlink != 0 || filepath.Ext(entry.Name()) != ".kv" {
			continue
		}
		if info, err := entry.Info(); err == nil {
			files = append(files, checkpointFile{entry.Name(), info})
		}
	}
	slices.SortFunc(files, func(a, b checkpointFile) int { return b.info.ModTime().Compare(a.info.ModTime()) })
	for _, entry := range files {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		path := filepath.Join(store.dir, entry.name)
		file, metadata, err := mlx.OpenTensorFile(path)
		if err != nil {
			_ = removeCacheCheckpoint(path, entry.info.ModTime())
			continue
		}
		var record checkpointRecord
		err = json.Unmarshal(metadata, &record)
		if err == nil {
			err = record.validate(identity, caches, file.Size())
		}
		if err != nil {
			file.Close()
			_ = removeCacheCheckpoint(path, entry.info.ModTime())
			continue
		}
		metadataBytes += len(metadata)
		if len(d.saved) >= maxCheckpointFiles || metadataBytes > maxCheckpointMetadata {
			file.Close()
			continue
		}
		d.saved = append(d.saved, &savedCheckpoint{file: file, record: record, used: entry.info.ModTime(), size: entry.info.Size(), metadata: len(metadata)})
		d.bytes += entry.info.Size()
		d.metadata += len(metadata)
	}
	return d, nil
}

func (r checkpointRecord) validate(identity string, caches []cache.Cache, size int64) error {
	if r.Identity != identity || len(r.Keys) == 0 || len(r.Keys) > maxCheckpointTokens || len(r.Layers) != len(caches) || r.Lookahead < 0 || r.Lookahead > 1 {
		return fmt.Errorf("incompatible checkpoint")
	}
	end := len(r.Keys)
	tensors := 0
	for i, layer := range r.Layers {
		if caches[i] == nil {
			if layer.Kind != "" || len(layer.Segments) != 0 {
				return fmt.Errorf("state for stateless cache layer %d", i)
			}
			continue
		}
		if _, ok := caches[i].(cache.SnapshotCodec); !ok || layer.Kind != fmt.Sprintf("%T", caches[i]) || len(layer.Segments) == 0 || len(layer.Segments) > end {
			return fmt.Errorf("incompatible checkpoint layer %d", i)
		}
		offset := 0
		for _, segment := range layer.Segments {
			state := segment.State
			if state.End <= state.Start || state.End > end || state.Start < 0 || state.SequenceAxis < -1 || state.SequenceAxis > 7 || state.Cursor < 0 {
				return fmt.Errorf("invalid checkpoint bounds")
			}
			if state.SequenceAxis >= 0 && state.Start != offset || state.SequenceAxis == -1 && len(layer.Segments) != 1 {
				return fmt.Errorf("discontinuous checkpoint layer")
			}
			if len(segment.Tensors) == 0 || len(segment.Tensors) > 8 {
				return fmt.Errorf("invalid checkpoint tensor count")
			}
			for _, e := range segment.Tensors {
				if err := e.Validate(size); err != nil {
					return err
				}
				tensors++
			}
			offset = state.End
		}
		if offset != end {
			return fmt.Errorf("incomplete checkpoint layer")
		}
	}
	if tensors == 0 {
		return fmt.Errorf("empty checkpoint")
	}
	last := 0
	for _, m := range r.Media {
		if m.Position < last || m.Length <= 0 || m.Position > end || m.Length > maxCheckpointTokens-m.Position || m.Digest == ([32]byte{}) {
			return fmt.Errorf("invalid checkpoint media identity")
		}
		last = m.Position + m.Length
	}
	media := 0
	for pos := range end + r.Lookahead {
		var token uint32
		if r.Lookahead == 0 {
			token = uint32(r.Keys[pos])
		} else if pos < end {
			token = uint32(uint64(r.Keys[pos]) >> 32)
		} else {
			token = uint32(r.Keys[pos-1])
		}
		for media < len(r.Media) && r.Media[media].Position+r.Media[media].Length <= pos {
			media++
		}
		covered := media < len(r.Media) && r.Media[media].Position <= pos
		if (token>>31 != 0) != covered {
			return fmt.Errorf("checkpoint token lacks matching media identity")
		}
	}
	return nil
}

// trim bounds this runner's metadata index. Disk eviction belongs to the shared
// store; a peer may still be using a checkpoint absent from this local index.
func (d *checkpointCache) trim() bool {
	fits := func() bool {
		return len(d.saved) < maxCheckpointFiles && d.metadata <= maxCheckpointMetadata-mlx.TensorFileMetadataLimit
	}
	slices.SortStableFunc(d.saved, func(a, b *savedCheckpoint) int { return a.used.Compare(b.used) })
	for _, s := range slices.Clone(d.saved) {
		if fits() {
			return true
		}
		if s.pins == 0 {
			d.forget(s)
		}
	}
	return fits()
}

func (d *checkpointCache) remove(s *savedCheckpoint) {
	if !removeCacheCheckpoint(s.file.Path(), time.Time{}) {
		return // An active restore can defer deletion.
	}
	d.forget(s)
}

func (d *checkpointCache) forget(s *savedCheckpoint) {
	s.file.Close()
	if i := slices.Index(d.saved, s); i >= 0 {
		d.bytes -= s.size
		d.metadata -= s.metadata
		d.saved = slices.Delete(d.saved, i, i+1)
	}
}

// checkpointState borrows a complete prefix from the trie, using live storage
// where available. Historical KV edges are written separately so saving another
// conversation never needs a full-prefix concatenation or a second cache owner.
// Eviction can discard the source at any time; the writer then abandons its file.
func checkpointState(c *prefixCache, node *trieNode) ([][]cache.SnapshotData, error) {
	states := make([][]cache.SnapshotData, len(c.caches))
	for i := range c.caches {
		data, err := checkpointLayerState(c, node, i)
		if err != nil {
			return nil, err
		}
		states[i] = data
	}
	return states, nil
}

func checkpointRetained(c *prefixCache, node *trieNode) bool {
	if node == nil || node.endOffset <= 0 {
		return false
	}
	for node.parent != nil {
		node = node.parent
	}
	return node == c.root
}

func checkpointLayerState(c *prefixCache, node *trieNode, i int) ([]cache.SnapshotData, error) {
	if !checkpointRetained(c, node) {
		return nil, context.Canceled
	}
	layer := c.caches[i]
	if layer == nil {
		return nil, nil
	}
	codec, ok := layer.(cache.SnapshotCodec)
	if !ok {
		return nil, fmt.Errorf("cache layer %T has no persistence codec", layer)
	}
	data := codec.SnapshotData(nil)
	if slices.Contains(c.activePath, node) && data.SequenceAxis >= 0 && data.Start == 0 && data.End >= node.endOffset {
		for j, a := range data.Arrays {
			start := make([]int32, a.NumDims())
			stop := make([]int32, a.NumDims())
			for k, dim := range a.Dims() {
				stop[k] = int32(dim)
			}
			stop[data.SequenceAxis] = int32(node.endOffset)
			data.Arrays[j] = mlx.SliceStartStop(a, start, stop)
		}
		data.End = node.endOffset
		return []cache.SnapshotData{data}, nil
	}
	var states []cache.SnapshotData
	for n := node; n.parent != nil; n = n.parent {
		if i >= len(n.snapshots) || n.snapshots[i] == nil {
			return nil, context.Canceled
		}
		data := codec.SnapshotData(n.snapshots[i])
		if data.End != n.endOffset || len(data.Arrays) == 0 || slices.Contains(data.Arrays, nil) {
			return nil, context.Canceled
		}
		states = append(states, data)
		if data.SequenceAxis < 0 {
			break // Recurrent and rotating snapshots contain the whole state.
		}
		if data.Start != n.startOffset() {
			return nil, context.Canceled
		}
	}
	slices.Reverse(states)
	return states, nil
}

type checkpointWrite struct {
	pending              *pendingCheckpoint
	cache                *prefixCache
	node                 *trieNode
	epoch                uint64
	record               checkpointRecord
	file                 *mlx.TensorFile
	reservation          *cacheReservation
	writer               *mlx.TensorWriter
	layer, segment, part int
	counts               [][]int
	ctx                  context.Context //nolint:containedctx // A queued write owns cancellation until its background I/O has drained.
	cancel               context.CancelFunc
	done                 chan checkpointIOResult
	metadata             int
	started              time.Time
	staging              time.Duration
}

// File operations return resources and publication results to the scheduler.
// Only the scheduler updates the job's progress and checkpoint record.
type checkpointIOResult struct {
	missing     []string
	file        *mlx.TensorFile
	reservation *cacheReservation
	metadata    int // metadata bytes, only after successful publication
	err         error
}

func (d *checkpointCache) start(c *prefixCache, node *trieNode, media []checkpointMedia) error {
	if d.job != nil {
		return fmt.Errorf("checkpoint writer busy")
	}
	if node == nil || node.endOffset > maxCheckpointTokens {
		return fmt.Errorf("checkpoint metadata exceeds token limit")
	}
	states, err := checkpointState(c, node)
	if err != nil {
		return err
	}
	record := checkpointRecord{Identity: d.identity, Lookahead: c.draftLookahead, User: node.user, Keys: make([]trieKey, node.endOffset), Media: media, Layers: make([]checkpointLayer, len(states))}
	for n := node; n.parent != nil; n = n.parent {
		copy(record.Keys[n.startOffset():n.endOffset], n.tokens)
	}
	var bytes int64 = mlx.TensorFileMetadataLimit + 64
	for i, segments := range states {
		for _, data := range segments {
			for _, a := range data.Arrays {
				n := int64(a.NumBytes())
				if n <= 0 || n > math.MaxInt64-bytes-mlx.TensorFileAlignment {
					return fmt.Errorf("invalid checkpoint size")
				}
				bytes += (n + mlx.TensorFileAlignment - 1) / mlx.TensorFileAlignment * mlx.TensorFileAlignment
			}
			data.Arrays = nil
			record.Layers[i].Segments = append(record.Layers[i].Segments, checkpointSegment{State: data})
			record.Layers[i].Kind = fmt.Sprintf("%T", c.caches[i])
		}
	}
	if !d.trim() {
		return fmt.Errorf("checkpoint index is full")
	}
	ctx, cancel := context.WithCancel(context.Background())
	j := &checkpointWrite{cache: c, node: node, epoch: c.epoch, record: record, ctx: ctx, cancel: cancel, started: time.Now()}
	j.counts = make([][]int, len(states))
	for i, segments := range states {
		for _, state := range segments {
			j.counts[i] = append(j.counts[i], len(state.Arrays))
		}
	}
	d.job = j
	paths := make([]string, len(d.saved))
	for i, saved := range d.saved {
		paths[i] = saved.file.Path()
	}
	d.io(func() checkpointIOResult {
		var result checkpointIOResult
		result.file, result.err = mlx.NewTensorFile(d.store.dir)
		if result.err == nil {
			result.reservation, result.err = d.store.reserveWrite(ctx, result.file.Path(), bytes)
		}
		// Shared-budget eviction can remove entries from this runner's index.
		for _, path := range paths {
			if _, err := os.Stat(path); os.IsNotExist(err) {
				result.missing = append(result.missing, path)
			}
		}
		return result
	})
	return nil
}

// io transfers ownership of the file and writer to one background operation.
// The MLX worker observes them again only after receiving its completion.
func (d *checkpointCache) io(fn func() checkpointIOResult) {
	j := d.job
	j.done = make(chan checkpointIOResult, 1)
	go func() {
		j.done <- fn()
		select {
		case d.ready <- struct{}{}:
		default:
		}
	}()
}

func (j *checkpointWrite) completeIO(result checkpointIOResult) error {
	j.done = nil
	// Keep newly opened resources even on failure so abort can close them.
	if result.file != nil {
		j.file, j.reservation = result.file, result.reservation
	}
	if result.err != nil {
		return result.err
	}
	j.metadata = result.metadata
	if j.writer != nil && j.writer.Done() {
		segment := &j.record.Layers[j.layer].Segments[j.segment]
		segment.Tensors = append(segment.Tensors, j.writer.Extent())
		j.part++
		j.writer = nil
	}
	return nil
}

// step stages at most 8 MiB on MLX. A new request or trie compaction can change
// the borrowed source layout; cancel unfinished transfers and let maintenance
// retry from the surviving snapshots.
func (d *checkpointCache) step() (bool, error) {
	j := d.job
	if j == nil {
		return false, nil
	}
	if j.done != nil {
		select {
		case result := <-j.done:
			if len(result.missing) > 0 {
				for _, saved := range slices.Clone(d.saved) {
					if saved.pins == 0 && slices.Contains(result.missing, saved.file.Path()) {
						d.forget(saved)
					}
				}
			}
			if err := j.completeIO(result); err != nil {
				d.abort()
				return true, err
			}
		default:
			return false, nil
		}
	}
	if j.metadata > 0 {
		info, err := os.Stat(j.file.Path())
		if err != nil {
			d.abort()
			return true, err
		}
		d.saved = append(d.saved, &savedCheckpoint{file: j.file, record: j.record, used: time.Now(), size: info.Size(), metadata: j.metadata})
		d.bytes += info.Size()
		d.metadata += j.metadata
		slog.Debug("KV checkpoint saved", "tokens", len(j.record.Keys), "bytes", info.Size(), "elapsed", time.Since(j.started), "staging", j.staging)
		j.cancel()
		d.job = nil
		return true, nil
	}
	for j.layer < len(j.counts) {
		if j.segment == len(j.counts[j.layer]) {
			j.layer++
			j.segment = 0
		} else if j.part == j.counts[j.layer][j.segment] {
			j.segment++
			j.part = 0
		} else {
			break
		}
	}
	if j.layer == len(j.counts) {
		// All tensor bytes are owned by the file. Publishing no longer
		// borrows cache state, even if another request has reused the slot.
		if err := j.record.validate(d.identity, j.cache.caches, j.file.Size()); err != nil {
			d.abort()
			return true, err
		}
		ctx, file, reservation, record := j.ctx, j.file, j.reservation, j.record
		d.io(func() checkpointIOResult {
			if err := ctx.Err(); err != nil {
				return checkpointIOResult{err: err}
			}
			metadata, err := json.Marshal(record)
			if err != nil {
				return checkpointIOResult{err: err}
			}
			if err := file.Seal(metadata); err != nil {
				return checkpointIOResult{err: err}
			}
			guard, err := d.store.lock(ctx)
			if err != nil {
				return checkpointIOResult{err: err}
			}
			defer guard.Close()
			if err := file.Publish(); err != nil {
				return checkpointIOResult{err: err}
			}
			return checkpointIOResult{metadata: len(metadata), err: reservation.Close()}
		})
		return true, nil
	}
	// Compaction can merge another node into this one without changing the
	// request epoch. Its new state no longer belongs to the captured metadata.
	if j.epoch != j.cache.epoch || j.node.endOffset != len(j.record.Keys) || !checkpointRetained(j.cache, j.node) {
		d.abort()
		return true, context.Canceled
	}
	states, err := checkpointLayerState(j.cache, j.node, j.layer)
	// A trie split or merge may change the segment boundaries during I/O.
	// Retry from the surviving snapshots rather than mix two layouts in a file.
	if err == nil {
		if len(states) != len(j.counts[j.layer]) {
			err = context.Canceled
		} else {
			for i, state := range states {
				want := j.record.Layers[j.layer].Segments[i].State
				if state.Start != want.Start || state.End != want.End || state.Cursor != want.Cursor || state.SequenceAxis != want.SequenceAxis || len(state.Arrays) != j.counts[j.layer][i] {
					err = context.Canceled
					break
				}
			}
		}
	}
	if err != nil {
		d.abort()
		return true, err
	}
	a := states[j.segment].Arrays[j.part]
	if j.writer == nil {
		j.writer, err = j.file.BeginTensor(a)
		if err != nil {
			d.abort()
			return true, err
		}
	}
	start := time.Now()
	data, err := j.writer.Stage(j.ctx, a)
	j.staging += time.Since(start)
	if err != nil {
		d.abort()
		return true, err
	}
	ctx, writer := j.ctx, j.writer
	d.io(func() checkpointIOResult {
		return checkpointIOResult{err: writer.Write(ctx, data)}
	})
	return true, nil
}

func (d *checkpointCache) abort() {
	j := d.job
	if j == nil {
		return
	}
	j.cancel()
	if j.done != nil {
		_ = j.completeIO(<-j.done)
	}
	if j.file != nil {
		logutil.Trace("KV checkpoint abandoned", "tokens", len(j.record.Keys), "bytes", j.file.Size(), "elapsed", time.Since(j.started), "staging", j.staging)
		j.file.Close()
	}
	j.reservation.Close()
	d.job = nil
}

func (d *checkpointCache) close() {
	if d == nil {
		return
	}
	d.abort()
	for _, s := range d.saved {
		s.file.Close()
	}
	d.store.close()
}

type checkpointRestore struct {
	lease   *os.File
	store   *checkpointCache
	saved   *savedCheckpoint
	cache   *prefixCache
	layer   int
	started time.Time
	reading time.Duration
	done    bool
	err     error
}

func (d *checkpointCache) findRestore(c *prefixCache, inputs []int32, items []mediaItem, maxReuse, resident int) *savedCheckpoint {
	if d == nil || resident >= maxReuse {
		return nil
	}
	plan := c.prefillPlan(len(inputs), items)
	var keys []trieKey
	var best *savedCheckpoint
	for _, s := range d.saved {
		n := len(s.record.Keys)
		if n <= resident || n > maxReuse || n > len(inputs)-c.draftLookahead || plan.restoreOffset(n) != n {
			continue
		}
		if keys == nil {
			keys = plan.tag(c.key(effectiveKeyTokens(inputs, items)))
		}
		if !slices.Equal(s.record.Keys, keys[:n]) {
			continue
		}
		if !s.record.matchesMedia(items, n+c.draftLookahead) {
			continue
		}
		if insideAtomicItem(items, n) != nil {
			continue
		}
		if best == nil || n > len(best.record.Keys) || n == len(best.record.Keys) && s.used.After(best.used) {
			best = s
		}
	}
	if best == nil {
		logutil.Trace("KV disk lookup", "hit", false, "resident", resident, "checkpoints", len(d.saved))
		return nil
	}
	return best
}

// restore starts the best eligible prefix. Scheduler replay restricts this to
// one exact prefix length, then waits for a common completion decision.
func (d *checkpointCache) restore(c *prefixCache, inputs []int32, items []mediaItem, maxReuse, resident int) *checkpointRestore {
	best := d.findRestore(c, inputs, items, maxReuse, resident)
	if best == nil {
		return nil
	}
	lease, err := lockCheckpoint(best.file.Path(), false)
	if err != nil || lease == nil {
		if os.IsNotExist(err) {
			d.remove(best)
		}
		return nil
	}
	c.ensureRoot()
	best.pins++
	logutil.Trace("KV disk lookup", "hit", true, "tokens", len(best.record.Keys), "bytes", best.size, "resident", resident)
	return &checkpointRestore{lease: lease, store: d, saved: best, cache: c, started: time.Now()}
}

func (r checkpointRecord) matchesNode(node *trieNode) bool {
	if len(r.Keys) != node.endOffset {
		return false
	}
	for n := node; n.parent != nil; n = n.parent {
		if !slices.Equal(r.Keys[n.startOffset():n.endOffset], n.tokens) {
			return false
		}
	}
	return true
}

func (r checkpointRecord) matchesMedia(items []mediaItem, end int) bool {
	i := 0
	for _, item := range items {
		if item.pos >= end {
			break
		}
		if i == len(r.Media) || item.digest == ([32]byte{}) || r.Media[i] != (checkpointMedia{item.pos, item.length, item.digest}) {
			return false
		}
		i++
	}
	return i == len(r.Media)
}

// step restores one layer, then yields to the other clients. The destination
// cannot execute a forward until every layer is at the same checkpoint.
func (p *checkpointRestore) step(ctx context.Context) (bool, error) {
	if p.done {
		return true, p.err
	}
	if err := ctx.Err(); err != nil {
		p.fail(err)
		return true, err
	}
	if p.layer == 0 {
		p.cache.freeAll()
		p.cache.activePath = []*trieNode{p.cache.root}
	}
	for p.layer < len(p.cache.caches) && p.cache.caches[p.layer] == nil {
		p.layer++
	}
	if p.layer < len(p.cache.caches) {
		start := time.Now()
		defer func() { p.reading += time.Since(start) }()
		layer := p.saved.record.Layers[p.layer]
		c := p.cache.caches[p.layer]
		for _, segment := range layer.Segments {
			var err error
			mlx.Scoped(func() {
				state := segment.State
				for _, e := range segment.Tensors {
					var a *mlx.Array
					a, err = p.saved.file.Read(ctx, e)
					if err != nil {
						return
					}
					state.Arrays = append(state.Arrays, a)
				}
				if !c.(cache.SnapshotCodec).RestoreData(state, state.End) {
					err = fmt.Errorf("checkpoint state does not match cache layer")
					return
				}
				mlx.Eval(c.State()...)
			})
			if err != nil {
				p.fail(err)
				return true, err
			}
		}
		p.layer++
		return false, nil
	}
	p.done = true
	return true, nil
}

// commit publishes restored layers only after the scheduler accepts completion.
// Until then, a peer's failed restore can discard these layers without adding
// a restore point which a fallback would immediately pick up again.
func (p *checkpointRestore) commit() error {
	if p == nil || !p.done || p.err != nil || p.saved == nil {
		return fmt.Errorf("checkpoint restore is not ready")
	}
	n := p.cache.advancePath(p.cache.root, p.saved.record.Keys, len(p.saved.record.Keys))
	n.user = p.saved.record.User
	p.cache.pageOut(n)
	p.saved.touch()
	logutil.Trace("KV checkpoint restored", "tokens", len(p.saved.record.Keys), "bytes", p.saved.size, "elapsed", time.Since(p.started), "reading", p.reading)
	p.close(true)
	return nil
}

// stepAll is useful when ranks own different layer counts. They each finish
// their local work before a shared completion decision; ordinary scheduling
// uses stepFor and yields once its time budget has passed.
func (p *checkpointRestore) stepAll(ctx context.Context) (bool, error) {
	for {
		if done, err := p.step(ctx); done {
			return true, err
		}
	}
}

// stepFor restores at least one layer, then more until the restore finishes
// or budget has passed, so a short restore does not take a scheduler step per
// layer.
func (p *checkpointRestore) stepFor(ctx context.Context, budget time.Duration) (bool, error) {
	start := time.Now()
	for {
		if done, err := p.step(ctx); done || time.Since(start) >= budget {
			return done, err
		}
	}
}

func (p *checkpointRestore) fail(err error) {
	p.done, p.err = true, err
	saved := p.saved
	p.close(false)
	if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		p.store.remove(saved)
	}
}

func (p *checkpointRestore) close(success bool) {
	if p == nil || p.saved == nil {
		return
	}
	if p.lease != nil {
		p.lease.Close()
		p.lease = nil
	}
	p.saved.pins--
	if !success {
		p.cache.freeAll()
		p.cache.activePath = []*trieNode{p.cache.root}
	}
	p.saved = nil
}
