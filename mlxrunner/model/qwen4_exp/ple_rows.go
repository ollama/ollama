package qwen4_exp

import (
	"encoding/binary"
	"fmt"
	"sync"
	"time"

	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
)

// The PLE n-gram table is streamed, never mmapped: the 11.5 GB of packed rows
// stays in its shard files, a bounded host cache holds the rows recent
// forwards read, and a forward's misses are read in parallel on a small pool.
// A forward's stage runs as a kicked ticket (pleStageTicket): the n-gram IDs
// need only the batch's tokens and the caches' histories, so the dedup and
// the reads run off the MLX thread while the forward's layers build, and the
// PLE layer only waits — by then usually finished — to upload.

const (
	// pleCacheRows holds about the rows a 128K-token prompt reads: one row per
	// n-gram head per token. A power of two (the cache is direct-mapped).
	pleCacheRows = 1 << 21
	// pleReaders is the pool size. Small random reads reach an SSD's full
	// speed only with many in flight; fewer readers leave it idle.
	pleReaders = 32
	// pleQueueRows bounds the pool queue: the rows stages may leave
	// outstanding.
	pleQueueRows = 1 << 16
)

// pleRowCache is a direct-mapped cache of table rows: one row per slot, keyed
// by global row ID. A collision overwrites the older row, which is read again
// when next needed; a cached row is never wrong, only absent.
type pleRowCache struct {
	ids   []int32 // slot -> id + 1; zero when empty
	raw   []byte  // slot -> payload: weight bytes then scale bytes
	mask  int
	locks []sync.Mutex
}

// pleRowCacheBytes is the host memory of a row cache: the row payloads and
// each slot's int32 tag.
func pleRowCacheBytes(rows, rowBytes int) int {
	return rows * (rowBytes + 4)
}

func newPleRowCache(rows, rowBytes int) *pleRowCache {
	return &pleRowCache{
		ids:   make([]int32, rows),
		raw:   make([]byte, rows*rowBytes),
		mask:  rows - 1,
		locks: make([]sync.Mutex, 64),
	}
}

func (c *pleRowCache) lock(slot int) *sync.Mutex {
	return &c.locks[slot&(len(c.locks)-1)]
}

// get copies id's cached payload, reporting whether it was present.
func (c *pleRowCache) get(id int32, payload []byte) bool {
	slot := int(uint(id) & uint(c.mask))
	mu := c.lock(slot)
	mu.Lock()
	defer mu.Unlock()
	if c.ids[slot] != id+1 {
		return false
	}
	copy(payload, c.raw[slot*len(payload):(slot+1)*len(payload)])
	return true
}

// put stores id's payload, evicting the row its slot held.
func (c *pleRowCache) put(id int32, payload []byte) {
	slot := int(uint(id) & uint(c.mask))
	mu := c.lock(slot)
	mu.Lock()
	defer mu.Unlock()
	c.ids[slot] = id + 1
	copy(c.raw[slot*len(payload):(slot+1)*len(payload)], payload)
}

// The reader pool serves the stage tickets' row reads.

type pleReadJob struct {
	table *hostPLETable
	id    int32
	// The job fills this staging row; its slices belong to the ticket that
	// queued the job, which waits for the pool before reading them.
	weight []uint32
	scale  []uint8
	err    *error
	done   *sync.WaitGroup
}

var (
	pleStageChan   = make(chan pleReadJob, pleQueueRows)
	pleReadersOnce sync.Once
)

func pleStartReaders() {
	for range pleReaders {
		go pleReader()
	}
}

func pleReader() {
	for job := range pleStageChan {
		pleRunJob(job)
	}
}

func pleRunJob(job pleReadJob) {
	payload := make([]byte, job.table.rowBytes)
	if err := job.table.readRow(job.id, payload); err != nil {
		*job.err = err
		job.done.Done()
		return
	}
	job.table.cache.put(job.id, payload)
	if job.weight != nil {
		pleDecodeRow(payload, job.weight, job.scale)
	}
	job.done.Done()
}

// pleDecodeRow splits a payload into a staging weight row and scale row, in
// the layout the checkpoint stores and the graph's dequantize reads.
func pleDecodeRow(payload []byte, weight []uint32, scale []uint8) {
	for i := range weight {
		weight[i] = binary.LittleEndian.Uint32(payload[i*4:])
	}
	copy(scale, payload[len(weight)*4:])
}

// readRow reads id's packed weight and scale bytes from its shard file.
func (t *hostPLETable) readRow(id int32, payload []byte) error {
	shard := t.shards[int(id)/t.rows]
	row := int64(int(id) % t.rows)
	weight := payload[:t.weightColumns*4]
	offset := shard.weightStart + row*int64(t.weightColumns*4)
	if _, err := shard.file.ReadAt(weight, offset); err != nil {
		return err
	}
	scale := payload[t.weightColumns*4:]
	offset = shard.scaleStart + row*int64(t.scaleColumns)
	if _, err := shard.file.ReadAt(scale, offset); err != nil {
		return err
	}
	return nil
}

// pleStageStats reports one stage's work, for the trace line.
type pleStageStats struct {
	requested int
	distinct  int
	hits      int
	reads     int
	elapsed   time.Duration
}

// pleStageResult is one staged batch: one row per distinct id, first-seen, and
// the slot each requested id gathers from.
type pleStageResult struct {
	weights     []uint32
	scales      []uint8
	globalScale []float32
	slots       []int32
	stats       pleStageStats
}

// stageIDs gathers every distinct row the ids name, reading the misses on the
// pool. It touches no MLX state, so it runs on the stage ticket's goroutine.
func (t *hostPLETable) stageIDs(ids []int32) (pleStageResult, error) {
	start := time.Now()
	var result pleStageResult
	// The exclusive bound can exceed the largest representable row ID.
	rowCount := int64(len(t.shards)) * int64(t.rows)
	distinct := make(map[int32]int32, min(len(ids), pleQueueRows))
	for _, id := range ids {
		if id < 0 || int64(id) >= rowCount {
			return result, fmt.Errorf("Qwen PLE row ID %d outside [0,%d)", id, rowCount)
		}
		if _, ok := distinct[id]; !ok {
			distinct[id] = int32(len(distinct))
		}
	}
	result.stats.requested, result.stats.distinct = len(ids), len(distinct)

	count := len(distinct)
	result.weights = make([]uint32, count*t.weightColumns)
	result.scales = make([]uint8, count*t.scaleColumns)
	result.slots = make([]int32, len(ids))
	for i, id := range ids {
		result.slots[i] = distinct[id]
	}
	if t.hasGlobalScale {
		result.globalScale = make([]float32, count)
	}

	var wg sync.WaitGroup
	jobs := make([]pleReadJob, 0, count)
	errs := make([]error, count)
	payload := make([]byte, t.rowBytes)
	for id, d := range distinct {
		if t.hasGlobalScale {
			result.globalScale[d] = t.shards[int(id)/t.rows].globalScale
			if result.globalScale[d] == 0 {
				result.globalScale[d] = mlx.Nvfp4MaxProduct
			}
		}
		weight := result.weights[int(d)*t.weightColumns : (int(d)+1)*t.weightColumns]
		scale := result.scales[int(d)*t.scaleColumns : (int(d)+1)*t.scaleColumns]
		if t.cache.get(id, payload) {
			pleDecodeRow(payload, weight, scale)
			result.stats.hits++
			continue
		}
		// The job's destination is this row's slice of the staging arrays,
		// which no other job touches.
		jobs = append(jobs, pleReadJob{table: t, id: id, weight: weight, scale: scale, err: &errs[d], done: &wg})
	}

	pleReadersOnce.Do(pleStartReaders)
	result.stats.reads = len(jobs)
	wg.Add(len(jobs))
	for _, job := range jobs {
		pleStageChan <- job
	}
	wg.Wait()
	result.stats.elapsed = time.Since(start)
	for _, job := range jobs {
		if err := *job.err; err != nil {
			return result, fmt.Errorf("read Qwen PLE row %d: %w", job.id, err)
		}
	}
	return result, nil
}

// pleStageTicket is one kicked stage: the dedup and the reads run on their own
// goroutine, off the MLX thread, and the forward that kicked the ticket waits
// when it reaches the PLE layer.
type pleStageTicket struct {
	table *hostPLETable
	ids   []int32
	shape []int

	done       chan struct{}
	result     pleStageResult
	err        error
	adoptedPre bool
}

// startStage kicks the stage of ids, gathered to the layout of shape.
func (t *hostPLETable) startStage(ids []int32, shape []int) *pleStageTicket {
	ticket := &pleStageTicket{table: t, ids: ids, shape: shape, done: make(chan struct{})}
	t.stages.Add(1)
	go func() {
		defer t.stages.Done()
		ticket.result, ticket.err = t.stageIDs(ids)
		close(ticket.done)
	}()
	return ticket
}

// wait returns the staged rows, waiting for the ticket's reads. It runs on the
// MLX thread: a stage failure surfaces here, where the old inline gather
// panicked.
func (s *pleStageTicket) wait() (pleStageResult, []int32, []int) {
	<-s.done
	if s.err != nil {
		panic(s.err.Error())
	}
	return s.result, s.ids, s.shape
}

// adopt marks the ticket as started from a pre-stage.
func (s *pleStageTicket) adopt() { s.adoptedPre = true }

// lookupStaged uploads a ticket's staged rows and returns their dequantized
// embedding: one gathered row per id position, in the layout of shape.
func (t *hostPLETable) lookupStaged(ticket *pleStageTicket) *mlx.Array {
	result, _, shape := ticket.wait()
	pleStageTrace(result.stats, ticket.adoptedPre)
	return t.gatherStaged(result, shape)
}

// gatherStaged uploads one staged batch and builds its gather: the exact ops
// the inline gather ran on the same bytes, so the values are bit-identical.
func (t *hostPLETable) gatherStaged(result pleStageResult, shape []int) *mlx.Array {
	distinct := len(result.weights) / t.weightColumns
	weight := mlx.FromValues(result.weights, distinct, t.weightColumns)
	scale := mlx.FromValues(result.scales, distinct, t.scaleColumns)
	indices := mlx.FromValues(result.slots, shape...)
	gatheredWeight := mlx.Take(weight, indices, 0)
	gatheredScale := mlx.Take(scale, indices, 0)
	var global *mlx.Array
	if result.globalScale != nil {
		global = mlx.Take(mlx.FromValues(result.globalScale, distinct), indices, 0)
	}
	return mlx.Dequantize(gatheredWeight, gatheredScale, nil, 16, 4, "nvfp4", global)
}

// pleStageTrace reports one stage's work, for the trace line.
func pleStageTrace(stats pleStageStats, adopted bool) {
	logutil.Trace("mlx ple stage",
		"rows", stats.requested,
		"distinct", stats.distinct,
		"cache_hits", stats.hits,
		"reads", stats.reads,
		"pre_staged", adopted,
		"elapsed", stats.elapsed)
}
