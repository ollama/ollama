package qwen4_exp

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// testPLECacheRows keeps test caches small; the cache only needs a power of two.
const testPLECacheRows = 1 << 10

// pleTableTest is the test-surface both *testing.T and *mlxtest.T expose.
type pleTableTest interface {
	Helper()
	Cleanup(func())
	Fatal(...any)
	Fatalf(string, ...any)
}

// newTestPLETable writes a small two-shard NVFP4 table to safetensors blobs
// and opens it as a host table, returning it with the bytes it packed: every
// row's weight words and scale bytes, row-major over the logical table.
func newTestPLETable(t pleTableTest, prefix string, rowsPerShard, rowWidth int, globals []float32, cacheRows int) (table *hostPLETable, weights []uint32, scales []uint8) {
	t.Helper()
	const shardCount = 2
	weightColumns, scaleColumns := rowWidth/8, rowWidth/16
	weights = make([]uint32, shardCount*rowsPerShard*weightColumns)
	scales = make([]uint8, shardCount*rowsPerShard*scaleColumns)
	for i := range weights {
		weights[i] = uint32(0x9e3779b1*i + i%251)
	}
	for i := range scales {
		scales[i] = uint8(0x40 + i%3)
	}

	layers := make(map[string]manifest.Layer, shardCount)
	quant := make(map[string]*model.TensorQuantInfo, shardCount)
	for shard := range shardCount {
		name := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d.weight", prefix, shard)
		start := shard * rowsPerShard
		end := start + rowsPerShard
		data := []*safetensors.TensorData{
			safetensors.NewTensorDataFromBytes(name, "U32", []int32{int32(rowsPerShard), int32(weightColumns)}, uint32Bytes(weights[start*weightColumns:end*weightColumns])),
			safetensors.NewTensorDataFromBytes(name+".scale", "U8", []int32{int32(rowsPerShard), int32(scaleColumns)}, scales[start*scaleColumns:end*scaleColumns]),
		}
		if len(globals) > shard && globals[shard] != 0 {
			data = append(data, safetensors.NewTensorDataFromBytes(name+".global_scale", "F32", []int32{}, uint32Bytes([]uint32{math.Float32bits(globals[shard])})))
		}
		blob, err := io.ReadAll(safetensors.BuildPackedSafetensorsReaderWithMetadata(data, map[string]string{"quant_type": "nvfp4", "group_size": "16"}))
		if err != nil {
			t.Fatal(err)
		}
		layer, err := manifest.NewLayer(bytes.NewReader(blob), manifest.MediaTypeImageTensor)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = name
		layers[name] = layer
		quant[name] = &model.TensorQuantInfo{QuantType: "nvfp4", GroupSize: 16}
	}
	table, err := openHostPLETable(layers, quant, prefix, shardCount, rowWidth, cacheRows)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = table.close() })
	return table, weights, scales
}

// testTableRow returns the packed bytes of one logical row of a newTestPLETable.
func testTableRow(weights []uint32, scales []uint8, row, weightColumns, scaleColumns int) (weight []uint32, scale []uint8) {
	return weights[row*weightColumns : (row+1)*weightColumns], scales[row*scaleColumns : (row+1)*scaleColumns]
}

// stageAndWait runs a stage to completion, as a forward without a kicked
// ticket does.
func stageAndWait(table *hostPLETable, ids []int32) (result pleStageResult, slots []int32) {
	ticket := table.startStage(ids, []int{len(ids)})
	result, _, _ = ticket.wait()
	return result, result.slots
}

func TestPleStageDedupHitsAndValues(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const (
		prefix   = "model.language_model.layers.1.ple"
		rows     = 30
		rowWidth = 16
	)
	table, weights, scales := newTestPLETable(t, prefix, rows, rowWidth, []float32{0, 2}, testPLECacheRows)

	// Repeats land on one staged row; the ids span both shards.
	ids := []int32{5, 0, 33, 5, 59, 0, 33}
	result, slots := stageAndWait(table, ids)
	stagedWeights, stagedScales, globalScale, stats := result.weights, result.scales, result.globalScale, result.stats
	if stats.requested != len(ids) || stats.distinct != 4 {
		t.Fatalf("stage stats = %+v, want 7 requested 4 distinct", stats)
	}
	if stats.hits != 0 || stats.reads != 4 {
		t.Fatalf("cold stage hit %d rows and read %d, want 0 and 4", stats.hits, stats.reads)
	}
	// First-seen order: 5, 0, 33, 59. The repeats of 5 and 33 reuse slots.
	wantSlots := []int32{0, 1, 2, 0, 3, 1, 2}
	if !slices.Equal(slots, wantSlots) {
		t.Fatalf("slots = %v, want %v", slots, wantSlots)
	}
	// Shard 0 carries no global scale; its rows use the identity. Shard 1's
	// scale is the stored multiplier in MLX representation.
	for _, d := range []int32{0, 1} {
		if globalScale[d] != mlx.Nvfp4MaxProduct {
			t.Fatalf("unscaled shard row staged with global scale %v, want %v", globalScale[d], mlx.Nvfp4MaxProduct)
		}
	}
	for _, d := range []int32{2, 3} {
		if globalScale[d] != 2*mlx.Nvfp4MaxProduct {
			t.Fatalf("scaled shard row staged with global scale %v, want %v", globalScale[d], 2*mlx.Nvfp4MaxProduct)
		}
	}
	// Every staged row must be the file's bytes for its id.
	for id, d := range map[int32]int32{5: 0, 0: 1, 33: 2, 59: 3} {
		weight, scale := testTableRow(weights, scales, int(id), table.weightColumns, table.scaleColumns)
		gotWeight := stagedWeights[int(d)*table.weightColumns : (int(d)+1)*table.weightColumns]
		gotScale := stagedScales[int(d)*table.scaleColumns : (int(d)+1)*table.scaleColumns]
		if !slices.Equal(gotWeight, weight) || !slices.Equal(gotScale, scale) {
			t.Fatalf("staged row %d = %v %v, want %v %v", id, gotWeight, gotScale, weight, scale)
		}
	}

	// A second stage of the same ids must hit the cache for every row.
	warm, _ := stageAndWait(table, ids)
	if warm.stats.reads != 0 || warm.stats.hits != 4 {
		t.Fatalf("warm stage hit %d rows and read %d, want 4 and 0", warm.stats.hits, warm.stats.reads)
	}
}

func TestPleStageEvictsCollidingRows(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const (
		prefix   = "model.language_model.layers.1.ple"
		rows     = 1026
		rowWidth = 16
	)
	// The minimum cache holds 1024 rows, so ids 1 and 1025 share a slot.
	table, weights, scales := newTestPLETable(t, prefix, rows, rowWidth, nil, testPLECacheRows)
	ids := []int32{1, 1025}
	result, _ := stageAndWait(table, ids)
	if result.stats.reads != 2 {
		t.Fatalf("cold stage read %d rows, want 2", result.stats.reads)
	}
	// Each row's insertion evicted the other; both must still be correct.
	for i, id := range ids {
		weight, scale := testTableRow(weights, scales, int(id), table.weightColumns, table.scaleColumns)
		if !slices.Equal(result.weights[i*table.weightColumns:(i+1)*table.weightColumns], weight) ||
			!slices.Equal(result.scales[i*table.scaleColumns:(i+1)*table.scaleColumns], scale) {
			t.Fatalf("colliding row %d staged wrong bytes", id)
		}
	}
	warm, _ := stageAndWait(table, ids)
	// Whichever row's insert landed second owns the slot, so the warm stage
	// hits one row and re-reads the other.
	if warm.stats.reads != 1 || warm.stats.hits != 1 {
		t.Fatalf("colliding warm stage hit %d rows and read %d, want 1 and 1", warm.stats.hits, warm.stats.reads)
	}
}

func TestPleStageRejectsOutOfRangeIDs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const (
		prefix   = "model.language_model.layers.1.ple"
		rows     = 30
		rowWidth = 16
	)
	table, _, _ := newTestPLETable(t, prefix, rows, rowWidth, nil, testPLECacheRows)
	defer func() {
		if recover() == nil {
			t.Fatal("staged an out-of-range row without panicking")
		}
	}()
	stageAndWait(table, []int32{60})
}

func TestPleStageAcceptsFullInt32RowRange(t *testing.T) {
	const (
		shards       = 128
		rowsPerShard = 1 << 24
		rowBytes     = 9
	)
	// Use only cached rows so the table needs no shard files or weight data.
	table := &hostPLETable{
		shards:        make([]*hostPLEShard, shards),
		rows:          rowsPerShard,
		weightColumns: 2,
		scaleColumns:  1,
		rowBytes:      rowBytes,
		cache:         newPleRowCache(2, rowBytes),
	}
	table.cache.put(0, []byte{1, 0, 0, 0, 0, 0, 0, 0, 0x40})
	table.cache.put(math.MaxInt32, []byte{2, 0, 0, 0, 0, 0, 0, 0, 0x41})

	staged, err := table.stageIDs([]int32{0, math.MaxInt32})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(staged.weights, []uint32{1, 0, 2, 0}) || !slices.Equal(staged.scales, []uint8{0x40, 0x41}) {
		t.Fatalf("staged weights %v and scales %v, want both cached endpoint rows", staged.weights, staged.scales)
	}

	_, err = table.stageIDs([]int32{-1})
	want := fmt.Sprintf("Qwen PLE row ID -1 outside [0,%d)", int64(shards)*rowsPerShard)
	if err == nil || err.Error() != want {
		t.Fatalf("invalid row error = %v, want %s", err, want)
	}
}

// TestPleStageRunsOffTheMLXThread stages a batch whose rows must be read and
// checks a second stage of the same rows finds them cached: the reads the
// first ticket queued landed, so the second waits on nothing.
func TestPleStageRunsOffTheMLXThread(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const (
		prefix   = "model.language_model.layers.1.ple"
		rows     = 40
		rowWidth = 16
	)
	table, weights, scales := newTestPLETable(t, prefix, rows, rowWidth, nil, testPLECacheRows)
	ids := make([]int32, 64)
	for i := range ids {
		ids[i] = int32(i)
	}
	cold, _ := stageAndWait(table, ids)
	if cold.stats.reads != len(ids) {
		t.Fatalf("cold stage read %d rows, want %d", cold.stats.reads, len(ids))
	}
	warm, _ := stageAndWait(table, ids)
	if warm.stats.reads != 0 {
		t.Fatalf("warm stage read %d rows, want 0", warm.stats.reads)
	}
	for i, id := range ids {
		weight, scale := testTableRow(weights, scales, int(id), table.weightColumns, table.scaleColumns)
		if !slices.Equal(warm.weights[i*table.weightColumns:(i+1)*table.weightColumns], weight) ||
			!slices.Equal(warm.scales[i*table.scaleColumns:(i+1)*table.scaleColumns], scale) {
			t.Fatalf("row %d staged wrong bytes", id)
		}
	}
}

// TestPleTableCloseWaitsForStageReads closes the table while a stage is still
// reading, as a model unload does while a pre-stage no forward adopted is in
// flight: the stage's reads must finish before the shards close.
func TestPleTableCloseWaitsForStageReads(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const (
		prefix   = "model.language_model.layers.1.ple"
		rows     = 30
		rowWidth = 16
	)
	table, weights, scales := newTestPLETable(t, prefix, rows, rowWidth, nil, testPLECacheRows)
	ids := make([]int32, 2*rows)
	for i := range ids {
		ids[i] = int32(i)
	}
	// The rows are cold, so the stage is still on the reader pool here.
	ticket := table.startStage(ids, []int{1, len(ids)})
	if err := table.close(); err != nil {
		t.Fatal(err)
	}
	result, _, _ := ticket.wait()
	for i, id := range ids {
		weight, scale := testTableRow(weights, scales, int(id), table.weightColumns, table.scaleColumns)
		slot := int(result.slots[i])
		if !slices.Equal(result.weights[slot*table.weightColumns:(slot+1)*table.weightColumns], weight) ||
			!slices.Equal(result.scales[slot*table.scaleColumns:(slot+1)*table.scaleColumns], scale) {
			t.Fatalf("row %d staged wrong bytes across close", id)
		}
	}
}

const (
	testHashHeads = 4
	testHashWidth = 2
	testHashEOS   = 9
)

// newTestHashPLE builds a PLE holding only the n-gram hash: bigrams and
// trigrams of two heads each, with the real multipliers.
func newTestHashPLE() (*PLE, *Config) {
	p := &PLE{
		LayerMultipliers: mlx.FromValues([]int64{23703573157769, 20109073645365, 8052911324071}, 3),
		HeadVocabSizes:   mlx.FromValues([]int64{11, 13, 17, 19}, testHashHeads),
		HeadOffsets:      mlx.FromValues([]int64{0, 11, 24, 41}, testHashHeads),
	}
	cfg := &Config{NGramSize: testHashWidth + 1, HeadsPerNGram: testHashHeads / testHashWidth, EOSTokenID: testHashEOS}
	p.initHashConstants(cfg)
	p.initHostHash(cfg)
	return p, cfg
}

// testHashTokens draws n tokens below vocab, about one in eight EOS. Tokens
// past about 2^19 wrap the multiplier products, so the mixed hash goes
// negative and the floor-mod's sign correction runs.
func testHashTokens(random *rand.Rand, n, vocab int) []int32 {
	tokens := make([]int32, n)
	for i := range tokens {
		tokens[i] = int32(random.Intn(vocab))
		if random.Intn(8) == 0 {
			tokens[i] = testHashEOS
		}
	}
	return tokens
}

func TestPleFloorModTakesTheDivisorSign(t *testing.T) {
	for _, c := range []struct{ a, b, want int64 }{
		{7, 3, 1}, {-7, 3, 2}, {-6, 3, 0}, {-1, 11, 10}, {math.MinInt64, 19, 1},
	} {
		if got := pleFloorMod(c.a, c.b); got != c.want {
			t.Errorf("pleFloorMod(%d, %d) = %d, want %d", c.a, c.b, got, c.want)
		}
	}
}

// TestPleHostHashMatchesGraph checks the host hash names the same rows as the
// graph-side hash over randomized streams: EOS inside and before the window,
// histories shorter than the window standing for the sequence's start, and
// token IDs large enough to wrap the hash.
func TestPleHostHashMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		p, cfg := newTestHashPLE()
		random := rand.New(rand.NewSource(1))
		for _, vocab := range []int{24, 1 << 22} {
			for _, history := range [][]int32{testHashTokens(random, testHashWidth, vocab), testHashTokens(random, 1, vocab), {}} {
				for _, length := range []int{1, 2, 3, 17} {
					tokens := testHashTokens(random, length, vocab)
					// The graph's history is the width the cache holds: a short
					// prefix stands for a sequence that started that recently.
					graphHistory := make([]int64, testHashWidth)
					for i := range graphHistory {
						graphHistory[i] = testHashEOS
					}
					copy(graphHistory[testHashWidth-len(history):], int64s(history))
					b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, length)}
					graph, _ := p.hashes(b, mlx.FromValues(graphHistory, 1, testHashWidth), cfg)
					graph = graph.AsType(mlx.DTypeInt32)
					mlx.Eval(graph)
					host := p.hostHash.ids(int64s(history), tokens)
					if !slices.Equal(graph.Ints(), host) {
						t.Fatalf("host ids = %v, want graph %v (history %v, tokens %v)", host, graph.Ints(), history, tokens)
					}
				}
			}
		}
	})
}

// TestPleHostIDsSoloMatchesGraphAcrossRows checks a multi-row batch: each row
// hashes against its own history row, as the graph's batched hash does.
func TestPleHostIDsSoloMatchesGraphAcrossRows(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const rows, length = 3, 5
		p, cfg := newTestHashPLE()
		random := rand.New(rand.NewSource(2))
		history := int64s(testHashTokens(random, rows*testHashWidth, 1<<22))
		tokens := testHashTokens(random, rows*length, 1<<22)
		// Row 0's newest history token and a token inside row 1 are EOS.
		history[testHashWidth-1] = testHashEOS
		tokens[length+2] = testHashEOS

		state := newEngramCache(testHashWidth, 1, 1, testHashEOS)
		state.setHistory(mlx.FromValues(history, rows, testHashWidth))
		b := &batch.Batch{InputIDs: mlx.FromValues(tokens, rows, length)}
		ids, shape := p.hostIDsSolo(b, state, cfg)

		graph, _ := p.hashes(b, mlx.FromValues(history, rows, testHashWidth), cfg)
		graph = graph.AsType(mlx.DTypeInt32)
		mlx.Eval(graph)
		if want := []int{rows, length, testHashHeads}; !slices.Equal(shape, want) {
			t.Fatalf("shape = %v, want %v", shape, want)
		}
		if !slices.Equal(ids, graph.Ints()) {
			t.Fatalf("host ids = %v, want graph %v", ids, graph.Ints())
		}
	})
}

// TestPLEStagedForwardMatchesResident runs the same Engram forward through the
// streamed host table and the resident shards and requires identical outputs:
// the staged gather dequantizes the same packed bytes the resident embedding
// does, across an EOS and both shards' global scales.
func TestPLEStagedForwardMatchesResident(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	mlxtest.Run(t, func(t *mlxtest.T) {
		const (
			hidden   = 64
			hcCount  = 2
			rowWidth = 16
			rows     = 30
			heads    = 4
			prefix   = "model.language_model.layers.1.ple"
			kernel   = 2
			eos      = 9
		)
		cfg := &Config{
			HCCount: hcCount, HiddenSize: hidden, PLEEmbedDim: hidden, NGramSize: 3, HeadsPerNGram: heads / 2,
			PLEConvKernelSize: kernel, EOSTokenID: eos, RMSNormEps: 1e-6,
		}
		globals := []float32{0, 2}
		table, weights, scales := newTestPLETable(t, prefix, rows, rowWidth, globals, testPLECacheRows)

		newNorm := func() *streamRMSNorm {
			return &streamRMSNorm{
				Weight: mlx.Reshape(mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, hcCount*hidden), 1), hcCount, hidden),
				Eps:    cfg.RMSNormEps,
			}
		}
		newCommon := func() *PLE {
			multipliers := make([]int64, cfg.NGramSize)
			for i := range multipliers {
				multipliers[i] = int64(3 + 2*i)
			}
			p := &PLE{
				Conv:             nn.NewConv1d(testPattern(hcCount*hidden, kernel, 0.2).ExpandDims(2), nil, 1, 0, cfg.NGramSize, hcCount*hidden),
				KeyProj:          nn.NewLinear(testPattern(hcCount*hidden, hidden, 0.3), nil),
				ValueProj:        nn.NewLinear(testPattern(hidden, hidden, -0.1), nil),
				LayerMultipliers: mlx.FromValues(multipliers, len(multipliers)),
				HeadVocabSizes:   mlx.FromValues([]int64{11, 13, 17, 19}, heads),
				HeadOffsets:      mlx.FromValues([]int64{0, 11, 24, 41}, heads),
				NormConv:         newNorm(),
				NormKey:          newNorm(),
				NormQuery:        newNorm(),
			}
			p.initHashConstants(cfg)
			p.initHostHash(cfg)
			return p
		}

		staged := newCommon()
		staged.hostEmbedding = table
		staged.ShardRows = rows

		resident := newCommon()
		resident.ShardRows = rows
		for shard := range 2 {
			start := shard * rows
			embedding := &nn.QuantizedEmbedding{
				Weight:    mlx.FromValues(weights[start*rowWidth/8:(start+rows)*rowWidth/8], rows, rowWidth/8),
				Scales:    mlx.FromValues(scales[start*rowWidth/16:(start+rows)*rowWidth/16], rows, rowWidth/16),
				GroupSize: 16,
				Bits:      4,
				Mode:      "nvfp4",
			}
			if gs := globalScaleArray(globals[shard]); gs != nil {
				embedding.GlobalScale = gs
			}
			resident.EmbeddingShards = append(resident.EmbeddingShards, embedding)
		}

		// A stream that starts at the sequence, hits an EOS, and keeps going.
		tokens := []int32{3, eos, 5, 7, 1, 12, eos, 4}
		b := &batch.Batch{InputIDs: mlx.FromValues(tokens, 1, len(tokens)), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(len(tokens))}}
		stagedA := staged.NewCache(cfg)
		defer stagedA.Free()
		stagedB := staged.NewCache(cfg)
		defer stagedB.Free()
		stagedC := staged.NewCache(cfg)
		defer stagedC.Free()
		residentCache := resident.NewCache(cfg)
		defer residentCache.Free()
		hiddenValues := make([]float32, len(tokens)*hcCount*hidden)
		for i := range hiddenValues {
			hiddenValues[i] = float32(i%19-9) * 0.05
		}
		input := mlx.FromValues(hiddenValues, 1, len(tokens), hcCount*hidden).AsType(mlx.DTypeBFloat16)

		// The inline stage (no ticket) and the resident shards must agree.
		// Both staged caches see the same first batch so the second phase
		// compares equal histories.
		got := staged.Forward(input, b, stagedA, cfg, nil).AsType(mlx.DTypeFloat32)
		staged.Forward(input, b, stagedB, cfg, nil)
		staged.Forward(input, b, stagedC, cfg, nil)
		want := resident.Forward(input, b, residentCache, cfg, nil).AsType(mlx.DTypeFloat32)
		mlx.Eval(got, want)
		gotValues, wantValues := got.Floats(), want.Floats()
		if len(gotValues) != len(wantValues) {
			t.Fatalf("staged forward has %d values, resident %d", len(gotValues), len(wantValues))
		}
		for i := range gotValues {
			if gotValues[i] != wantValues[i] {
				t.Fatalf("staged forward diverged from resident at %d: %v, want %v", i, gotValues[i], wantValues[i])
			}
		}

		// An adopted pre-stage and a fresh kick must produce the same forward
		// values as the inline stage, bit for bit, over equal histories.
		second := []int32{6, 2, 9, eos, 4, 11}
		b2 := &batch.Batch{InputIDs: mlx.FromValues(second, 1, len(second)), SeqOffsets: []int32{8}, SeqQueryLens: []int32{int32(len(second))}}
		input2 := mlx.FromValues(hiddenValues, 1, len(second), hcCount*hidden).AsType(mlx.DTypeBFloat16)

		// Pre-stage the second batch as the runner's prefill cursor does,
		// using the token stream the cursor knows: the first batch's tokens
		// are the history.
		staged.prefetchRows(tokens, second)
		adopted := staged.kickStage(b2, stagedA, cfg)
		if adopted == nil || !adopted.adoptedPre {
			t.Fatal("kickStage did not adopt the matching pre-stage")
		}
		kicked := staged.Forward(input2, b2, stagedA, cfg, adopted).AsType(mlx.DTypeFloat32)
		fresh := staged.kickStage(b2, stagedB, cfg)
		if fresh == nil || fresh.adoptedPre {
			t.Fatal("kickStage adopted a pre-stage it had already consumed")
		}
		freshForward := staged.Forward(input2, b2, stagedB, cfg, fresh).AsType(mlx.DTypeFloat32)
		inline := staged.Forward(input2, b2, stagedC, cfg, nil).AsType(mlx.DTypeFloat32)
		mlx.Eval(kicked, freshForward, inline)
		if !slices.Equal(kicked.Floats(), freshForward.Floats()) || !slices.Equal(kicked.Floats(), inline.Floats()) {
			t.Fatal("kicked stages diverged from the inline stage")
		}

		// A pre-stage for different tokens is abandoned, not adopted.
		staged.prefetchRows(tokens, []int32{1, 2, 3, 4, 5, 6})
		abandoned := staged.preStaged
		other := staged.kickStage(b2, stagedA, cfg)
		if other == nil || other.adoptedPre {
			t.Fatal("kickStage adopted a pre-stage for different tokens")
		}
		// An abandoned ticket's reads still run; drain it before this test
		// closes the table.
		abandoned.wait()

		// A packed forward stages each request's own n-gram rows from its own
		// history: a kicked ticket and the inline stage both match the
		// resident shards' packed gather bit for bit.
		requests := [][]int32{{4, 8, eos, 2}, {7, 1, 5}}
		packedOf := func(p *PLE) (*batch.Batch, engramState) {
			var ids []*mlx.Array
			var offsets, lens []int32
			var bundles [][]cache.Cache
			for r, request := range requests {
				c := p.NewCache(cfg)
				t.Cleanup(c.Free)
				prompt := tokens[:3+2*r]
				pb := &batch.Batch{InputIDs: mlx.FromValues(prompt, 1, len(prompt)), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(len(prompt))}}
				p.Forward(mlx.SliceStartStop(input, []int32{0, 0, 0}, []int32{1, int32(len(prompt)), hcCount * hidden}), pb, c, cfg, nil)
				ids = append(ids, mlx.FromValues(request, 1, len(request)))
				offsets = append(offsets, int32(len(prompt)))
				lens = append(lens, int32(len(request)))
				bundles = append(bundles, []cache.Cache{c})
			}
			layers, err := cache.Batch(bundles)
			if err != nil {
				t.Fatal(err)
			}
			return &batch.Batch{InputIDs: mlx.Concatenate(ids, 1), SeqOffsets: offsets, SeqQueryLens: lens}, layers[0].(engramState)
		}
		packedInput := mlx.SliceStartStop(input, []int32{0, 0, 0}, []int32{1, 7, hcCount * hidden})
		kb, kickedState := packedOf(staged)
		ticket := staged.kickStage(kb, kickedState, cfg)
		if want := 7 * heads; ticket == nil || len(ticket.ids) != want {
			t.Fatalf("packed kick staged %v, want %d row ids", ticket, want)
		}
		packedKicked := staged.Forward(packedInput, kb, kickedState, cfg, ticket).AsType(mlx.DTypeFloat32)
		ib, inlineState := packedOf(staged)
		packedInline := staged.Forward(packedInput, ib, inlineState, cfg, nil).AsType(mlx.DTypeFloat32)
		rb, residentState := packedOf(resident)
		packedWant := resident.Forward(packedInput, rb, residentState, cfg, nil).AsType(mlx.DTypeFloat32)
		mlx.Eval(packedKicked, packedInline, packedWant)
		if !slices.Equal(packedKicked.Floats(), packedWant.Floats()) || !slices.Equal(packedInline.Floats(), packedWant.Floats()) {
			t.Fatal("packed staged forward diverged from the resident shards")
		}
	})
}

func globalScaleArray(stored float32) *mlx.Array {
	if stored == 0 {
		return nil
	}
	return mlx.FromValue(stored * mlx.Nvfp4MaxProduct)
}
