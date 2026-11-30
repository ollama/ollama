package mlx

import (
	"math"
	"strconv"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

const (
	indexedBlockAttentionKernelName = "INDEXED_BLOCK_SCALED_DOT_PRODUCT_ATTENTION"
	indexedBlockAttentionMmaName    = "INDEXED_BLOCK_ATTENTION_MMA"
)

// indexedBlockAttentionCase is one serving-shaped attention problem. The
// per-query kernel and its graph reference both consume a per-query list of
// complete blocks followed by the query's incomplete causal block.
type indexedBlockAttentionCase struct {
	name      string
	dtype     DType
	heads     [2]int // query heads, KV heads
	headDim   int
	keyLength int
	blockSize int
	queryLen  int
	batch     int
	causal    bool
}

// indexedBlockAttentionCases is built at test time: the gate reads the
// process's backend, which is not resolved until MLX is loaded.
func indexedBlockAttentionCases() []indexedBlockAttentionCase {
	var cases []indexedBlockAttentionCase
	add := func(name string, dtype DType, qh, kvh, headDim, keyLength, blockSize, queryLen, batch int, causal bool) {
		cases = append(cases, indexedBlockAttentionCase{
			name: name, dtype: dtype, heads: [2]int{qh, kvh}, headDim: headDim,
			keyLength: keyLength, blockSize: blockSize, queryLen: queryLen,
			batch: batch, causal: causal,
		})
	}

	// Shapes whose repeat count keeps the M5 tensor-unit path out.
	add("one row", DTypeBFloat16, 4, 2, 256, 4096, 4, 1, 2, false)
	add("seven rows", DTypeBFloat16, 4, 2, 256, 4096, 4, 7, 1, false)
	add("seventeen rows at 32K", DTypeBFloat16, 4, 2, 256, 32768, 4, 17, 1, true)
	add("three rows batched", DTypeFloat16, 4, 2, 256, 2051, 4, 3, 2, true)
	add("complete blocks", DTypeBFloat16, 4, 2, 32, 64, 4, 5, 2, false)
	add("fp16 causal tails", DTypeFloat16, 4, 2, 256, 37, 16, 9, 2, true)

	// Serving geometry: 16 query heads repeating 2 KV heads, budget-limited to
	// 512 selected blocks of 4 keys.
	for _, queryLen := range []int{1, 2, 3, 4, 7, 17, 64, 322, 1024, 2048} {
		add("serving 4K "+strconv.Itoa(queryLen)+" rows", DTypeBFloat16, 16, 2, 256, 4096, 4, queryLen, 1, false)
	}
	for _, queryLen := range []int{3, 7, 17, 64, 322} {
		add("serving 32K "+strconv.Itoa(queryLen)+" rows", DTypeBFloat16, 16, 2, 256, 32768, 4, queryLen, 1, true)
		add("serving 128K "+strconv.Itoa(queryLen)+" rows", DTypeBFloat16, 16, 2, 256, 131072, 4, queryLen, 1, true)
	}
	// A full prefill chunk is the graph path's memory cliff: cover the key
	// lengths that must never gather K/V.
	add("serving 32K full chunk", DTypeBFloat16, 16, 2, 256, 32768, 4, 2048, 1, true)
	add("serving 64K full chunk", DTypeBFloat16, 16, 2, 256, 65536, 4, 2048, 1, true)
	add("serving 128K full chunk", DTypeBFloat16, 16, 2, 256, 131072, 4, 2048, 1, true)
	add("serving 4K batched", DTypeBFloat16, 16, 2, 256, 4096, 4, 7, 2, true)
	add("serving 32K batched", DTypeBFloat16, 16, 2, 256, 32768, 4, 17, 2, true)
	add("serving fp16 causal tails", DTypeFloat16, 16, 2, 256, 32768, 4, 9, 2, true)

	// The narrower head count of the sibling configuration on the same path.
	for _, queryLen := range []int{3, 17, 322, 2048} {
		add("narrow 32K "+strconv.Itoa(queryLen)+" rows", DTypeBFloat16, 24, 2, 256, 32768, 4, queryLen, 1, true)
	}
	add("narrow 4K batched", DTypeBFloat16, 24, 2, 256, 4096, 4, 7, 2, true)
	return cases
}

// indexedBlockScaledDotProductAttentionGraphChunked evaluates the graph
// reference in query-row chunks. The unchunked graph materializes one gathered
// K/V row per selected token and query row, which a long prefill cannot hold;
// the per-query mask makes every row independent, so chunking leaves the
// values unchanged.
func indexedBlockScaledDotProductAttentionGraphChunked(q, k, v, blockIndices, queryEnds *Array, blockSize int, scale float32) *Array {
	const chunk = 32
	length := q.Dim(2)
	if length <= chunk {
		return indexedBlockScaledDotProductAttentionGraph(q, k, v, blockIndices, queryEnds, blockSize, scale)
	}
	var outs []*Array
	for start := 0; start < length; start += chunk {
		stop := min(start+chunk, length)
		outs = append(outs, indexedBlockScaledDotProductAttentionGraph(
			q.Slice(Slice(), Slice(), Slice(start, stop), Slice()),
			k, v,
			blockIndices.Slice(Slice(), Slice(start, stop), Slice()),
			queryEnds.Slice(Slice(), Slice(start, stop)),
			blockSize, scale,
		))
	}
	return Concatenate(outs, 2)
}

// indexedBlockAttentionTolerance is one step of the output dtype at the
// tensor peak. Metal's per-query kernel has held to the wider 5e-3 bound the
// original test used, so it keeps that bound.
func indexedBlockAttentionTolerance(dtype DType, peak float64, cuda bool) float64 {
	if !cuda {
		return 0.005
	}
	switch dtype {
	case DTypeBFloat16:
		return math.Ldexp(peak, -7)
	case DTypeFloat16:
		return math.Ldexp(peak, -10)
	default:
		return math.Ldexp(peak, -23) * 4
	}
}

func TestIndexedBlockScaledDotProductAttentionMatchesGraph(t *testing.T) {
	// The case table asks the backend for its query-length gate, so the MLX
	// library has to be loaded, or the test skipped, before it is built.
	mlxTestThread(t)
	for _, tc := range indexedBlockAttentionCases() {
		t.Run(tc.name, func(t *testing.T) {
			withMLXThread(t, func(mt *mlxthreadtest.T) {
				requireGPUKernel(mt)
				Scoped(func() {
					runIndexedBlockAttentionParity(mt, tc)
				})
			})
		})
	}
}

func runIndexedBlockAttentionParity(t *mlxthreadtest.T, tc indexedBlockAttentionCase) {
	t.Helper()
	batch, queryLength := tc.batch, tc.queryLen
	keyLength, headDim, blockSize := tc.keyLength, tc.headDim, tc.blockSize
	queryHeads, kvHeads := tc.heads[0], tc.heads[1]
	// Serving selects at most one budget of blocks however long the history
	// grows.
	topK := min(keyLength/blockSize, 512)

	q := patternArray(tc.dtype, []int{batch, queryHeads, queryLength, headDim}, 0.1, 0.03, 7, 19)
	k := patternArray(tc.dtype, []int{batch, kvHeads, keyLength, headDim}, -0.05, 0.02, 5, 17)
	v := patternArray(tc.dtype, []int{batch, kvHeads, keyLength, headDim}, 0.2, 0.04, 3, 13)
	blockValues := make([]int32, batch*queryLength*topK)
	queryEndValues := make([]int32, batch*queryLength)
	for b := range batch {
		for row := range queryLength {
			end := keyLength
			if tc.causal {
				// Serving-shaped causal end: the query's own position in a
				// history that already holds the rest of the sequence.
				end = keyLength - queryLength + row + 1
			}
			i := (b*queryLength + row) * topK
			for j := range topK {
				blockValues[i+j] = -1
				if j%2 == 0 && j/2 < end/blockSize {
					blockValues[i+j] = int32(j / 2)
				}
			}
			queryEndValues[b*queryLength+row] = int32(end)
		}
	}
	blocks := FromValues(blockValues, batch, queryLength, topK)
	queryEnds := FromValues(queryEndValues, batch, queryLength)
	scale := float32(1 / math.Sqrt(float64(headDim)))
	got := IndexedBlockScaledDotProductAttention(q, k, v, blocks, queryEnds, blockSize, scale)

	if CUDAIsAvailable() && got.name != indexedBlockAttentionKernelName {
		t.Fatalf("executed %s, want the per-query CUDA kernel", got.name)
	}
	if got.name != indexedBlockAttentionKernelName && got.name != indexedBlockAttentionMmaName {
		t.Fatalf("executed %s, want a fused kernel", got.name)
	}

	got32 := got.AsType(DTypeFloat32)
	want32 := indexedBlockScaledDotProductAttentionGraphChunked(q, k, v, blocks, queryEnds, blockSize, scale).AsType(DTypeFloat32)
	Eval(got32, want32)
	gotValues, wantValues := got32.Floats(), want32.Floats()
	if len(gotValues) != len(wantValues) {
		t.Fatalf("out has %d values, graph %d", len(gotValues), len(wantValues))
	}
	peak, maxDiff := 0.0, 0.0
	at := 0
	for i := range wantValues {
		if math.IsNaN(float64(gotValues[i])) || math.IsInf(float64(gotValues[i]), 0) {
			t.Fatalf("out[%d] = %v, want finite output", i, gotValues[i])
		}
		if p := math.Abs(float64(wantValues[i])); p > peak {
			peak = p
		}
		if diff := math.Abs(float64(gotValues[i] - wantValues[i])); diff > maxDiff {
			maxDiff, at = diff, i
		}
	}
	tol := indexedBlockAttentionTolerance(tc.dtype, peak, CUDAIsAvailable())
	if !(maxDiff <= tol) {
		t.Fatalf("out[%d] = %v, want %v (diff %g, tolerance %g, peak %g)",
			at, gotValues[at], wantValues[at], maxDiff, tol, peak)
	}
	t.Logf("peak %.6g max abs diff %.3g tolerance %.3g", peak, maxDiff, tol)
}

// TestIndexedBlockAttentionFullChunkMemory proves the per-query kernel costs
// constant extra memory per query row: one output tensor, no gathered K/V.
// The graph path materializes a K/V row per selected token and query row,
// which a full prefill chunk cannot hold on a long history.
func TestIndexedBlockAttentionFullChunkMemory(t *testing.T) {
	withMLXThread(t, func(mt *mlxthreadtest.T) {
		if !CUDAIsAvailable() {
			mt.Skip("CUDA kernel memory check")
		}
		const (
			batch      = 1
			queryHeads = 16
			kvHeads    = 2
			headDim    = 256
			blockSize  = 4
			queryLen   = 2048
			topK       = 512
		)
		outputBytes := batch * queryHeads * queryLen * headDim * 2
		const slack = 64 << 20
		var deltas []int
		for _, keyLength := range []int{32768, 65536, 131072} {
			q := patternArray(DTypeBFloat16, []int{batch, queryHeads, queryLen, headDim}, 0.1, 0.03, 7, 19)
			k := patternArray(DTypeBFloat16, []int{batch, kvHeads, keyLength, headDim}, -0.05, 0.02, 5, 17)
			v := patternArray(DTypeBFloat16, []int{batch, kvHeads, keyLength, headDim}, 0.2, 0.04, 3, 13)
			blockValues := make([]int32, batch*queryLen*topK)
			endValues := make([]int32, batch*queryLen)
			for row := range queryLen {
				end := keyLength - queryLen + row + 1
				endValues[row] = int32(end)
				for j := range topK {
					blockValues[row*topK+j] = -1
					if j%2 == 0 && j/2 < end/blockSize {
						blockValues[row*topK+j] = int32(j / 2)
					}
				}
			}
			blocks := FromValues(blockValues, batch, queryLen, topK)
			ends := FromValues(endValues, batch, queryLen)
			Eval(q, k, v, blocks, ends)

			scale := float32(1 / math.Sqrt(float64(headDim)))
			out := IndexedBlockScaledDotProductAttention(q, k, v, blocks, ends, blockSize, scale)
			if out.name != indexedBlockAttentionKernelName {
				mt.Fatalf("key=%d: executed %s, want the per-query kernel", keyLength, out.name)
			}
			// reset_peak_memory starts the peak at zero, so compare the peak
			// after the launch against the active memory it started from.
			ResetPeakMemory()
			baseline := ActiveMemory()
			Eval(out)
			delta := nativePeakMemory() - baseline
			if delta > outputBytes+slack {
				mt.Fatalf("key=%d: kernel allocated %d bytes for a %d-byte output",
					keyLength, delta, outputBytes)
			}
			mt.Logf("key=%d allocated %d bytes (output %d)", keyLength, delta, outputBytes)
			deltas = append(deltas, delta)
		}
		for i := 1; i < len(deltas); i++ {
			if diff := deltas[i] - deltas[0]; diff > slack || diff < -slack {
				mt.Fatalf("allocation changes with history length: %v", deltas)
			}
		}
	})
}

// BenchmarkIndexedBlockAttention times each attention path at the query widths
// the tensor-unit gate (indexedBlockAttentionMmaMinQueryLength) chooses between,
// on a 32K-key history. A path that declines the shape on this host is skipped.
// The graph stops at 8 rows: it gathers the selected keys and values per query
// row in f32, about 0.5 GB at 8 rows, which CI also runs once.
func BenchmarkIndexedBlockAttention(b *testing.B) {
	type path func(q, k, v, blocks, ends *Array, blockSize int, scale float32) *Array
	paths := []struct {
		name string
		run  path
	}{
		{"graph", indexedBlockScaledDotProductAttentionGraph},
		{"perquery", indexedBlockScaledDotProductAttentionKernel},
		{"mma", indexedBlockScaledDotProductAttentionMma},
	}
	for _, rows := range []int{1, 3, 8, 64, 512} {
		for _, p := range paths {
			if p.name == "graph" && rows > 8 {
				continue
			}
			b.Run(p.name+"/rows="+strconv.Itoa(rows), func(b *testing.B) {
				benchmarkIndexedBlockAttention(b, rows, p.run)
			})
		}
	}
}

func benchmarkIndexedBlockAttention(b *testing.B, rows int, run func(q, k, v, blocks, ends *Array, blockSize int, scale float32) *Array) {
	const headDim, queryHeads, kvHeads, blockSize, keyLen = 256, 16, 2, 4, 32768
	thread := mlxTestThread(b)
	declined := false
	if err := thread.Do(b.Context(), func() error {
		tc := qsaBlockCase{
			name: "bench", headDim: headDim, queryLength: rows, keyLen: keyLen,
			queryHeads: queryHeads, kvHeads: kvHeads, blockSize: blockSize, batch: 1, causal: true,
		}
		q := patternArray(DTypeBFloat16, []int{1, queryHeads, rows, headDim}, 0.1, 0.03, 7, 19)
		k := patternArray(DTypeBFloat16, []int{1, kvHeads, keyLen, headDim}, -0.05, 0.02, 5, 17)
		v := patternArray(DTypeBFloat16, []int{1, kvHeads, keyLen, headDim}, 0.2, 0.04, 3, 13)
		blocks, ends := qsaBlockList(tc, 512)
		scale := float32(1 / math.Sqrt(float64(headDim)))
		Eval(q, k, v, blocks, ends)
		Scoped(func() {
			out := run(q, k, v, blocks, ends, blockSize, scale)
			if declined = out == nil; !declined {
				Eval(out)
			}
		})
		if declined {
			return nil
		}
		b.ResetTimer()
		for range b.N {
			Scoped(func() { Eval(run(q, k, v, blocks, ends, blockSize, scale)) })
		}
		b.StopTimer()
		return nil
	}); err != nil {
		b.Fatal(err)
	}
	if declined {
		b.Skip("path declines this shape on this backend")
	}
}

// TestIndexedBlockAttentionStridedHistory binds views that are not row
// contiguous, as the cache and the projections hand them over, and requires
// each kernel to read them in place, bit identical to the same values bound
// densely. Four query rows take the per-query kernel and eight the tensor-unit
// kernel where Metal tensor ops are available.
func TestIndexedBlockAttentionStridedHistory(t *testing.T) {
	const (
		queryHeads = 16
		kvHeads    = 2
		headDim    = 256
		blockSize  = 4
		keyLength  = 4096
		topK       = 512
		padding    = 5
	)
	layouts := []struct {
		name string
		view func(dense *Array) *Array
	}{
		// The cache's history: a prefix of a longer capacity buffer, so the head
		// axis steps over the unused capacity.
		{"capacity slice", func(dense *Array) *Array {
			spare := Zeros(dense.DType(), 1, kvHeads, 777, headDim)
			return Concatenate([]*Array{dense, spare}, 2).Slice(Slice(), Slice(), Slice(0, keyLength), Slice())
		}},
		// A [B,H,D,T] buffer viewed as [B,H,T,D]: the head-dim axis has stride T.
		{"head major", func(dense *Array) *Array {
			return Transpose(Contiguous(Transpose(dense, 0, 1, 3, 2), false), 0, 1, 3, 2)
		}},
	}
	withMLXThread(t, func(mt *mlxthreadtest.T) {
		requireGPUKernel(mt)
		for _, queryLen := range []int{4, 8} {
			kernel := indexedBlockAttentionKernelName
			if queryLen >= indexedBlockAttentionMmaMinQueryLength && MetalIsAvailable() && hasMetalTensorOps() {
				kernel = indexedBlockAttentionMmaName
			}
			Scoped(func() {
				q := patternArray(DTypeBFloat16, []int{1, queryHeads, queryLen, headDim}, 0.1, 0.03, 7, 19)
				k := patternArray(DTypeBFloat16, []int{1, kvHeads, keyLength, headDim}, -0.05, 0.02, 5, 17)
				v := patternArray(DTypeBFloat16, []int{1, kvHeads, keyLength, headDim}, 0.2, 0.04, 3, 13)
				blockValues := make([]int32, queryLen*(topK+padding))
				endValues := make([]int32, queryLen)
				for row := range queryLen {
					end := keyLength - queryLen + row + 1
					endValues[row] = int32(end)
					for j := range topK + padding {
						blockValues[row*(topK+padding)+j] = -1
						if j < topK && j%2 == 0 && j/2 < end/blockSize {
							blockValues[row*(topK+padding)+j] = int32(j / 2)
						}
					}
				}
				padded := FromValues(blockValues, 1, queryLen, topK+padding)
				blocks := Contiguous(padded.Slice(Slice(), Slice(), Slice(0, topK)), false)
				ends := FromValues(endValues, 1, queryLen)
				scale := float32(1 / math.Sqrt(float64(headDim)))
				want := IndexedBlockScaledDotProductAttention(q, k, v, blocks, ends, blockSize, scale).AsType(DTypeFloat32)
				Eval(want)
				wantValues := want.Floats()

				// Token-major queries as the projections produce them, a block list
				// cut from a wider buffer, and one row of a batch's query ends. A
				// head-dim-major query is not bit identical on the tensor units, whose
				// product takes another load path for a non-unit inner stride, so it
				// is held to the reference tolerance there instead.
				queries := []struct {
					name  string
					view  *Array
					exact bool
				}{
					{"token-major q", Transpose(Contiguous(Transpose(q, 0, 2, 1, 3), false), 0, 2, 1, 3), true},
					{"head-dim-major q", Transpose(Contiguous(Transpose(q, 0, 1, 3, 2), false), 0, 1, 3, 2), kernel != indexedBlockAttentionMmaName},
				}
				listView := padded.Slice(Slice(), Slice(), Slice(0, topK))
				endsView := Concatenate([]*Array{ends, ends}, 0).Slice(Slice(1, 2), Slice())
				for _, query := range queries {
					for _, layout := range layouts {
						got := IndexedBlockScaledDotProductAttention(query.view, layout.view(k), layout.view(v), listView, endsView, blockSize, scale)
						if got.name != kernel {
							mt.Fatalf("%d rows, %s, %s: executed %s, want %s", queryLen, query.name, layout.name, got.name, kernel)
						}
						got32 := got.AsType(DTypeFloat32)
						Eval(got32)
						for i, g := range got32.Floats() {
							diff := math.Abs(float64(g - wantValues[i]))
							// Positive form so a NaN output fails instead of comparing false.
							if (query.exact && g != wantValues[i]) || !(diff <= 5e-3) {
								mt.Fatalf("%d rows, %s, %s: out[%d] = %v, dense %v", queryLen, query.name, layout.name, i, g, wantValues[i])
							}
						}
					}
				}
			})
		}
	})
}
