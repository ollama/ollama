package cache

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestHiddenCacheSnapshots(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := NewHiddenCache()
		defer c.Free()
		c.PrepareSnapshots([]int{2, 3})
		c.Append(mlx.FromValues([]float32{1, 2, 3, 4}, 1, 4, 1))
		captured := c.TakeSnapshots()
		whole := c.Snapshot(0)
		defer whole.Close()
		if !c.Restore(nil, 2) {
			t.Fatal("could not rewind")
		}
		c.Append(mlx.FromValues([]float32{30, 40}, 1, 2, 1))
		mlx.Eval(c.State()...)
		if got := c.State()[0].Floats(); !slices.Equal(got, []float32{1, 2, 30, 40}) {
			t.Fatalf("branch = %v", got)
		}
		c.Free()
		if !c.Restore(captured[0], 2) || !c.Restore(captured[1], 3) || !c.Restore(whole, 4) {
			t.Fatal("could not restore captured prefix")
		}
		for _, s := range captured {
			s.Close()
		}
		mlx.Eval(c.State()...)
		if got := c.State()[0].Floats(); !slices.Equal(got, []float32{1, 2, 3, 4}) {
			t.Fatalf("restored original = %v", got)
		}
		left, right := c.Split(c.Snapshot(0), 1)
		if left.Size() < 16 || right.Size() < 16 {
			t.Fatal("snapshot view undercounts backing storage")
		}
		joined := c.Merge(left, right)
		defer joined.Close()
		c.Free()
		if !c.Restore(joined, 4) || c.Restore(nil, 5) || c.Restore(nil, -1) {
			t.Fatal("incorrect restore bounds")
		}
		mlx.Eval(c.State()...)
		if got := c.State()[0].Floats(); !slices.Equal(got, []float32{1, 2, 3, 4}) {
			t.Fatalf("merged original = %v", got)
		}
	})
}

func TestHiddenCachePendingRewind(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		c := NewHiddenCache()
		defer c.Free()
		c.PrepareSnapshots([]int{2, 4, 7})
		c.Append(mlx.FromValues([]float32{1, 2, 3, 4, 5, 6}, 1, 6, 1))
		if !c.Restore(nil, 2) {
			t.Fatal("could not rewind before taking captures")
		}
		c.Append(mlx.FromValues([]float32{30, 40}, 1, 2, 1))
		captured := c.TakeSnapshots()
		defer func() {
			for _, snapshot := range captured {
				if snapshot != nil {
					snapshot.Close()
				}
			}
		}()
		if len(captured) != 3 || captured[2] != nil {
			t.Fatal("unreached capture was published")
		}
		c.Free()
		if !c.Restore(captured[0], 2) || !c.Restore(captured[1], 4) {
			t.Fatal("could not restore the pre-rewind captures")
		}
		mlx.Eval(c.State()...)
		if got := c.State()[0].Floats(); !slices.Equal(got, []float32{1, 2, 3, 4}) {
			t.Fatalf("pre-rewind captures changed: %v", got)
		}
	})
}

func TestHiddenCachePendingStorage(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const tokens, width, chunk = 65536, 8, 2048
		c := NewHiddenCache()
		defer c.Free()
		c.PrepareSnapshots([]int{8192, 16384, 24576, 32768, 40960, 49152, 57344})
		mlx.DefaultStream().Synchronize()
		mlx.ClearCache()
		before := mlx.ActiveMemory()
		var captured []Snapshot
		defer func() {
			for _, snapshot := range captured {
				if snapshot != nil {
					snapshot.Close()
				}
			}
		}()
		var retained, published int64
		peak := mlx.MeasurePeakMemory(func() {
			for offset := 0; offset < tokens; offset += chunk {
				mlx.Scoped(func() {
					c.Append(mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1, chunk, width), float32(offset+1)))
				})
				mlx.Eval(c.State()...)
				// Isolate retained capture storage from Metal command-buffer
				// cleanup, which can outlive Eval's output-ready event.
				mlx.DefaultStream().Synchronize()
			}
			mlx.DefaultStream().Synchronize()
			retained = int64(mlx.ActiveMemory()) - int64(before)
			captured = c.TakeSnapshots()
			c.Free()
			mlx.DefaultStream().Synchronize()
			published = int64(mlx.ActiveMemory()) - int64(before)
		}) - before
		const sequenceBytes = tokens * width * 4
		t.Logf("hidden bytes: sequence=%d prefill=%d published=%d peak=%d", sequenceBytes, retained, published, peak)
		if retained > 2*sequenceBytes {
			t.Errorf("retained %d hidden bytes, want at most two sequences (%d)", retained, 2*sequenceBytes)
		}
		if published > sequenceBytes {
			t.Errorf("published captures retained %d bytes, want at most one sequence (%d)", published, sequenceBytes)
		}
		// With completed chunks, live concatenation needs two sequences.
		// Eager copies keep earlier captures alongside both inputs and exceed
		// this bound even when the final retained allocation looks small.
		if peak > 2*sequenceBytes+2*chunk*width*4 {
			t.Errorf("peak hidden allocation %d exceeds two sequences plus prefill scratch", peak)
		}
		var charged int
		for i, snapshot := range captured {
			if snapshot == nil {
				t.Fatalf("capture %d unavailable", i)
			}
			charged += snapshot.Size()
			mlx.Scoped(func() {
				if !c.Restore(snapshot, (i+1)*8192) {
					t.Fatalf("restore %d failed", i)
				}
				mlx.Eval(c.State()...)
			})
			snapshot.Close()
		}
		if charged > sequenceBytes {
			t.Errorf("captures charge %d bytes for non-overlapping parts of a %d-byte sequence", charged, sequenceBytes)
		}
		values := c.State()[0].Floats()
		if len(values) != 57344*width {
			t.Fatalf("restored %d values, want %d", len(values), 57344*width)
		}
		for i, got := range values {
			want := float32(i/width/chunk*chunk + 1)
			if got != want {
				t.Fatalf("restored value[%d]=%g, want %g", i, got, want)
			}
		}
		c.Free()
		mlx.DefaultStream().Synchronize()
		if got := mlx.ActiveMemory(); got > before {
			t.Errorf("hidden storage leaked: before=%d after=%d", before, got)
		}
	})
}

func TestHiddenCacheSmallSnapshots(t *testing.T) {
	for _, rows := range []int{1, 2} {
		mlxtest.RunSubtest(t, fmt.Sprintf("%d rows", rows), func(t *mlxtest.T) {
			const tokens, capturedTokens = 2048, 1024
			values := make([]float32, rows*tokens)
			for i := range values {
				values[i] = float32(i)
			}
			values[0] = math.Float32frombits(0x80000000)
			values[1] = math.Float32frombits(0x7fc01234)
			c := NewHiddenCache()
			defer c.Free()
			c.PrepareSnapshots([]int{capturedTokens})
			mlx.DefaultStream().Synchronize()
			mlx.ClearCache()
			before := mlx.ActiveMemory()
			mlx.Scoped(func() {
				c.Append(mlx.FromValues(values, rows, tokens, 1))
				mlx.Eval(c.State()...)
			})
			snapshot := c.TakeSnapshots()[0]
			defer snapshot.Close()
			c.Free()
			var got []float32
			mlx.Scoped(func() {
				got = mlx.Contiguous(snapshot.(*hiddenSnapshot).hidden, false).Floats()
			})
			if len(got) != rows*capturedTokens {
				t.Fatalf("captured %d values, want %d", len(got), rows*capturedTokens)
			}
			for i, v := range got {
				want := values[i/capturedTokens*tokens+i%capturedTokens]
				if math.Float32bits(v) != math.Float32bits(want) {
					t.Fatalf("value[%d] bits=%08x, want %08x", i, math.Float32bits(v), math.Float32bits(want))
				}
			}
			mlx.DefaultStream().Synchronize()
			bytes := rows * capturedTokens * 4
			if snapshot.Size() != bytes {
				t.Errorf("snapshot charges %d bytes, want %d", snapshot.Size(), bytes)
			}
			// Leave room for allocator granularity, but reject retaining the
			// original array, which is twice the captured range's size.
			if retained := int64(mlx.ActiveMemory()) - int64(before); retained > int64(bytes*3/2) {
				t.Errorf("small snapshot retained %d bytes for %d owned bytes", retained, bytes)
			}
		})
	}
}

func TestHiddenCacheCapturedPrefixAndLeaf(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		const tokens, width = 8312, 64
		c := NewHiddenCache()
		defer c.Free()
		mlx.DefaultStream().Synchronize()
		mlx.ClearCache()
		before := mlx.ActiveMemory()
		// Measure the backend's storage for four independent compact ranges.
		// Its allocation granularity need not match the host's page size.
		var compactBytes int
		mlx.Scoped(func() {
			var ranges []*mlx.Array
			for _, n := range []int{264, 8192 - 264, 8310 - 8192, tokens - 8310} {
				ranges = append(ranges, mlx.FromValues(make([]float32, n*width), 1, n, width))
			}
			mlx.Eval(ranges...)
			compactBytes = mlx.ActiveMemory() - before
		})
		mlx.DefaultStream().Synchronize()
		mlx.ClearCache()
		appendTokens := func(n int) {
			mlx.Scoped(func() {
				c.Append(mlx.Zeros(mlx.DTypeFloat32, 1, n, width))
			})
			mlx.Eval(c.State()...)
		}
		appendTokens(264)
		mlx.DefaultStream().Synchronize()
		live := mlx.ActiveMemory()
		prefix := c.Snapshot(0)
		defer prefix.Close()
		mlx.DefaultStream().Synchronize()
		if got := mlx.ActiveMemory(); got != live {
			t.Errorf("whole-prefix snapshot allocated %d bytes instead of sharing", got-live)
		}
		c.PrepareSnapshots([]int{8192, 8310})
		// Both captures land in the final append. The two-token leaf used by
		// generic scoring must not retain another full prefix beside them.
		for _, n := range []int{2048, 2048, 2048, 1904} {
			appendTokens(n)
		}
		mlx.DefaultStream().Synchronize()
		mlx.ClearCache()
		captured := c.TakeSnapshots()
		defer func() {
			for _, snapshot := range captured {
				if snapshot != nil {
					snapshot.Close()
				}
			}
		}()
		leaf := c.Snapshot(8310)
		defer leaf.Close()
		c.Free()
		mlx.DefaultStream().Synchronize()
		if leaf.Size() != 2*width*4 {
			t.Errorf("two-token leaf charges %d bytes, want %d", leaf.Size(), 2*width*4)
		}
		if retained := mlx.ActiveMemory() - before; retained > compactBytes {
			t.Errorf("captured prefix and leaf retained %d bytes, want compact storage %d", retained, compactBytes)
		}
		if !c.Restore(prefix, 264) || !c.Restore(captured[0], 8192) || !c.Restore(captured[1], 8310) || !c.Restore(leaf, tokens) {
			t.Fatal("could not restore captured prefix and leaf")
		}
		mlx.Eval(c.State()...)
		if got := c.Offset(); got != tokens {
			t.Fatalf("restored offset %d, want %d", got, tokens)
		}
	})
}
