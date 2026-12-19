package inkling2

// The inline relative bias. The prologue writes each (row, head, token)'s
// 16 rounded relative values instead of a 1024-wide BF16 table, and the
// prefill attention core recomputes each bias it needs from them with the
// prologue's fma chain and BF16 rounding. Paths that still need the table
// expand it from the profile here, with the same arithmetic, so every result
// stays bit-exact. The win is where the table write of the prologue dominated
// (windows: 20 of 24 physical layers) and it removes the per-visit table write
// without adding resident memory (the 16-value profile replaces the 1024-wide
// row in the same tensor).

import (
	"math"

	"github.com/ollama/ollama/mlx"
)

var relativeProfileTableKernel = mlx.NewKernel(mlx.KernelSpec{
	Name:    "inkling2_relative_profile_table",
	Inputs:  []string{"profile", "projection"},
	Outputs: []string{"table"},
	Metal: mlx.KernelSource{Source: `
const uint d = thread_position_in_grid.x, slot = thread_position_in_grid.y;
if (d >= uint(Distances)) return;
float acc = 0.0f;
for (uint j = 0; j < RelDim; ++j) acc = fma(float(profile[slot * RelDim + j]), float(projection[j * Distances + d]), acc);
table[size_t(slot) * Distances + d] = bfloat(acc);
`},
})

// relativeTableFromProfile expands profile [rows, heads, tokens, relDim]
// through projection [relDim, distances] into the bias table the prologue
// writes, bit for bit, or nil when it cannot run.
func relativeTableFromProfile(profile, projection *mlx.Array) *mlx.Array {
	if !mlx.MetalIsAvailable() || profile == nil || projection == nil || profile.NumDims() != 4 || projection.NumDims() != 2 ||
		profile.DType() != mlx.DTypeBFloat16 || profile.Dim(3) != projection.Dim(0) {
		return nil
	}
	relDim, distances := projection.Dim(0), projection.Dim(1)
	slots := profile.Size() / relDim
	if relDim < 1 || relDim > 32 || uint64(slots)*uint64(distances) > math.MaxInt32 {
		return nil
	}
	out, ok := relativeProfileTableKernel.ApplyMetal(mlx.KernelLaunch{
		Inputs:  []*mlx.Array{mlx.Contiguous(profile, false), projection},
		Ints:    []mlx.KernelIntArg{{Name: "RelDim", Value: relDim}, {Name: "Distances", Value: distances}},
		Outputs: []mlx.KernelOutput{{Name: "table", Shape: []int32{int32(profile.Dim(0)), int32(profile.Dim(1)), int32(profile.Dim(2)), int32(distances)}, DType: mlx.DTypeBFloat16}},
		Grid:    [3]int{(distances + 127) / 128 * 128, slots, 1}, ThreadGroup: [3]int{128, 1, 1},
	})
	if !ok {
		return nil
	}
	return out[0]
}

// transposedPositionProjection is projection [relDim, distances] as a
// contiguous BF16 [distances, relDim] copy, for the inline-bias core; the
// model makes it once at load.
func transposedPositionProjection(projection *mlx.Array) *mlx.Array {
	if projection == nil || projection.NumDims() != 2 {
		return nil
	}
	return mlx.Contiguous(projection.Transpose(1, 0).AsType(mlx.DTypeBFloat16), false)
}

// relativeInlineBiasRuns reports whether the prefill core recomputes the bias
// inline for a visit over keys history keys with a window, instead of the
// prologue writing the table. Chained per-visit timings (prologue + core,
// 2048 queries) against the table path.
func relativeInlineBiasRuns(keys, window int, architecture string) bool {
	generation, size := mlx.AppleGPU(architecture)
	switch {
	case !mlx.HasMetalTensorOps():
		return false
	case generation < 16:
		// M1 and M3 cannot run the core; this keeps the whole M2 family on
		// the table path.
		return false
	case window < keys:
		return true
	case generation >= 17 && (size == 's' || size == 'd'):
		// Faster through 8K keys, neutral beyond.
		return keys <= 8192
	}
	// Faster through 2K keys.
	return keys <= 2048
}
