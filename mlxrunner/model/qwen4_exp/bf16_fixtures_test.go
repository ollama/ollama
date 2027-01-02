package qwen4_exp

import (
	"math/rand/v2"

	"github.com/ollama/ollama/mlx"
)

// randomBF16 returns BF16 values of the given shape, the last dimension a
// multiple of four, with random signs and magnitudes in [2^e, 2^(e+1)). It
// fills four values per random word: element-wise generation dominates these
// tests under the race detector.
func randomBF16(random *rand.Rand, e int, shape ...int) *mlx.Array {
	size := 1
	for _, d := range shape {
		size *= d
	}
	exponent := uint64(127+e) << 7
	base := exponent | exponent<<16 | exponent<<32 | exponent<<48
	words := make([]uint64, size/4)
	for i := range words {
		words[i] = random.Uint64()&0x807f807f807f807f | base
	}
	packed := append(shape[:len(shape)-1:len(shape)-1], shape[len(shape)-1]/4)
	return mlx.FromValues(words, packed...).View(mlx.DTypeBFloat16)
}
