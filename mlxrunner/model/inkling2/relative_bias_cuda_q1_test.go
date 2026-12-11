package inkling2

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
)

func TestCUDAQ1RelativeBiasPositionGuard(t *testing.T) {
	b := &batch.Batch{
		SeqOffsets:   []int32{0, 255, 256, 389, 1023, 8191, 8192, 131071},
		SeqQueryLens: []int32{1, 1, 1, 1, 1, 1, 1, 1},
	}
	if !eligibleRelativeBiasQ1(b) {
		t.Fatal("independent positions across the former trial limit must be eligible")
	}
	b.SeqOffsets[0] = -1
	if eligibleRelativeBiasQ1(b) {
		t.Fatal("a negative offset reached the Q1 candidate")
	}
	b.SeqOffsets[0] = 0
	b.SeqQueryLens[0] = 0
	if eligibleRelativeBiasQ1(b) {
		t.Fatal("an inactive row reached the Q1 candidate")
	}
	b.SeqQueryLens[0] = 2
	if eligibleRelativeBiasQ1(b) {
		t.Fatal("two queries reached the Q1 candidate")
	}
	b.SeqQueryLens = b.SeqQueryLens[:7]
	if eligibleRelativeBiasQ1(b) || eligibleRelativeBiasQ1(nil) {
		t.Fatal("incomplete batch metadata reached the Q1 candidate")
	}
}

func TestCUDAQ1RelativeBiasBitwise(t *testing.T) {
	for _, name := range []string{"clipped", "strided", "basis", "long_temperature"} {
		mlxtest.RunSubtest(t, name, func(t *mlxtest.T) {
			if mlx.KernelArchitecture() != "sm_121" {
				t.Skip("requires the CUDA SM121 stock-runtime path")
			}
			mlx.Scoped(func() {
				const rows, heads = relativeBiasRows, relativeBiasHeads
				const channels, distances = relativeBiasChannels, relativeBiasDistances
				rng := rand.New(rand.NewPCG(112, 569))
				values := func(shape ...int) *mlx.Array { return draftTestValues(rng, 1.25, shape...) }
				projection := values(channels, distances)
				profile := clipL2(values(rows, 1, heads, channels), values(heads, channels), nil, 8)
				switch name {
				case "strided":
					padded := values(rows, 1, heads, channels+4)
					profile = padded.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(2, 2+channels))
					projection = values(channels, distances+8).Slice(mlx.Slice(), mlx.Slice(4, 4+distances))
				case "basis":
					entries := make([]float32, rows*heads*channels)
					for i := range rows * heads {
						entries[i*channels+i%channels] = 1 + float32(i/16)
					}
					profile = mlx.FromValues(entries, rows, 1, heads, channels).AsType(mlx.DTypeBFloat16)
				case "long_temperature":
					// Cover positions on both sides of the publisher's global-attention floor.
					b := &batch.Batch{
						SeqOffsets:   []int32{366, 389, 8190, 8191, 8192, 12287, 32767, 131071},
						SeqQueryLens: []int32{1, 1, 1, 1, 1, 1, 1, 1},
					}
					if !eligibleRelativeBiasQ1(b) {
						t.Fatal("mixed long positions were excluded")
					}
					a := selfAttention{logFloor: 8192, logAlpha: 0.1}
					temperature := a.temperature(b, rows, 1)
					if temperature == nil || temperature.DType() != mlx.DTypeFloat32 {
						t.Fatal("expected an FP32 per-row temperature for mixed long positions")
					}
					scales := temperature.Floats()
					if scales[0] != 1 || scales[3] != 1 || scales[4] <= 1 || scales[7] <= scales[4] {
						t.Fatalf("expected both unchanged and scaled relative profiles, got %v", scales)
					}
					profile = clipL2(values(rows, 1, heads, channels), values(heads, channels), temperature, 8)
				}
				got := relativeBiasCUDAQ1(profile, projection)
				if got == nil || got.DType() != mlx.DTypeBFloat16 || got.NumDims() != 4 ||
					got.Dim(0) != rows || got.Dim(1) != heads || got.Dim(2) != 1 || got.Dim(3) != distances {
					t.Fatal("eligible BF16 product did not produce a full distance table")
				}
				want := profile.Matmul(projection).Transpose(0, 2, 1, 3)
				if !slices.Equal(got.Dims(), want.Dims()) {
					t.Fatalf("relative bias shape = %v, want %v", got.Dims(), want.Dims())
				}
				if err := requireExact("relative bias", got, want); err != nil {
					t.Fatal(err)
				}
			})
		})
	}
}
