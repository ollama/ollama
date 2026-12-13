package qwen4_exp

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The fused QSA prep matches the graph path it replaces, element for element
// within bf16 rounding, for single and batched verify rows.
func TestQSAPrepMatchesGraph(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		cfg := &Config{
			NumAttentionHeads: 16, NumKeyValueHeads: 2, HeadDim: 256,
			IndexerNumHeads: 4, IndexerKVHeads: 1, IndexerHeadDim: 128,
			RopeDim: 64, RMSNormEps: 1e-6,
			RopeParameters: ropeParameters{RopeTheta: 1e7, MRoPEInterleaved: true, MRoPESection: []int32{11, 11, 10}},
		}
		random := rand.New(rand.NewPCG(13, 17))
		values := func(scale float64, shape ...int) *mlx.Array {
			n := 1
			for _, d := range shape {
				n *= d
			}
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(random.NormFloat64() * scale)
			}
			return mlx.FromValues(v, shape...).AsType(mlx.DTypeBFloat16)
		}
		a := &fullAttention{
			QNorm:   nn.NewRMSNorm(values(0.2, 256), cfg.RMSNormEps),
			KNorm:   nn.NewRMSNorm(values(0.2, 256), cfg.RMSNormEps),
			Indexer: &attentionIndexer{QNorm: nn.NewRMSNorm(values(0.2, 128), cfg.RMSNormEps)},
		}
		for _, c := range []struct{ B, L int }{{1, 1}, {1, 4}, {2, 5}} {
			offsets := make([]int32, c.B)
			for i := range offsets {
				offsets[i] = int32(37 + 1000*i)
			}
			b := &batch.Batch{SeqOffsets: offsets}
			rope := newRopeTables(cfg, canonicalRopePositionRows(b, int32(c.L), nil), mlx.DTypeBFloat16)
			qgFlat := values(3, c.B, c.L, 16*512)
			kFlat := values(3, c.B, c.L, 2*256)
			vFlat := values(3, c.B, c.L, 2*256)
			indexFlat := values(3, c.B, c.L, 640)
			p, ok := qsaPrep(qgFlat, kFlat, vFlat, indexFlat, rope.cos, rope.sin, a.QNorm.Weight, a.KNorm.Weight, a.Indexer.QNorm.Weight, cfg)
			if !ok {
				t.Fatalf("B=%d L=%d: kernel declined", c.B, c.L)
			}
			attn := values(1, c.B, 16, c.L, 256)
			gate := mlx.Reshape(mlx.Reshape(qgFlat, int32(c.B), int32(c.L), 16, 512).Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(256, mlx.End)), int32(c.B), int32(c.L), 16*256)
			wantGated := mlx.Mul(mlx.Reshape(mlx.Transpose(attn, 0, 2, 1, 3), int32(c.B), int32(c.L), 16*256), mlx.Sigmoid(gate))
			gated := qsaGate(attn, qgFlat)
			if gated == nil {
				t.Fatalf("B=%d L=%d: gate kernel declined", c.B, c.L)
			}
			// The gate's sigmoid and product round as the graph's ops do.
			if same, n := bf16Identical(gated, wantGated); same != n {
				t.Fatalf("B=%d L=%d gate: %d of %d bit-identical, want all", c.B, c.L, same, n)
			}
			q, k, v := a.prepareGraph(mlx.Reshape(qgFlat, int32(c.B), int32(c.L), 16, 512), kFlat, vFlat, rope, cfg)
			iq, ik := a.Indexer.prepareGraph(indexFlat, rope.cos, rope.sin, cfg)
			for _, pair := range []struct {
				name      string
				got, want *mlx.Array
			}{{"q", p.q, q}, {"k", p.k, k}, {"v", p.v, v}, {"indexQ", p.indexQ, iq}, {"indexK", p.indexK, ik}} {
				label := fmt.Sprintf("B=%d L=%d %s", c.B, c.L, pair.name)
				if fmt.Sprint(pair.got.Dims()) != fmt.Sprint(pair.want.Dims()) {
					t.Fatalf("%s dims %v, want %v", label, pair.got.Dims(), pair.want.Dims())
				}
				requireBF16Close(t, label, pair.got, mlx.Contiguous(pair.want, false))
				same, n := bf16Identical(pair.got, mlx.Contiguous(pair.want, false))
				t.Logf("%s: %d of %d bit-identical", label, same, n)
			}
		}
	})
}

// bf16Identical counts the elements of got equal to want bit for bit; both
// are BF16, where equal fp32 values are equal bits.
func bf16Identical(got, want *mlx.Array) (int, int) {
	g, w := got.AsType(mlx.DTypeFloat32), want.AsType(mlx.DTypeFloat32)
	mlx.Eval(g, w)
	gv, wv := g.Floats(), w.Floats()
	same := 0
	for i := range gv {
		if gv[i] == wv[i] {
			same++
		}
	}
	return same, len(gv)
}

// qsaDeclineValues draws a small deterministic BF16 fixture.
func qsaDeclineValues(n int) *mlx.Array {
	values := make([]float32, n)
	for i := range values {
		values[i] = float32((i*13+5)%29-14) * 0.04
	}
	return mlx.FromValues(values, n).AsType(mlx.DTypeBFloat16)
}

// TestQSAPrepDeclines checks the prep launch's input predicates: a query/gate
// projection of the wrong rank, a key projection too small for the model's
// KV heads and an indexer projection with fewer rows than the queries must
// decline, leaving the graph path.
func TestQSAPrepDeclines(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		cfg := &Config{
			NumAttentionHeads: 16, NumKeyValueHeads: 2, HeadDim: 256,
			IndexerNumHeads: 4, IndexerKVHeads: 1, IndexerHeadDim: 128,
			RopeDim: 64, RMSNormEps: 1e-6,
			RopeParameters: ropeParameters{RopeTheta: 1e7, MRoPEInterleaved: true, MRoPESection: []int32{11, 11, 10}},
		}
		qgFlat := qsaDeclineValues(16*512).Reshape(1, 1, 16*512)
		kFlat := qsaDeclineValues(2*256).Reshape(1, 1, 2*256)
		vFlat := qsaDeclineValues(2*256).Reshape(1, 1, 2*256)
		indexFlat := qsaDeclineValues(640).Reshape(1, 1, 640)
		cos := qsaDeclineValues(64)
		sin := qsaDeclineValues(64)
		qWeight, kWeight := qsaDeclineValues(256), qsaDeclineValues(256)
		indexWeight := qsaDeclineValues(128)
		prep := func(qg, k *mlx.Array) bool {
			_, ok := qsaPrep(qg, k, vFlat, indexFlat, cos, sin, qWeight, kWeight, indexWeight, cfg)
			return ok
		}
		if !prep(qgFlat, kFlat) {
			t.Fatal("prep launch declined its supported shape")
		}
		if prep(qsaDeclineValues(16*512).Reshape(1, 16*512), kFlat) {
			t.Fatal("prep launch took a 2-D query/gate projection")
		}
		if prep(qgFlat, qsaDeclineValues(256).Reshape(1, 1, 256)) {
			t.Fatal("prep launch took keys too small for the KV heads")
		}
		// One row of a double-width indexer projection holds as many values as
		// two rows need, but the kernel strides rows by the projection's width.
		rows2 := func(n int) *mlx.Array { return qsaDeclineValues(2*n).Reshape(1, 2, n) }
		if _, ok := qsaPrep(rows2(16*512), rows2(2*256), rows2(2*256), qsaDeclineValues(1280).Reshape(1, 1, 1280),
			qsaDeclineValues(128), qsaDeclineValues(128), qWeight, kWeight, indexWeight, cfg); ok {
			t.Fatal("prep launch took an indexer projection with fewer rows than the queries")
		}
	})
}

// TestQSAGateDeclines checks the gate launch's predicates: outputs of the
// wrong rank, gates of the wrong rank, and gates too narrow for the heads
// must decline rather than read garbage.
func TestQSAGateDeclines(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		if !mlx.MetalIsAvailable() {
			t.Skip("Metal unavailable")
		}
		attn := qsaDeclineValues(16*256).Reshape(1, 16, 1, 256)
		qgFlat := qsaDeclineValues(16*512).Reshape(1, 1, 16*512)
		if got := qsaGate(attn, qgFlat); got == nil {
			t.Fatal("gate launch declined its supported shape")
		}
		if got := qsaGate(qsaDeclineValues(16*256).Reshape(16, 1, 256), qgFlat); got != nil {
			t.Fatal("gate launch took a 3-D attention output")
		}
		if got := qsaGate(attn, qsaDeclineValues(16*512).Reshape(1, 16*512)); got != nil {
			t.Fatal("gate launch took a 2-D gate")
		}
		if got := qsaGate(attn, qsaDeclineValues(16*512-512).Reshape(1, 1, 16*512-512)); got != nil {
			t.Fatal("gate launch took a gate too narrow for the heads")
		}
	})
}
