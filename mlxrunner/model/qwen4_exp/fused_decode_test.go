package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"sort"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func fusedPattern(seed float64, shape ...int) *mlx.Array {
	n := 1
	for _, d := range shape {
		n *= d
	}
	a := mlx.Arange(seed, seed+float64(n), 1, mlx.DTypeFloat32)
	return mlx.Sin(mlx.MulScalar(a, 0.6180339)).Reshape(shape...).AsType(mlx.DTypeBFloat16)
}

func maxAbsDiff(t *testing.T, a, b *mlx.Array) float64 {
	t.Helper()
	d := a.AsType(mlx.DTypeFloat32).Subtract(b.AsType(mlx.DTypeFloat32)).Abs().Reshape(-1).MaxAxis(0, false)
	mlx.Eval(d)
	return float64(d.Floats()[0])
}

func TestFusedDecodeKernels(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		const n, E, K, H, S = 3, 256, 8, 2048, 4
		mlx.Scoped(func() {
			// Router: same expert set and renormalized scores as the graph.
			logits := mlx.MulScalar(fusedPattern(1, 1, n, E+1).AsType(mlx.DTypeFloat32), 4).AsType(mlx.DTypeBFloat16)
			ids, scores := routerTopK(logits, n, E, K)
			if ids == nil {
				t.Fatal("router kernel declined")
			}
			probs := mlx.SoftmaxAxis(logits.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, E)), -1, true)
			mlx.Eval(ids, scores, probs)
			p := probs.AsType(mlx.DTypeFloat32).Floats()
			got := ids.AsType(mlx.DTypeInt32).Ints()
			gotScores := scores.AsType(mlx.DTypeFloat32).Floats()
			for r := 0; r < n; r++ {
				order := make([]int, E)
				for i := range order {
					order[i] = i
				}
				row := p[r*E : (r+1)*E]
				sort.SliceStable(order, func(a, b int) bool { return row[order[a]] > row[order[b]] })
				var sum float64
				for k := 0; k < K; k++ {
					sum += float64(row[order[k]])
				}
				for k := 0; k < K; k++ {
					if int(got[r*K+k]) != order[k] {
						t.Fatalf("row %d route %d: expert %d, want %d", r, k, got[r*K+k], order[k])
					}
					want := float64(row[order[k]]) / sum
					if math.Abs(float64(gotScores[r*K+k])-want) > 1e-2*want+1e-4 {
						t.Fatalf("row %d route %d: score %v, want %v", r, k, gotScores[r*K+k], want)
					}
				}
			}

			// Mix: sum_s streams*sigmoid(mix)/count.
			count := mlx.NewScalarArray(float32(S)).AsType(mlx.DTypeBFloat16).Reshape(1)
			streams := fusedPattern(3, 1, n, S, H)
			mix := fusedPattern(5, 1, n, S*H)
			fused := hcMix(streams, mix, count, n, S, H, []int32{1, n, H})
			ref := hyperConnectionMix(streams, mlx.Reshape(mix, 1, n, S, H), count)
			if d := maxAbsDiff(t, fused, ref); d > 1.5e-2 {
				t.Fatalf("mix max diff %v", d)
			}

			// Combine + inject.
			residual := fusedPattern(7, 1, n, S*H)
			down := fusedPattern(11, n, K, 1, H)
			shared := fusedPattern(13, 1, n, H)
			inj := fusedPattern(17, 1, n, 260)
			out := combineInject(residual, down, scores, shared, logits, E, inj, 256, count, n, K, H, S)
			moe := mlx.Sum(mlx.Mul(mlx.Reshape(down, 1, n, K, H), mlx.ExpandDims(mlx.Reshape(scores, 1, n, K), -1)), 2, false)
			gate := logits.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(E, E+1))
			branch := mlx.Add(moe, mlx.Mul(shared, mlx.Sigmoid(gate)))
			refOut := hyperConnectionInject(mlx.Reshape(residual, 1, n, S, H), branch,
				inj.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(256, 260)), count)[0]
			if d := maxAbsDiff(t, out, mlx.Reshape(refOut, 1, n, S*H)); d > 3e-2 {
				t.Fatalf("combine max diff %v", d)
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestMXFP8QMV(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		mlx.Scoped(func() {
			for _, s := range [][2]int{{8192, 2048}, {260, 8192}, {8192, 256}, {2048, 512}, {1000, 4096}} {
				n, k := s[0], s[1]
				w := mlx.MulScalar(fusedPattern(1, n, k).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16)
				ref := nn.NewQuantizedLinear(w, nil, 32, 8, "mxfp8")
				fast := wrapMXFP8(ref)
				if _, ok := fast.(*fastMXFP8); !ok {
					t.Fatalf("%dx%d not wrapped", n, k)
				}
				for _, m := range []int{1, 3, 8} {
					x := fusedPattern(float64(m), 1, m, k)
					want, got := ref.Forward(x), fast.Forward(x)
					scale := want.AsType(mlx.DTypeFloat32).Abs().Reshape(-1).MaxAxis(0, false)
					mlx.Eval(scale)
					if d := maxAbsDiff(t, got, want); d > 1e-2*float64(scale.Floats()[0])+1e-3 {
						t.Fatalf("%dx%d m=%d: max diff %v (scale %v)", n, k, m, d, scale.Floats()[0])
					}
				}
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestHCPrepareFused(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		const S, H, D = 4, 2048, 256
		cfg := &Config{HiddenSize: H, HCCount: S, RMSNormEps: 1e-6}
		mlx.Scoped(func() {
			for _, inject := range []bool{true, false} {
				n := D
				if inject {
					n += S
				}
				q := func(seed float64, o, i int) nn.LinearLayer {
					w := mlx.MulScalar(fusedPattern(seed, o, i).AsType(mlx.DTypeFloat32), 0.03).AsType(mlx.DTypeBFloat16)
					return wrapMXFP8(nn.NewQuantizedLinear(w, nil, 32, 8, "mxfp8"))
				}
				h := &hyperConnection{
					Norm: &streamRMSNorm{Weight: mlx.AddScalar(mlx.MulScalar(fusedPattern(9, S, H).AsType(mlx.DTypeFloat32), 0.1), 1).AsType(mlx.DTypeBFloat16),
						Eps: 1e-6, EpsArr: mlx.NewScalarArray(float32(1e-6))},
					InputMixUp: q(2, S*H, D),
					MixDownDim: D,
					Count:      mlx.NewScalarArray(float32(S)).AsType(mlx.DTypeBFloat16),
				}
				if inject {
					h.PackedInput = q(1, n, S*H)
				} else {
					h.InputMixDown = q(1, n, S*H)
				}
				for _, m := range []int{1, 2, hcPrepMaxRows} {
					x := mlx.MulScalar(fusedPattern(float64(10+m), 1, m, S*H).AsType(mlx.DTypeFloat32), 2).AsType(mlx.DTypeBFloat16)
					got, gs, ok := h.prepareFused(x, cfg)
					if !ok {
						panic("fused prepare declined")
					}
					t.Setenv("QWEN_NOHCPREP", "1")
					want, ws := h.Prepare(x, cfg)
					os.Unsetenv("QWEN_NOHCPREP")
					if d := maxAbsDiff(t, got, want); d > 2e-2 {
						panic(fmt.Sprintf("inject=%v m=%d: branch max diff %v", inject, m, d))
					}
					wp := ws.packed
					if wp == nil {
						wp = h.InputMixDown.Forward(h.Norm.Forward(x, 1e-6))
					}
					pm := wp.AsType(mlx.DTypeFloat32).Abs().Reshape(-1).MaxAxis(0, false)
					mlx.Eval(pm)
					fmt.Printf("inject=%v m=%d packed maxabs %v diff %v\n", inject, m, pm.Floats()[0], maxAbsDiff(t, gs.packed, wp))
					if d := maxAbsDiff(t, gs.packed, wp); d > 1e-2*float64(pm.Floats()[0])+1e-2 {
						panic(fmt.Sprintf("inject=%v m=%d: packed max diff %v", inject, m, d))
					}
				}
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestMoEFused(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		const E, H, I, K, S = 16, 512, 256, 4, 4
		mlx.Scoped(func() {
			mk := func(seed float64, o, i int) *expertProjection {
				w := mlx.MulScalar(fusedPattern(seed, E, o, i).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16)
				q, sc, _ := mlx.Quantize(w, 16, 4, "nvfp4")
				gsv := make([]float32, E)
				for e := range gsv {
					gsv[e] = 448 * 6 * (0.5 + 0.1*float32(e))
				}
				return &expertProjection{Weight: q, Scales: sc, GlobalScale: mlx.FromValues(gsv, E), GroupSize: 16, Bits: 4, Mode: "nvfp4"}
			}
			q8 := func(seed float64, o, i int) nn.LinearLayer {
				w := mlx.MulScalar(fusedPattern(seed, o, i).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16)
				return wrapMXFP8(nn.NewQuantizedLinear(w, nil, 32, 8, "mxfp8"))
			}
			moe := &sparseMoE{GateUp: mk(1, 2*I, H), Down: mk(2, H, I),
				SharedPacked: q8(11, 2*I, H), Shared: &denseMLP{DownProj: q8(12, H, I)}}
			for _, n := range []int{1, 3} {
				x := fusedPattern(3, 1, n, H)
				idv := make([]int32, n*K)
				for i := range idv {
					idv[i] = int32((i*5 + 3) % E)
				}
				ids := mlx.FromValues(idv, n, K).AsType(mlx.DTypeUint32)
				scores := mlx.MulScalar(mlx.AddScalar(fusedPattern(4, n, K).AsType(mlx.DTypeFloat32), 1.5), 0.25).AsType(mlx.DTypeBFloat16)
				shared := fusedPattern(5, 1, n, H)
				logits := fusedPattern(6, 1, n, E+1)
				residual := fusedPattern(7, 1, n, S*H)
				inj := fusedPattern(8, 1, n, 260)
				count := mlx.NewScalarArray(float32(S)).AsType(mlx.DTypeBFloat16).Reshape(1)
				got := moe.fusedExperts(x, ids, scores, shared, logits, E, residual, inj, 256, count, n, K, H, S)
				if got == nil {
					panic("fused experts declined")
				}
				xFlat := mlx.Reshape(x, int32(n), 1, 1, int32(H))
				gateUp := moe.GateUp.Forward(xFlat, ids, false)
				hidden := mlx.SwiGLU(gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, I)),
					gateUp.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(I, mlx.End)))
				down := moe.Down.Forward(hidden, ids, false)
				want := combineInject(residual, down, scores, shared, logits, E, inj, 256, count, n, K, H, S)
				pm := want.AsType(mlx.DTypeFloat32).Abs().Reshape(-1).MaxAxis(0, false)
				mlx.Eval(pm)
				d := maxAbsDiff(t, got, want)
				fmt.Printf("moe n=%d maxabs %v diff %v\n", n, pm.Floats()[0], d)
				if d > 2e-2*float64(pm.Floats()[0])+1e-2 {
					panic(fmt.Sprintf("moe n=%d: max diff %v", n, d))
				}
				// The shared expert computed in the fused kernels.
				gu := moe.SharedPacked.Forward(x)
				sh := moe.Shared.DownProj.Forward(mlx.SwiGLU(gu.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, I)),
					gu.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(I, mlx.End))))
				want = combineInject(residual, down, scores, sh, logits, E, inj, 256, count, n, K, H, S)
				got = moe.fusedExperts(x, ids, scores, nil, logits, E, residual, inj, 256, count, n, K, H, S)
				if got == nil {
					panic("fused shared declined")
				}
				d = maxAbsDiff(t, got, want)
				fmt.Printf("moe+shared n=%d diff %v\n", n, d)
				if d > 2e-2*float64(pm.Floats()[0])+1e-2 {
					panic(fmt.Sprintf("moe+shared n=%d: max diff %v", n, d))
				}
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

// splitRecorder is a recurrent cache with per-token snapshot splits that
// records the boundary states it is given.
type splitRecorder struct {
	*cache.RecurrentCache
	capture     bool
	hist        *nn.RecurrentHistory
	conv, delta []*mlx.Array
}

func (r *splitRecorder) Get(*batch.Batch, mlx.DType) *nn.RecurrentHistory { return r.hist }

func (r *splitRecorder) SnapshotSplits(n int) []int {
	if !r.capture {
		return nil
	}
	s := make([]int, 0, n)
	for i := 1; i < n; i++ {
		s = append(s, i)
	}
	return s
}

func (r *splitRecorder) Put(_ *batch.Batch, conv, delta []*mlx.Array) {
	r.conv, r.delta = conv, delta
}

func TestGDNFused(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		const hk, dk, hv, dv, kc, H = 2, 128, 4, 128, 4, 512
		const C = 2*hk*dk + hv*dv
		cfg := &Config{LinearNumKeyHeads: hk, LinearKeyHeadDim: dk, LinearNumValueHeads: hv,
			LinearValueHeadDim: dv, LinearConvKernelDim: kc, RMSNormEps: 1e-6}
		mlx.Scoped(func() {
			convW := mlx.MulScalar(fusedPattern(1, C, kc).AsType(mlx.DTypeFloat32), 0.5).AsType(mlx.DTypeBFloat16)
			a := &linearAttention{
				Conv:       nn.NewConv1d(mlx.ExpandDims(convW, 2), nil, 1, 0, 1, C),
				NormWeight: mlx.AddScalar(mlx.MulScalar(fusedPattern(2, dv).AsType(mlx.DTypeFloat32), 0.2), 1).AsType(mlx.DTypeBFloat16),
				DtBias:     fusedPattern(3, hv),
				AExp:       mlx.AddScalar(mlx.MulScalar(fusedPattern(4, hv).AsType(mlx.DTypeFloat32), 0.3), 0.5),
				B:          nn.NewLinear(mlx.MulScalar(fusedPattern(21, hv, H).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16), nil),
				A:          nn.NewLinear(mlx.MulScalar(fusedPattern(22, hv, H).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16), nil),
			}
			mlx.Eval(a.prepareGDN(cfg)...)
			prior := fusedPattern(5, 1, kc-1, C)
			delta := mlx.MulScalar(fusedPattern(6, 1, hv, dv, dk).AsType(mlx.DTypeFloat32), 0.1)
			for _, capture := range []bool{false, true} {
				for _, L := range []int{1, 2, 4, 8} {
					qkv := fusedPattern(7+float64(L), 1, L, C)
					z := fusedPattern(8+float64(L), 1, L, hv, dv)
					x := fusedPattern(9+float64(L), 1, L, H)
					ba := mlx.Concatenate([]*mlx.Array{a.B.Forward(x), a.A.Forward(x)}, -1)
					b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, L), SeqOffsets: []int32{0}, SeqQueryLens: []int32{int32(L)}}
					hist := nn.NewRecurrentHistory(prior, delta)
					fc := &splitRecorder{RecurrentCache: cache.NewRecurrentCache(kc-1, C, hv, dv, dk), capture: capture, hist: hist}
					got := a.forwardFused(b, fc, x, qkv, z, cfg)
					if got == nil {
						panic(fmt.Sprintf("gdn fused declined L=%d", L))
					}
					opts := []nn.RecurrentOption{nn.WithConvSiLU(), nn.WithRecurrentHistory(hist)}
					if splits := fc.SnapshotSplits(L); len(splits) > 0 {
						opts = append(opts, nn.WithSnapshotSplits(splits))
					}
					conv, convStates := nn.CausalConv1D(b, qkv, a.Conv, kc-1, opts...)
					y, deltaStates := nn.GatedDelta(b, conv, ba, a.DtBias, a.AExp, opts...)
					y = linearAttentionOutputGate(mlx.RMSNormFn(y, a.NormWeight, cfg.RMSNormEps).AsType(y.DType()), z)
					want := mlx.Reshape(y, 1, int32(L), hv*dv)
					d := maxAbsDiff(t, got, want)
					fmt.Printf("gdn L=%d capture=%v diff %v\n", L, capture, d)
					if d > 2e-2 {
						panic(fmt.Sprintf("gdn L=%d capture=%v: out diff %v", L, capture, d))
					}
					if len(fc.conv) != len(convStates) || len(fc.delta) != len(deltaStates) {
						panic(fmt.Sprintf("gdn L=%d: %d/%d states, want %d/%d", L, len(fc.conv), len(fc.delta), len(convStates), len(deltaStates)))
					}
					for i := range convStates {
						if fmt.Sprint(fc.conv[i].Dims()) != fmt.Sprint(convStates[i].Dims()) || fmt.Sprint(fc.delta[i].Dims()) != fmt.Sprint(deltaStates[i].Dims()) {
							panic(fmt.Sprintf("gdn L=%d state %d shapes %v %v want %v %v", L, i, fc.conv[i].Dims(), fc.delta[i].Dims(), convStates[i].Dims(), deltaStates[i].Dims()))
						}
						if d := maxAbsDiff(t, fc.conv[i], convStates[i]); d != 0 {
							panic(fmt.Sprintf("gdn L=%d conv state %d diff %v", L, i, d))
						}
						if d := maxAbsDiff(t, fc.delta[i], deltaStates[i]); d > 1e-3 {
							panic(fmt.Sprintf("gdn L=%d delta state %d diff %v", L, i, d))
						}
					}
				}
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestMXFP8Inject(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		const S, H, K, D = 4, 1024, 2048, 256
		cfg := &Config{HCCount: S, HiddenSize: H}
		mlx.Scoped(func() {
			w := mlx.MulScalar(fusedPattern(1, H, K).AsType(mlx.DTypeFloat32), 0.05).AsType(mlx.DTypeBFloat16)
			proj := wrapMXFP8(nn.NewQuantizedLinear(w, nil, 32, 8, "mxfp8")).(*fastMXFP8)
			h := &hyperConnection{Count: mlx.NewScalarArray(float32(S)).AsType(mlx.DTypeBFloat16), MixDownDim: D}
			for _, n := range []int{3, 1, 8} {
				x := fusedPattern(2, 1, n, K)
				residual := fusedPattern(3, 1, n, S*H)
				packed := mlx.MulScalar(fusedPattern(4, 1, n, D+S).AsType(mlx.DTypeFloat32), 3).AsType(mlx.DTypeBFloat16)
				state := hyperConnectionState{residual: residual, packed: packed,
					inject: packed.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(D, mlx.End))}
				got := h.injectProjection(state, proj, x, cfg)
				want := h.Inject(state, proj.Forward(x), cfg)
				d := maxAbsDiff(t, got, want)
				fmt.Printf("inject n=%d diff %v\n", n, d)
				if d != 0 {
					df := got.AsType(mlx.DTypeFloat32).Subtract(want.AsType(mlx.DTypeFloat32)).Abs().Reshape(-1)
					idx := df.Argmax(0, false).AsType(mlx.DTypeInt32)
					mlx.Eval(idx)
					i := idx.Ints()[0]
					g, w2, r := got.Reshape(-1).AsType(mlx.DTypeFloat32), want.Reshape(-1).AsType(mlx.DTypeFloat32), residual.Reshape(-1).AsType(mlx.DTypeFloat32)
					mlx.Eval(g, w2, r, packed)
					fmt.Println("idx", i, "got", g.Floats()[i], "want", w2.Floats()[i], "res", r.Floats()[i], "row", i/(S*H), "stream", (i%(S*H))/H)
					nz := 0
					for j, v := range df.AsType(mlx.DTypeFloat32).Floats() {
						if v != 0 {
							nz++
							if nz < 5 {
								fmt.Println(" nz", j, j/(S*H), (j%(S*H))/H, j%H)
							}
						}
					}
					fmt.Println("nonzero", nz)
					br := proj.Forward(x).Reshape(-1).AsType(mlx.DTypeFloat32)
					pk := packed.Reshape(-1).AsType(mlx.DTypeFloat32)
					mlx.Eval(br, pk)
					for row := 0; row < n; row++ {
						for st := 0; st < S; st++ {
							o := (row*S+st)*H + 5
							fmt.Printf("row %d st %d logit %v branch %v got-res %v want-res %v\n", row, st, pk.Floats()[row*(D+S)+D+st], br.Floats()[row*H+5],
								g.Floats()[o]-r.Floats()[o], w2.Floats()[o]-r.Floats()[o])
						}
					}
				}
				if d != 0 {
					panic(fmt.Sprintf("inject n=%d diff %v", n, d))
				}
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestTwoStageHead(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		const V, K = 5000, 512
		mlx.Scoped(func() {
			rng := rand.New(rand.NewPCG(1, 2))
			wv := make([]float32, V*K)
			for i := range wv {
				wv[i] = float32(rng.NormFloat64() * 0.05)
			}
			w := mlx.FromValues(wv, V, K).AsType(mlx.DTypeBFloat16)
			m := &Model{LMHead: wrapMXFP8(nn.NewQuantizedLinear(w, nil, 32, 8, "mxfp8"))}
			m.MTP = &MTPHead{}
			m.prepareDraftHead()
			if m.DraftHead == nil {
				panic("no draft head")
			}
			for _, rows := range []int{1, 3} {
				hv := make([]float32, rows*K)
				for i := range hv {
					hv[i] = float32(rng.NormFloat64())
				}
				hidden := mlx.FromValues(hv, 1, rows, K).AsType(mlx.DTypeBFloat16)
				full := m.LMHead.Forward(hidden).AsType(mlx.DTypeFloat32)
				for _, k := range []int{1, 5, 20} {
					got := m.UnembedTopK(hidden, k)
					if got == nil {
						panic("two-stage declined")
					}
					g := got.AsType(mlx.DTypeFloat32)
					idx := mlx.TopKIndices(full, k)
					fk := mlx.TakeAlongAxis(full, idx, -1)
					gk := mlx.TakeAlongAxis(g, idx, -1)
					// Every exact top-k token is rescored; the rescore may round
					// differently from the full head's matvec by an ulp.
					d := maxAbsDiff(t, fk, gk)
					// Every finite logit is the exact one.
					finite := g.Greater(mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, 1), -1e30))
					zero := mlx.Zeros(mlx.DTypeFloat32, 1)
					df := maxAbsDiff(t, mlx.Where(finite, g, zero), mlx.Where(finite, full, zero))
					n := finite.AsType(mlx.DTypeFloat32).SumAxis(-1, false).Reshape(-1).MaxAxis(0, false)
					mlx.Eval(n)
					fmt.Printf("twostage rows=%d k=%d topk diff %v finite diff %v rescored %v\n", rows, k, d, df, n.Floats()[0])
					if d > 0.07 || df > 0.07 {
						panic(fmt.Sprintf("two-stage rows=%d k=%d: diff %v / %v", rows, k, d, df))
					}
				}
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestAttnFused(t *testing.T) {
	worker := mlxtest.Worker(t)
	if err := worker.Do(t.Context(), func() error {
		if !mlx.MetalIsAvailable() {
			t.Skip("needs Metal")
		}
		const NH, NKV, HD, RD = 16, 2, 256, 64
		cfg := &Config{NumAttentionHeads: NH, NumKeyValueHeads: NKV, HeadDim: HD, RopeDim: RD, RMSNormEps: 1e-6}
		mlx.Scoped(func() {
			a := &fullAttention{
				QNorm:   &nn.RMSNorm{Weight: mlx.AddScalar(mlx.MulScalar(fusedPattern(1, HD).AsType(mlx.DTypeFloat32), 0.3), 1).AsType(mlx.DTypeBFloat16)},
				KNorm:   &nn.RMSNorm{Weight: mlx.AddScalar(mlx.MulScalar(fusedPattern(2, HD).AsType(mlx.DTypeFloat32), 0.3), 1).AsType(mlx.DTypeBFloat16)},
				AttnEps: mlx.FromValues([]float32{1e-6}, 1),
			}
			for _, L := range []int{1, 3} {
				qgRaw := mlx.MulScalar(fusedPattern(3+float64(L), 1, L, NH*2*HD).AsType(mlx.DTypeFloat32), 4).AsType(mlx.DTypeBFloat16)
				kRaw := mlx.MulScalar(fusedPattern(4+float64(L), 1, L, NKV*HD).AsType(mlx.DTypeFloat32), 4).AsType(mlx.DTypeBFloat16)
				pos := make([]int32, L*3)
				for i := range L {
					pos[i*3], pos[i*3+1], pos[i*3+2] = int32(100+i), int32(100+i), int32(100+i)
				}
				cos, sin := qsaRopeCosSin(&Config{RopeDim: RD, RopeParameters: ropeParameters{RopeTheta: 1e7}}, mlx.FromValues(pos, 1, 1, L, 3), mlx.DTypeBFloat16)
				q, k := a.qkNormRope(qgRaw, kRaw, cos, sin, cfg)
				if q == nil {
					panic("qk fused declined")
				}
				qg := mlx.Reshape(qgRaw, 1, int32(L), NH, HD*2)
				wq := qg.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(0, HD))
				wk := mlx.Reshape(kRaw, 1, int32(L), NKV, HD)
				wq = applyQwenRoPE(mlx.Transpose(a.QNorm.Forward(wq, 1e-6), 0, 2, 1, 3), cos, sin, RD)
				wk = applyQwenRoPE(mlx.Transpose(a.KNorm.Forward(wk, 1e-6), 0, 2, 1, 3), cos, sin, RD)
				dq, dk := maxAbsDiff(t, q, wq), maxAbsDiff(t, k, wk)
				attn := fusedPattern(9+float64(L), 1, NH, L, HD)
				g := attnGate(attn, qgRaw, cfg)
				gate := mlx.Reshape(qg.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(), mlx.Slice(HD, mlx.End)), 1, int32(L), NH*HD)
				wg := mlx.Mul(mlx.Reshape(mlx.Transpose(attn, 0, 2, 1, 3), 1, int32(L), NH*HD), mlx.Sigmoid(gate))
				dg := maxAbsDiff(t, g, wg)
				fmt.Printf("attn L=%d q %v k %v gate %v\n", L, dq, dk, dg)
				if dq != 0 || dk != 0 || dg != 0 {
					panic(fmt.Sprintf("attn L=%d diffs %v %v %v", L, dq, dk, dg))
				}
			}
		})
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}
