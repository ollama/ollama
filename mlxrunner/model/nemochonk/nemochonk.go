package nemochonk

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	"github.com/ollama/ollama/tokenizer"
)

const architecture = "NemoChonkForCausalLM"

func init() {
	model.Register(architecture, newModel)
}

var (
	_ model.Model      = (*Model)(nil)
	_ model.MediaModel = (*Model)(nil)
)

// quantization is the checkpoint's default and per-tensor quantization.
type quantization struct {
	groupSize, bits int
	mode            string
	tensors         map[string]*model.TensorQuantInfo
}

type Model struct {
	cfg   *Config
	tok   *tokenizer.Tokenizer
	quant quantization

	Embed   nn.EmbeddingLayer
	Blocks  []*Block
	Readout *wideRead
	Norm    *nn.RMSNorm
	Output  *mlx.Array // [vocab, dim]; FP32 when the checkpoint unembeds in FP32
	// OutputQ replaces Output when the import quantized the output head.
	OutputQ nn.LinearLayer
	MTP     *mtpHead       // nil when the import carries no MTP head
	Vision  *visionEncoder // nil when the import carries no vision encoder
}

// Block is one decoder block: a mixer and an optional feed-forward, each
// reading from and writing to the wide residual streams.
type Block struct {
	MixerNorm *nn.RMSNorm
	MixerConn *wideConnection
	GDP       *gatedDeltaProduct
	Attention *sparseMQA

	FFNNorm *nn.RMSNorm
	FFNConn *wideConnection
	Dense   *denseFFN
	MoE     *shortcutMoE
}

func newModel(root *model.Root) (model.Model, error) {
	data, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	cfg, err := parseConfig(data)
	if err != nil {
		return nil, err
	}
	tok, err := loadTokenizer(root, cfg)
	if err != nil {
		return nil, err
	}
	m := &Model{cfg: cfg, tok: tok}
	m.quant.groupSize, m.quant.bits, m.quant.mode, m.quant.tensors = root.Quantization()
	return m, nil
}

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }
func (m *Model) MaxContextLength() int           { return int(m.cfg.MaxPositionEmbeddings) }
func (m *Model) NumLayers() int                  { return len(m.Blocks) }

func (m *Model) NewCaches() []cache.Cache {
	g := m.cfg.GDP
	caches := make([]cache.Cache, len(m.cfg.Blocks))
	for i, spec := range m.cfg.Blocks {
		if spec.Mixer == 'M' {
			caches[i] = cache.NewRecurrentCache(g.ConvKernelSize-1, m.cfg.gdpConvDim(), g.NumVHeads, g.VHeadDim, g.QKHeadDim)
		} else {
			caches[i] = cache.NewKVCache()
		}
	}
	return caches
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Layer) (hidden, auxHidden *mlx.Array) {
	x := m.embed(b, 0)
	dims := x.Dims()
	B, L, D := int32(dims[0]), int32(dims[1]), int32(dims[2])
	S := m.cfg.numStreams()

	// Every stream starts as the token embedding.
	streams := mlx.BroadcastTo(mlx.ExpandDims(x, 2), B, L, S, D)
	for i, block := range m.Blocks {
		var c cache.Layer
		if caches != nil {
			c = caches[i]
		}
		streams = block.Forward(b, streams, c, m.cfg)
	}
	// The final hidden also conditions the MTP head.
	hidden = m.Norm.Forward(m.Readout.Forward(streams), m.cfg.NormEps)
	return hidden, hidden
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	if m.OutputQ != nil {
		if m.cfg.LogitsInFP32 {
			x = x.AsType(mlx.DTypeFloat32)
		}
		return m.OutputQ.Forward(x)
	}
	if m.Output.DType() == mlx.DTypeFloat32 {
		x = x.AsType(mlx.DTypeFloat32)
	}
	return mlx.Matmul(x, mlx.Transpose(m.Output, 1, 0))
}

func (blk *Block) Forward(b *batch.Batch, streams *mlx.Array, c cache.Layer, cfg *Config) *mlx.Array {
	// The routed experts read the block input, before the mixer writes.
	var routedIn *mlx.Array
	if blk.MoE != nil {
		routedIn = blk.MoE.ShortcutNorm.Forward(blk.MoE.ShortcutRead.Forward(streams), cfg.NormEps)
	}

	x := blk.MixerNorm.Forward(blk.MixerConn.Read.Forward(streams), cfg.NormEps)
	var update *mlx.Array
	if blk.GDP != nil {
		update = blk.GDP.Forward(b, x, c, cfg)
	} else {
		update = blk.Attention.Forward(b, x, c, cfg)
	}
	streams = blk.MixerConn.Write(streams, update)

	if blk.FFNConn == nil {
		return streams
	}
	ffnIn := blk.FFNNorm.Forward(blk.FFNConn.Read.Forward(streams), cfg.NormEps)
	if blk.Dense != nil {
		update = blk.Dense.Forward(ffnIn, cfg)
	} else {
		update = blk.MoE.Forward(routedIn, ffnIn, cfg)
	}
	return blk.FFNConn.Write(streams, update)
}

// wideRead mixes the residual streams into one activation:
// sum_s sigmoid(read_logit_s) X_s. Fields are exported so the runner keeps the
// derived arrays after loading.
type wideRead struct {
	Factors *mlx.Array // [1, S]
}

func newWideRead(logit *mlx.Array) *wideRead {
	f := mlx.Sigmoid(logit.AsType(mlx.DTypeFloat32))
	return &wideRead{Factors: mlx.Reshape(f, 1, int32(f.Dim(0)))}
}

func (r *wideRead) Forward(streams *mlx.Array) *mlx.Array {
	// [1, S] @ [B, L, S, D] -> [B, L, 1, D]
	out := mlx.Matmul(r.Factors.AsType(streams.DType()), streams)
	return mlx.Squeeze(out, 2)
}

// wideConnection is a branch's read and write ports. The write is
// Y_s = gamma_s X_s + 2 sigmoid(write_logit_s) U, with retention
// gamma_s = 1 - max_forget sigmoid(-retention_logit_s).
type wideConnection struct {
	Read      *wideRead
	WriteGain *mlx.Array // [S, 1]
	Retention *mlx.Array // [S, 1]
}

func newWideConnection(read, write, retention *mlx.Array, maxForget float32) *wideConnection {
	w := mlx.MulScalar(mlx.Sigmoid(write.AsType(mlx.DTypeFloat32)), 2)
	g := mlx.AddScalar(mlx.MulScalar(mlx.Sigmoid(mlx.Neg(retention.AsType(mlx.DTypeFloat32))), -maxForget), 1)
	return &wideConnection{
		Read:      newWideRead(read),
		WriteGain: mlx.ExpandDims(w, 1),
		Retention: mlx.ExpandDims(g, 1),
	}
}

func (c *wideConnection) Write(streams, update *mlx.Array) *mlx.Array {
	u := mlx.ExpandDims(update.AsType(mlx.DTypeFloat32), 2) // [B, L, 1, D]
	out := mlx.Add(mlx.Mul(streams.AsType(mlx.DTypeFloat32), c.Retention), mlx.Mul(u, c.WriteGain))
	return out.AsType(streams.DType())
}

// clampedReLU2 is relu(c tanh(x / c))^2, computed in FP32.
func clampedReLU2(x *mlx.Array, c float32) *mlx.Array {
	y := mlx.MulScalar(mlx.MulScalar(x.AsType(mlx.DTypeFloat32), 1/c).Tanh(), c)
	y = mlx.ReLU(y)
	return mlx.Mul(y, y).AsType(x.DType())
}

type denseFFN struct {
	W1, W2 nn.LinearLayer
}

func (f *denseFFN) Forward(x *mlx.Array, cfg *Config) *mlx.Array {
	return f.W2.Forward(clampedReLU2(f.W1.Forward(x), cfg.ClampScale))
}

// gatedDeltaProduct is the GDP linear-attention mixer.
type gatedDeltaProduct struct {
	WQ, WK, WV, WGate, WDecay, WBeta, WO nn.LinearLayer

	Conv   *nn.Conv1d
	ALog   *mlx.Array // [H] float32
	DtBias *mlx.Array // [H] float32
	ONorm  *mlx.Array // [H, Dv] float32
}

func l2Normalize(x *mlx.Array) *mlx.Array {
	sq := mlx.Sum(mlx.Mul(x, x), -1, true)
	return mlx.Div(x, mlx.AddScalar(sq, 1e-6).Sqrt())
}

func (g *gatedDeltaProduct) Forward(b *batch.Batch, x *mlx.Array, c cache.Layer, cfg *Config) *mlx.Array {
	gc := cfg.GDP
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	H, P, Dk, Dv := gc.NumVHeads, gc.NumHouseholder, gc.QKHeadDim, gc.VHeadDim
	convTail := int(gc.ConvKernelSize - 1)

	qkv := mlx.Concatenate([]*mlx.Array{g.WQ.Forward(x), g.WK.Forward(x), g.WV.Forward(x)}, -1)

	var rc cache.Recurrent
	opts := []nn.RecurrentOption{nn.WithConvSiLU()}
	if typed, ok := c.(cache.Recurrent); ok {
		rc = typed
		opts = append(opts, nn.WithRecurrentHistory(rc.Get(b, qkv.DType())))
		if splits := rc.SnapshotSplits(int(L)); len(splits) > 0 {
			opts = append(opts, nn.WithSnapshotSplits(splits))
		}
	} else {
		opts = append(opts, nn.WithRecurrentState(
			mlx.Zeros(qkv.DType(), int(B), convTail, int(cfg.gdpConvDim())),
			mlx.Zeros(mlx.DTypeFloat32, int(B), int(H), int(Dv), int(Dk))))
	}
	convOut, convStates := nn.CausalConv1D(b, qkv, g.Conv, convTail, opts...)
	convOut = convOut.AsType(mlx.DTypeFloat32)

	qDim, kDim := H*Dk, H*P*Dk
	q := mlx.SliceStartStop(convOut, []int32{0, 0, 0}, []int32{B, L, qDim})
	k := mlx.SliceStartStop(convOut, []int32{0, 0, qDim}, []int32{B, L, qDim + kDim})
	v := mlx.SliceStartStop(convOut, []int32{0, 0, qDim + kDim}, []int32{B, L, qDim + kDim + H*P*Dv})
	q = mlx.MulScalar(l2Normalize(mlx.Reshape(q, B, L, H, Dk)), float32(1/math.Sqrt(float64(Dk))))
	k = l2Normalize(mlx.Reshape(k, B, L, H, P, Dk))
	v = mlx.Reshape(v, B, L, H, P, Dv)

	beta := mlx.Reshape(mlx.Sigmoid(g.WBeta.Forward(x).AsType(mlx.DTypeFloat32)), B, L, H, P)
	a := g.WDecay.Forward(x).AsType(mlx.DTypeFloat32)
	logDecay := mlx.Mul(mlx.Neg(mlx.Exp(g.ALog)), mlx.Softplus(mlx.Add(a, g.DtBias)))
	if lb := gc.Decay.LowerBound; lb != nil {
		logDecay = mlx.Maximum(logDecay, mlx.FromValue(*lb))
	}

	o, deltaStates := nn.GatedDeltaProduct(b, q, k, v, logDecay, beta, opts...)
	if rc != nil {
		rc.Put(b, convStates, deltaStates)
	}

	// Mamba2-style gated RMSNorm per head, norm after gate.
	gate := mlx.Reshape(g.WGate.Forward(x).AsType(mlx.DTypeFloat32), B, L, H, Dv)
	u := mlx.Mul(o, mlx.SiLU(gate))
	u = mlx.Mul(mlx.RMSNormFn(u, nil, cfg.NormEps), g.ONorm)
	return g.WO.Forward(mlx.Reshape(u, B, L, H*Dv).AsType(x.DType()))
}
