package nemochonk

import (
	"fmt"
	"log/slog"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// loader resolves checkpoint tensors by their Mistral names.
type loader struct {
	tensors map[string]*mlx.Array
	linears model.LinearFactory
	quant   quantization
	cfg     *Config
	err     error
}

func (l *loader) tensor(name string) *mlx.Array {
	t := l.tensors[name]
	if t == nil && l.err == nil {
		l.err = fmt.Errorf("missing tensor %s", name)
	}
	return t
}

func (l *loader) linear(path string) nn.LinearLayer {
	lin := l.linears.Make(path)
	if lin == nil && l.err == nil {
		l.err = fmt.Errorf("missing tensor %s.weight", path)
	}
	return lin
}

func (l *loader) f32(name string) *mlx.Array {
	t := l.tensor(name)
	if t == nil {
		return nil
	}
	return t.AsType(mlx.DTypeFloat32)
}

func (l *loader) rmsNorm(name string) *nn.RMSNorm {
	return nn.NewRMSNorm(l.tensor(name), l.cfg.NormEps)
}

func (l *loader) layerNorm(prefix string, eps float32) *nn.LayerNorm {
	return &nn.LayerNorm{Weight: l.f32(prefix + ".weight"), Bias: l.f32(prefix + ".bias"), Eps: eps}
}

func (l *loader) connection(prefix string) *wideConnection {
	read, write, retention := l.tensor(prefix+".reader.read_logit"), l.tensor(prefix+".writer.write_logit"), l.tensor(prefix+".writer.discount.retention_logit")
	if l.err != nil {
		return nil
	}
	return newWideConnection(read, write, retention, l.cfg.Residual.WideResidual.Retention.MaxForget)
}

func (l *loader) experts(name string) *expertBank {
	w := l.tensor(name + ".weight")
	if w == nil {
		return nil
	}
	scales := l.tensors[name+".weight_scale"]
	if scales == nil {
		return &expertBank{Weight: w}
	}
	q := l.quant
	groupSize, bits, mode := model.ResolveLinearQuantParams(q.groupSize, q.bits, q.mode, q.tensors, name+".weight", w, scales)
	return &expertBank{Weight: w, Scales: scales, GroupSize: groupSize, Bits: bits, Mode: mode}
}

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	q := m.quant
	l := &loader{tensors: tensors, linears: model.NewLinearFactory(tensors, q.groupSize, q.bits, q.mode, q.tensors), quant: q, cfg: m.cfg}
	cfg := m.cfg

	m.Embed = model.MakeEmbeddingLayer(tensors, "tok_embeddings", q.groupSize, q.bits, q.mode, q.tensors)
	if m.Embed == nil {
		return fmt.Errorf("missing tensor tok_embeddings.weight")
	}
	m.Norm = l.rmsNorm("norm.weight")
	if readout := l.tensor("wide_residual_readout.read_logit"); readout != nil {
		m.Readout = newWideRead(readout)
	}
	outputName := "output.weight"
	if cfg.TiedEmbeddings {
		outputName = "tok_embeddings.weight"
	}
	if tensors[outputName+"_scale"] != nil {
		m.OutputQ = l.linear(strings.TrimSuffix(outputName, ".weight"))
	} else if m.Output = l.tensor(outputName); m.Output != nil && cfg.LogitsInFP32 {
		m.Output = m.Output.AsType(mlx.DTypeFloat32)
	}

	if l.tensors["mtp_linear.weight"] != nil {
		if err := cfg.mtpSupported(); err != nil {
			slog.Warn("NemoChonk MTP head not loaded; decoding without a draft", "error", err)
		} else {
			m.MTP = l.mtpHead()
		}
	}

	if l.tensors["vision_encoder.patch_conv.weight"] != nil {
		if cfg.Vision == nil {
			return fmt.Errorf("nemochonk: vision tensors without a vision_encoder config")
		}
		if err := cfg.Vision.validate(cfg.VocabSize); err != nil {
			return err
		}
		m.Vision = l.vision(cfg.Vision)
	}

	m.Blocks = make([]*Block, len(cfg.Blocks))
	for i, spec := range cfg.Blocks {
		m.Blocks[i] = l.block(spec)
		if l.err != nil {
			return fmt.Errorf("block %d: %w", i, l.err)
		}
	}
	return l.err
}

func (l *loader) mtpHead() *mtpHead {
	const p = "mtp_layers.0"
	return &mtpHead{
		NormE:     l.rmsNorm("mtp_norm_e.weight"),
		NormH:     l.rmsNorm("mtp_norm_h.weight"),
		Input:     l.linear("mtp_linear"),
		Norm:      l.rmsNorm("mtp_norm.weight"),
		AttnNorm:  l.rmsNorm(p + ".attention_norm.weight"),
		Attention: l.attention(p),
		FFNNorm:   l.rmsNorm(p + ".ffn_norm.weight"),
		MoE:       l.moe(p, l.cfg.MTP.ShortcutMoE),
	}
}

func (l *loader) attention(prefix string) *sparseMQA {
	a := &sparseMQA{
		WQ: l.linear(prefix + ".attention.wq"),
		WK: l.linear(prefix + ".attention.wk"),
		WV: l.linear(prefix + ".attention.wv"),
		WO: l.linear(prefix + ".attention.wo"),
	}
	if l.cfg.dsaTopK() > 0 {
		idx := prefix + ".attention.indexer"
		a.IndexQNorm = l.layerNorm(idx+".q_input_norm", l.cfg.DSA.NormEps)
		a.IndexWQ = l.linear(idx + ".wq_b")
		a.IndexWK = l.linear(idx + ".wk")
		a.IndexKNorm = l.layerNorm(idx+".k_norm", l.cfg.DSA.NormEps)
		a.IndexWeights = l.linear(idx + ".weights_proj")
	}
	return a
}

func (l *loader) moe(prefix string, shortcut bool) *shortcutMoE {
	m := &shortcutMoE{
		Router:     l.f32(prefix + ".gate.weight"),
		RouterBias: l.f32(prefix + ".router_biases"),
		LatentDown: l.linear(prefix + ".routed_expert_down_proj"),
		LatentNorm: l.rmsNorm(prefix + ".routed_expert_norm.weight"),
		LatentUp:   l.linear(prefix + ".routed_expert_up_proj"),
		W1:         l.experts(prefix + ".experts.w1"),
		W2:         l.experts(prefix + ".experts.w2"),
		SharedW1:   l.linear(prefix + ".shared_experts.w1"),
		SharedW2:   l.linear(prefix + ".shared_experts.w2"),
	}
	if shortcut {
		m.ShortcutNorm = l.rmsNorm(prefix + ".shortcut_moe_pre_norm.weight")
	}
	return m
}

func (l *loader) block(spec BlockSpec) *Block {
	cfg := l.cfg
	mixer := fmt.Sprintf("layers.%d", spec.MixerIdx)
	blk := &Block{
		MixerNorm: l.rmsNorm(mixer + ".attention_norm.weight"),
		MixerConn: l.connection(mixer + ".attention_connection"),
	}
	if spec.Mixer == 'M' {
		g := cfg.GDP
		convs := []*mlx.Array{
			l.tensor(mixer + ".attention.q_conv1d.weight"),
			l.tensor(mixer + ".attention.k_conv1d.weight"),
			l.tensor(mixer + ".attention.v_conv1d.weight"),
		}
		if l.err != nil {
			return blk
		}
		conv := mlx.Concatenate(convs, 0)
		convDim := cfg.gdpConvDim()
		blk.GDP = &gatedDeltaProduct{
			WQ:     l.linear(mixer + ".attention.wq"),
			WK:     l.linear(mixer + ".attention.wk"),
			WV:     l.linear(mixer + ".attention.wv"),
			WGate:  l.linear(mixer + ".attention.wo_gate"),
			WDecay: l.linear(mixer + ".attention.w_decay"),
			WBeta:  l.linear(mixer + ".attention.w_beta"),
			WO:     l.linear(mixer + ".attention.wo"),
			Conv:   nn.NewConv1d(mlx.Reshape(conv, convDim, g.ConvKernelSize, 1), nil, 1, 0, 1, convDim),
			ALog:   l.f32(mixer + ".attention.decay.A_log"),
			DtBias: l.f32(mixer + ".attention.decay.dt_bias"),
		}
		if norm := l.f32(mixer + ".attention.o_norm.weight"); norm != nil {
			blk.GDP.ONorm = mlx.Reshape(norm, g.NumVHeads, g.VHeadDim)
		}
	} else {
		blk.Attention = l.attention(mixer)
	}

	if spec.FFN == 0 {
		return blk
	}
	// Megatron layer naming files a block's MoE under its mixer's sublayer,
	// while a dense feed-forward keeps its own.
	ffn := fmt.Sprintf("layers.%d", spec.FFNIdx)
	if l.tensors[mixer+".ffn_norm.weight"] != nil {
		ffn = mixer
	}
	blk.FFNNorm = l.rmsNorm(ffn + ".ffn_norm.weight")
	blk.FFNConn = l.connection(ffn + ".ffn_connection")
	if spec.FFN == '-' {
		blk.Dense = &denseFFN{W1: l.linear(ffn + ".ffn.ffn.w1"), W2: l.linear(ffn + ".ffn.ffn.w2")}
		return blk
	}
	moe := l.moe(ffn, true)
	if read := l.tensor(ffn + ".shortcut_moe_reader.read_logit"); read != nil {
		moe.ShortcutRead = newWideRead(read)
	}
	blk.MoE = moe
	return blk
}
