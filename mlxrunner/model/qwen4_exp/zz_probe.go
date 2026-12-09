package qwen4_exp

import (
	"log/slog"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Local probes (not for upstream).
var probeNoDispatch = os.Getenv("QWEN_NODISPATCH") != ""

var (
	probeQMVRows, _ = strconv.Atoi(os.Getenv("QMV_ROWS"))
	probeQMVSG, _   = strconv.Atoi(os.Getenv("QMV_SG"))
	probeQMVVPL, _  = strconv.Atoi(os.Getenv("QMV_VPL"))
)

type requantSpec struct {
	mode     string
	bits, gs int
	ok       bool
}

func parseRequant(v string) requantSpec {
	f := strings.Split(v, ":")
	if len(f) != 3 {
		return requantSpec{}
	}
	b, _ := strconv.Atoi(f[1])
	g, _ := strconv.Atoi(f[2])
	return requantSpec{f[0], b, g, true}
}

// requant re-quantizes a projection to spec at load time.
func requant(l nn.LinearLayer, spec requantSpec, fromBF16 bool) nn.LinearLayer {
	if !spec.ok || l == nil {
		return l
	}
	var w, bias *mlx.Array
	switch q := l.(type) {
	case *nn.QuantizedLinear:
		if fromBF16 || q.Mode != "mxfp8" {
			return l
		}
		w = mlx.Dequantize(q.Weight, q.Scales, q.QBiases, q.GroupSize, q.Bits, q.Mode, q.GlobalScale).AsType(mlx.DTypeBFloat16)
		bias = q.Bias
	case *nn.Linear:
		if !fromBF16 {
			return l
		}
		w, bias = q.Weight, q.Bias
	default:
		return l
	}
	return nn.NewQuantizedLinear(w, bias, spec.gs, spec.bits, spec.mode)
}

func (m *Model) probeRequant() {
	dense := parseRequant(os.Getenv("QWEN_REQ_DENSE"))
	head := parseRequant(os.Getenv("QWEN_REQ_HEAD"))
	attn := parseRequant(os.Getenv("QWEN_REQ_ATTN"))
	if !dense.ok && !head.ok && !attn.ok {
		return
	}
	slog.Info("qwen4 probe requant", "dense", os.Getenv("QWEN_REQ_DENSE"), "head", os.Getenv("QWEN_REQ_HEAD"), "attn", os.Getenv("QWEN_REQ_ATTN"))
	hc := func(h *hyperConnection) {
		if h == nil {
			return
		}
		h.PackedInput = requant(h.PackedInput, dense, false)
		h.InputMixDown = requant(h.InputMixDown, dense, false)
		h.InputMixUp = requant(h.InputMixUp, dense, false)
		h.BlockInject = requant(h.BlockInject, dense, false)
	}
	for _, l := range m.Layers {
		hc(l.AttentionConnection)
		hc(l.MLPConnection)
		if a := l.Linear; a != nil {
			a.QKV = requant(a.QKV, dense, false)
			a.Z = requant(a.Z, dense, false)
			a.Out = requant(a.Out, dense, false)
		}
		if a := l.Attention; a != nil {
			a.QProj = requant(a.QProj, attn, true)
			a.KProj = requant(a.KProj, attn, true)
			a.VProj = requant(a.VProj, attn, true)
			a.OProj = requant(requant(a.OProj, attn, true), dense, false)
		}
		s := l.MoE.Shared
		s.GateProj = requant(s.GateProj, dense, false)
		s.UpProj = requant(s.UpProj, dense, false)
		s.DownProj = requant(s.DownProj, dense, false)
	}
	hc(m.OutputMixer)
	m.LMHead = requant(m.LMHead, head, false)
	mlx.ClearCache()
}

func probeMXRows(d int) int {
	if v, err := strconv.Atoi(os.Getenv("QMV_MAXROWS")); err == nil {
		return v
	}
	return d
}

var probeAblate = os.Getenv("QWEN_ABL")

func ablate(part string) bool { return probeAblate != "" && strings.Contains(probeAblate, part) }

func probeGDNNSG(d int) int {
	if v, err := strconv.Atoi(os.Getenv("QWEN_GDNNSG")); err == nil && v > 0 {
		return v
	}
	return d
}

var (
	headCheckOn            = os.Getenv("QWEN_HEADCHECK") != ""
	headCheckN, headMisses int
	headGapMax             float32
	headGaps               []float32
)

// headCheck compares the two-stage head with the full head (probe only).
func (m *Model) headCheck(hidden, scores, got *mlx.Array) {
	full := m.LMHead.Forward(hidden)
	V := full.Dim(full.NumDims() - 1)
	f := full.Reshape(-1, V).AsType(mlx.DTypeFloat32)
	s := scores.Reshape(-1, V).AsType(mlx.DTypeFloat32)
	g := got.Reshape(-1, V).AsType(mlx.DTypeFloat32)
	ex := f.Argmax(-1, false).AsType(mlx.DTypeInt32)
	gx := g.Argmax(-1, false).AsType(mlx.DTypeInt32)
	smax := s.MaxAxis(-1, false)
	sAtEx := mlx.TakeAlongAxis(s, ex.Reshape(-1, 1), -1).Reshape(-1)
	gap := smax.Subtract(sAtEx)
	mlx.Eval(ex, gx, gap)
	e, gg, gp := ex.Ints(), gx.Ints(), gap.Floats()
	for i := range e {
		headCheckN++
		if e[i] != gg[i] {
			headMisses++
		}
		headGapMax = max(headGapMax, gp[i])
		headGaps = append(headGaps, gp[i])
	}
	if headCheckN%500 < len(e) {
		sorted := append([]float32(nil), headGaps...)
		slices.Sort(sorted)
		slog.Info("headcheck", "rows", headCheckN, "argmax_misses", headMisses, "gap_max", headGapMax,
			"gap_p99", sorted[len(sorted)*99/100], "gap_p999", sorted[len(sorted)*999/1000])
	}
}
