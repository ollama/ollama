package inkling2

// A two-stage vocabulary head: a 4-bit copy of the head scores every token,
// then only the tokens within a margin of each row's 4-bit top k get the
// exact BF16 product, in shortMatmulSoftcap's arithmetic; every other logit
// is -inf. Only top-k sampling may consume them, so the runner's short-list
// gate decides when they apply: UnembedTopK below, called only from paths
// that sample the top k alone.

import (
	"github.com/ollama/ollama/mlx"
)

// head2Margin is how many 4-bit logit scores below each row's 4-bit k-th
// score the exact rescore reaches.
const head2Margin = 4

// twoStageHeadRows bounds the rows the two-stage head serves: batchedRequests
// requests' blocks of shortTargetRows positions. Larger forwards take the BF16
// head, which reads its whole weight once per 8 rows.
const twoStageHeadRows = batchedRequests * shortTargetRows

// head4PlanScores returns 4-bit scores [rows, vocab]: the scalar kernel for
// few rows, MLX's tiled quantized GEMM over rows padded to a multiple of 16
// for more. From 32 rows MLX's M5 route rounds the activations to 8 bits per
// group, which adds a few percent to the 4-bit error, far inside head2Margin.
func head4PlanScores(head *draftProjection, flat *mlx.Array) *mlx.Array {
	rows, width := flat.Dim(0), flat.Dim(1)
	switch headPlan(rows, mlx.KernelArchitecture()) {
	case "scalar":
		return head4Scores(flat, head.Weight, head.Scales, head.Biases, draftGroupSize)
	case "lane":
		return head4LaneScores(flat, head.Weight, head.Scales, head.Biases)
	case "gemm":
	default:
		return nil
	}
	x := flat.AsType(mlx.DTypeBFloat16)
	if padded := (rows + 15) / 16 * 16; rows < padded {
		x = mlx.Concatenate([]*mlx.Array{x, mlx.Zeros(mlx.DTypeBFloat16, padded-rows, width)}, 0)
	}
	scores := mlx.QuantizedMatmul(x, head.Weight, head.Scales, head.Biases, true, draftGroupSize, head.bits, "affine", nil)
	return scores.Slice(mlx.Slice(0, rows), mlx.Slice())
}

// twoStageHead gives rows of hidden the two-stage head: 4-bit scores for
// every token, BF16 rescoring within the margin of each row's 4-bit k-th
// score, -inf elsewhere, with the rescore softcapped at cap (0 for none).
// Like Unembed's BF16 head, whose arithmetic the rescore repeats, it serves
// blocks of at most shortTargetRows positions.
func (m *targetModel) twoStageHead(hidden *mlx.Array, k int, cap float32) *mlx.Array {
	if m.headLoRA != nil || m.ShortOutput == nil || m.Head4 == nil || hidden.NumDims() != 3 || k < 1 || k > 64 ||
		hidden.Dim(1) > shortTargetRows || hidden.Dim(0)*hidden.Dim(1) > twoStageHeadRows {
		return nil
	}
	rows, tokens, width := hidden.Dim(0), hidden.Dim(1), hidden.Dim(2)
	flat := hidden.Reshape(rows*tokens, width)
	scores := head4PlanScores(m.Head4, flat)
	if scores == nil {
		return nil
	}
	values, _ := topKValues(scores, k)
	kth := values.Slice(mlx.Slice(), mlx.Slice(k-1, k)).Reshape(rows * tokens)
	threshold := mlx.AddScalar(kth, float32(-head2Margin))
	logits := headRescore(scores, threshold, flat, m.ShortOutput.Weight, cap)
	if logits == nil {
		return nil
	}
	return logits.Reshape(rows, tokens, logits.Dim(1))
}

func (m *targetModel) twoStageLogits(hidden *mlx.Array, k int) *mlx.Array {
	return m.twoStageHead(hidden, k, m.config.LogitCap)
}

// UnembedTopK implements the runner's short-list gate: Unembed with every
// logit outside each row's k largest set to -inf, or nil where the
// two-stage head cannot serve this forward.
func (m *targetModel) UnembedTopK(hidden *mlx.Array, k int) *mlx.Array {
	return m.twoStageLogits(hidden, k)
}

// draftHead2 gives DFlash draft rows the two-stage head, with the attached
// drafter's selector top-k (SetDraftSelectorTopK). Drafts only propose;
// verification keeps the exact head.
func (m *targetModel) draftHead2(hidden *mlx.Array) *mlx.Array {
	return m.twoStageHead(hidden, m.draftSelectorK, 0)
}
