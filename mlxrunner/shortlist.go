package mlxrunner

// A target whose head can compute only each row's top k logits exactly, and
// the gate that allows it.

import (
	"github.com/ollama/ollama/mlx"
)

type shortListHead interface {
	// UnembedTopK is Unembed with every logit outside each row's k largest
	// set to -inf, or nil where the head cannot serve this forward.
	UnembedTopK(hidden *mlx.Array, k int) *mlx.Array
}

// shortListUnembed is Unembed with the short-list head enabled when every slot
// in seqIDs samples only from its k largest logits and no grammar masks them.
func (r *Runner) shortListUnembed(hidden *mlx.Array, constrained bool, seqIDs ...int) *mlx.Array {
	if m, ok := r.Model.(shortListHead); ok && !constrained && r.Sampler != nil {
		if k := r.Sampler.ShortListK(seqIDs...); k > 0 {
			if logits := m.UnembedTopK(hidden, k); logits != nil {
				return logits
			}
		}
	}
	return r.Model.Unembed(hidden)
}
