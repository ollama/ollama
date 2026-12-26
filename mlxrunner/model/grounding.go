package model

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
)

// GroundingModel creates request-owned state for grounding document output.
// NewGrounding runs on the MLX worker and returns nil on failure.
type GroundingModel interface {
	NewGrounding(tokens []int32, items []*PreparedItem) (GroundingState, error)
}

// GroundingState owns one request's selections and retained media features.
// All methods run on the MLX worker. Image requests use fresh prefill and
// single-row decoding; their selection-dependent generated KV is not reused.
type GroundingState interface {
	// EncodeMedia returns features borrowed by the runner and owned by this state.
	EncodeMedia(item *PreparedItem, data *mlx.Array) *mlx.Array

	// CapturePrefill retains the prompt features needed for later selections.
	CapturePrefill(b *batch.Batch, hidden *mlx.Array) error

	// Forward applies selection feedback before the model's forward pass.
	Forward(b *batch.Batch, caches []cache.Layer) (hidden, auxHidden *mlx.Array)

	// Logits resolves the forwarded token and returns logits for its successor.
	Logits(token int32, hidden *mlx.Array) (*mlx.Array, error)

	// Document serializes the emitted tokens and selections after generation.
	Document(ids []int32, truncated bool) (string, error)

	// Close releases retained state after completion, cancellation, or failure.
	Close()
}
