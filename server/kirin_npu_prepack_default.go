//go:build !harmonyos

package server

import (
	"context"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
)

func prepareKirinNPUCacheForLayers(_ context.Context, _ []manifest.Layer, _ func(api.ProgressResponse)) {}

func prepareKirinNPUCacheForModelLayers(_ context.Context, _ []*modelLayer, _ func(api.ProgressResponse)) {}

func removeKirinNPUCacheForBlobs(_ ...string) {}

func pruneKirinNPUCache() {}

func mergeKirinNPUModelRecommendations(recs []api.ModelRecommendation) []api.ModelRecommendation {
	return recs
}

func isKirinNPUCacheReadyForGGUF(_ string) bool {
	return false
}

func kirinNPUResolveParallel(_ string, _ string, _ int, _ int) (int, bool) {
	return 0, false
}
