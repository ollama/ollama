package graph

import "github.com/ollama/ollama/mlxrunner/cache"

func requestCaches(layers []cache.Layer) []cache.Cache {
	if layers == nil {
		return nil
	}
	owners := make([]cache.Cache, len(layers))
	for i, layer := range layers {
		owner, ok := layer.(cache.Cache)
		if !ok {
			panic("graph requires single-request cache layers")
		}
		owners[i] = owner
	}
	return owners
}
