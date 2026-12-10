package server

import (
	"context"

	"github.com/ollama/ollama/api"
)

type modelCaches struct {
	recommendations *modelRecommendationsCache
	show            *modelShowCache
}

func newModelCaches(getShowModelInfo func(api.ShowRequest) (*api.ShowResponse, error)) *modelCaches {
	show := newModelShowCache()
	show.getModelInfo = getShowModelInfo
	return &modelCaches{
		recommendations: newModelRecommendationsCache(),
		show:            show,
	}
}

func (c *modelCaches) Start(ctx context.Context) {
	if c == nil {
		return
	}
	if c.recommendations != nil {
		c.recommendations.Start(ctx)
	}
	if c.show != nil {
		c.show.Start(ctx)
	}
}
