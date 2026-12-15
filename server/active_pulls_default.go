//go:build !harmonyos

package server

import (
	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

func harmonyTrackPull(_ string, fn func(api.ProgressResponse)) (func(api.ProgressResponse), func(error)) {
	return fn, func(error) {}
}

func registerHarmonyPullRoutes(_ *gin.Engine) {}
