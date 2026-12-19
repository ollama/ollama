package server

import (
	"net/http"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/envconfig"
)

// readOnlyMiddleware rejects requests that would modify server state when
// OLLAMA_READ_ONLY is set. Inference and model listing stay available.
func readOnlyMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		if envconfig.ReadOnly() {
			c.AbortWithStatusJSON(http.StatusForbidden, gin.H{"error": "server is running in read-only mode"})
		}
	}
}
