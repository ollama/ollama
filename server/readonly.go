package server

import (
	"net/http"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/envconfig"
)

func requireWritable(c *gin.Context) {
	if envconfig.ReadOnly() {
		c.AbortWithStatusJSON(http.StatusForbidden, gin.H{"error": "server is running in read-only mode"})
	}
}
