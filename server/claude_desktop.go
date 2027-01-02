package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/anthropic"
)

// claudeDesktopMiddleware swaps a name of Claude's for the model it stands for. Claude
// Desktop takes no other names, so ollama launch claude-desktop has it send both.
func claudeDesktopMiddleware(c *gin.Context) {
	var models map[string]string
	if json.Unmarshal([]byte(c.GetHeader("X-Ollama-Models")), &models) != nil {
		return
	}
	c.Request.Header.Del("X-Ollama-Models") // not for ollama.com
	body, err := readRequestBody(c.Request)
	if err != nil {
		return
	}
	name, _ := extractModelField(body)
	if model := models[name]; model != "" {
		body, _ = replaceJSONModelField(body, model)
		c.Request.Body = io.NopCloser(bytes.NewReader(body))
	}
}

// claudeDesktopCountTokens estimates how many tokens a message from Claude Desktop has.
// Others aren't told, as they'd take it for an exact count.
func claudeDesktopCountTokens(c *gin.Context) {
	var req anthropic.CountTokensRequest
	if c.GetHeader("X-Ollama-Models") == "" {
		http.NotFound(c.Writer, c.Request)
	} else if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, anthropic.NewError(http.StatusBadRequest, err.Error()))
	} else {
		c.JSON(http.StatusOK, anthropic.CountTokensResponse{InputTokens: anthropic.EstimateCountTokens(req)})
	}
}
