// Package errtypes contains custom error types
package errtypes

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	UnknownOllamaKeyErrMsg = "unknown ollama key"
	InvalidModelNameErrMsg = "invalid model name"
)

// PromptTooLongError keeps the runner's counts alongside its native error message.
type PromptTooLongError struct {
	PromptTokens  int    `json:"n_prompt_tokens"`
	ContextLength int    `json:"n_ctx"`
	Message       string `json:"message"`
}

func (e PromptTooLongError) Error() string { return e.Message }

func (e PromptTooLongError) Valid() bool {
	return e.ContextLength > 0 && e.PromptTokens >= e.ContextLength
}

func (e PromptTooLongError) Unwrap() error {
	return api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: e.Error()}
}

// TODO: This should have a structured response from the API
type UnknownOllamaKey struct {
	Key string
}

func (e *UnknownOllamaKey) Error() string {
	return fmt.Sprintf("unauthorized: %s %q", UnknownOllamaKeyErrMsg, strings.TrimSpace(e.Key))
}
