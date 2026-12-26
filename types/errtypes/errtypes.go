// Package errtypes contains custom error types
package errtypes

import (
	"net/http"

	"github.com/ollama/ollama/api"
)

const (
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
