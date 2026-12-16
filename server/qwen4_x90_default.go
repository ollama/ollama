//go:build !harmonyos

package server

import (
	"context"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func isQwen4X90TextModel(*Model) bool { return false }

func pullQwen4X90(context.Context, model.Name, string, map[string]struct{}, func(api.ProgressResponse)) (bool, error) {
	return false, nil
}
