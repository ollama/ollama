package server

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/types/errtypes"
)

// embedInput is one input: its text, and the media that go with it.
type embedInput struct {
	text  string
	media [][]byte
}

// embedder embeds the inputs of a request.
type embedder struct {
	runner   llm.LlamaServer
	model    *Model
	limit    int  // tokens that an input can have at most
	truncate bool // cut inputs that are too long, instead of failing
}

// newEmbedder loads the model that embeds the inputs of a request.
func (s *Server) newEmbedder(ctx context.Context, m *Model, options map[string]any, keepAlive *api.Duration, truncate bool) (*embedder, error) {
	runner, _, opts, err := s.scheduleRunnerForModel(ctx, m, nil, options, keepAlive, nil)
	if err != nil {
		return nil, err
	}
	limit := runner.ContextLength()
	if m.IsMLX() {
		limit = m.Config.ContextLen // it reports what fits in memory, but can take more
	}
	if opts.NumCtx > 0 {
		limit = min(limit, opts.NumCtx)
	}
	return &embedder{runner: runner, model: m, limit: limit, truncate: truncate}, nil
}

// embed returns the vector of each input as the model made it, and how many tokens the
// inputs have together.
func (e *embedder) embed(ctx context.Context, inputs []embedInput) (vectors [][]float32, tokens int, err error) {
	vectors = make([][]float32, len(inputs))
	counts := make([]int, len(inputs))
	var g errgroup.Group
	for i, input := range inputs {
		g.Go(func() (err error) {
			vectors[i], counts[i], err = e.embedOne(ctx, input)
			return err
		})
	}
	if err := g.Wait(); err != nil {
		return nil, 0, err
	}
	for _, n := range counts {
		tokens += n
	}
	return vectors, tokens, nil
}

// embedOne returns the vector of an input and how many tokens it has.
func (e *embedder) embedOne(ctx context.Context, input embedInput) ([]float32, int, error) {
	const message = "the input length exceeds the context length"
	tokens, err := e.runner.Tokenize(ctx, input.text)
	if err != nil {
		return nil, 0, err
	}
	limit := e.limit - e.specialTokens(tokens)
	if limit <= 0 {
		return nil, 0, errors.New("input after truncation exceeds maximum context length")
	}
	if len(tokens) > limit {
		if !e.truncate {
			return nil, 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: message}
		}
		if input.text, err = e.cut(ctx, tokens, limit); err != nil {
			return nil, 0, err
		}
	}

	for attempt := 0; ; attempt++ {
		vector, n, err := e.runner.Embedding(ctx, input.text, input.media)
		// The runner can accept more than num_ctx once it counts the media.
		if err == nil && n > e.limit {
			err = errtypes.PromptTooLongError{PromptTokens: n, ContextLength: e.limit, Message: message}
		}
		var tooLong errtypes.PromptTooLongError
		if !errors.As(err, &tooLong) || !e.truncate || attempt >= 3 {
			return vector, n, err
		}
		// The runner can take less than the limit, and media have tokens too.
		if tokens, err = e.runner.Tokenize(ctx, input.text); err != nil {
			return nil, 0, err
		}
		keep := len(tokens) - (tooLong.PromptTokens - min(tooLong.ContextLength, e.limit))
		if keep <= 0 || keep >= len(tokens) {
			return nil, 0, tooLong
		}
		if input.text, err = e.cut(ctx, tokens, keep); err != nil {
			return nil, 0, err
		}
	}
}

// cut returns the text of the first n tokens, without a character cut in half.
func (e *embedder) cut(ctx context.Context, tokens []int, n int) (string, error) {
	text, err := e.runner.Detokenize(ctx, tokens[:n])
	return strings.TrimRight(text, "\ufffd"), err
}

// specialTokens returns how many tokens the model adds to the start and end of a text.
func (e *embedder) specialTokens(tokens []int) (n int) {
	if len(tokens) == 0 {
		return 0
	}
	kv := e.model.metadata
	if tokens[0] != int(kv.Int("tokenizer.ggml.bos_token_id")) && kv.Bool("tokenizer.ggml.add_bos_token", true) {
		n++
	}
	if tokens[len(tokens)-1] != int(kv.Int("tokenizer.ggml.eos_token_id")) && kv.Bool("tokenizer.ggml.add_eos_token", true) {
		n++
	}
	return n
}

// resize normalizes a vector, and shortens it to the given dimensions unless they are 0.
func (e *embedder) resize(vector []float32, dimensions int) ([]float32, error) {
	// TODO: this first normalization should be done by the model
	vector, err := normalize(vector)
	if err != nil || dimensions <= 0 {
		return vector, err
	}
	if dimensions > len(vector) {
		return nil, fmt.Errorf("dimensions %d exceeds embedding length %d", dimensions, len(vector))
	}
	// If the runner declares a trained matryoshka set, restrict to it.
	if ed, ok := e.runner.(interface{ EmbeddingDimensions() []int }); ok {
		if valid := ed.EmbeddingDimensions(); len(valid) > 0 && !slices.Contains(valid, dimensions) {
			return nil, api.StatusError{
				StatusCode:   http.StatusBadRequest,
				ErrorMessage: fmt.Sprintf("dimensions %d not supported by this model; valid values are %v", dimensions, valid),
			}
		}
	}
	if dimensions < len(vector) {
		return normalize(vector[:dimensions])
	}
	return vector, nil
}

func normalize(vec []float32) ([]float32, error) {
	var sum float32
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, errors.New("embedding contains NaN or Inf values")
		}
		sum += v * v
	}

	norm := float32(1.0 / max(math.Sqrt(float64(sum)), 1e-12))
	for i := range vec {
		vec[i] *= norm
	}
	return vec, nil
}
