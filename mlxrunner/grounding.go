package mlxrunner

import (
	"errors"
	"unicode/utf8"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/sample"
)

// groundingDecoder keeps the ordinary one-token-ahead emission boundary. Its
// pending successor has not been forwarded or resolved when drain returns it.
type groundingDecoder struct {
	*pipelinedDecoder
	grounding                model.GroundingState
	seed, forwarded, drained bool
}

func newGroundingDecoder(r *Runner, slotID int, spec *speculationSession, caches []cache.Cache, seed *mlx.Array, position int, layout []any, grounding model.GroundingState) *groundingDecoder {
	d := &groundingDecoder{
		pipelinedDecoder: &pipelinedDecoder{
			r: r, slotID: slotID, spec: spec, caches: caches, position: position, layout: layout,
			pending: sample.Result{Token: seed}, scope: mlx.NewScope(),
		},
		grounding: grounding, seed: true,
	}
	d.scope.Attach(seed)
	_, d.err = d.advance()
	return d
}

func (d *groundingDecoder) advance() (sample.Result, error) {
	previous := d.pending
	var resolveErr error
	logits := mlx.ScopedArrays(func() []*mlx.Array {
		token := previous.Token.ExpandDims(-1)
		b := &batch.Batch{InputIDs: token, SeqOffsets: []int32{int32(d.position)}, SeqQueryLens: []int32{1}, Layout: d.layout}
		hidden, aux := d.grounding.Forward(b, cache.Layers(d.caches))
		position := d.position
		d.position++
		d.forwarded = true
		d.spec.committed(token, aux, position, nil)
		logits, err := d.grounding.Logits(previous.Token.Int(), hidden)
		resolveErr = err
		return []*mlx.Array{logits}
	})[0]
	if resolveErr != nil {
		return sample.Result{}, resolveErr
	}
	d.pending = d.sample(logits)
	d.scope.Detach(previous.Arrays()...)
	d.seed, d.forwarded = false, false
	return previous, nil
}

func (d *groundingDecoder) next(int) ([]sample.Result, error) {
	if d.err != nil {
		return nil, d.err
	}
	previous, err := d.advance()
	if err != nil {
		d.err = err
		return nil, err
	}
	return []sample.Result{previous}, nil
}

func (d *groundingDecoder) drain() ([]sample.Result, int, error) {
	if d.drained || d.seed {
		return nil, d.position, d.err
	}
	d.drained = true
	d.scope.Detach(d.pending.Arrays()...)
	return []sample.Result{d.pending}, d.position, d.err
}

func (d *groundingDecoder) close() {
	if !d.forwarded {
		d.spec.settle(d.pending.Token)
	}
	d.scope.Close()
}

func (d *groundingDecoder) discard() { d.scope.Close() }

// documentResponses leaves room for sixfold JSON escaping and the envelope
// in the runner client's default scanner buffer.
func documentResponses(content string, final CompletionResponse) ([]CompletionResponse, error) {
	if !utf8.ValidString(content) {
		return nil, errors.New("molmo3: document contains invalid UTF-8")
	}
	const chunkSize = 8 << 10
	var responses []CompletionResponse
	for len(content) > chunkSize {
		n := chunkSize
		for !utf8.RuneStart(content[n]) {
			n--
		}
		responses = append(responses, CompletionResponse{Content: content[:n]})
		content = content[n:]
	}
	final.Content = content
	return append(responses, final), nil
}
