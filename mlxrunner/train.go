package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/model/qwen3_5"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// TrainingExample pairs a rendered student prompt with a plain-text answer.
type TrainingExample struct {
	Prompt   string
	Response string
}

// Trainer owns the MLX thread for one local training run.
type Trainer struct {
	worker *mlxthread.Thread
	base   *manifest.Manifest
}

// NewTrainer checks the student and device before spending any teacher calls.
func NewTrainer(base *manifest.Manifest) (*Trainer, error) {
	var cfg struct {
		Architectures []string `json:"architectures"`
	}
	if err := base.ReadConfigJSON("config.json", &cfg); err != nil {
		return nil, err
	}
	if len(cfg.Architectures) == 0 {
		return nil, errors.New("missing student architecture")
	}
	switch cfg.Architectures[0] {
	case "Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration", "Inkling2LoopForConditionalGeneration":
	default:
		return nil, errors.New("training requires dense Qwen3.5 or Inkling 2 Mini")
	}
	worker, err := mlxthread.Start("mlx-train", func() error {
		if err := initMLX(); err != nil {
			return err
		}
		if !mlx.GPUIsAvailable() {
			return errors.New("training requires a GPU accessible to MLX")
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return &Trainer{worker: worker, base: base}, nil
}

func (t *Trainer) Close() error {
	return t.worker.Stop(context.Background(), func() {
		mlx.ClearStreams()
		mlx.ClearCache()
	})
}

// Train fits a low-rank update to a single projection. Only the
// merged tensor is written. The caller can publish a new manifest referencing
// it and sharing every other weight with the frozen student.
func (t *Trainer) Train(ctx context.Context, examples []TrainingExample, epochs int, progress io.Writer) (manifest.Layer, error) {
	return mlxthread.Call(ctx, t.worker, func() (layer manifest.Layer, err error) {
		// MLX raises graph construction and evaluation errors as panics.
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("MLX training failed: %v", r)
			}
		}()
		mlx.Scoped(func() {
			layer, err = train(ctx, t.base, examples, epochs, progress)
		})
		return layer, err
	})
}

func train(ctx context.Context, base *manifest.Manifest, examples []TrainingExample, epochs int, progress io.Writer) (manifest.Layer, error) {
	if len(examples) < 2 || epochs < 1 {
		return manifest.Layer{}, errors.New("training requires at least two examples and one epoch")
	}
	root, err := model.OpenManifest(base)
	if err != nil {
		return manifest.Layer{}, err
	}
	student, err := model.New(root)
	if err != nil {
		return manifest.Layer{}, err
	}
	tok := student.Tokenizer()
	endToken := "<|im_end|>"
	if _, ok := student.(trainingHead); ok {
		endToken = "<|end_message|>"
	}
	end, ok := tok.GetSpecialToken(endToken)
	if !ok || (endToken == "<|im_end|>" && !tok.IsEOS(end)) {
		return manifest.Layer{}, fmt.Errorf("missing end-of-turn token %q", endToken)
	}
	rows := make([]trainingRow, len(examples))
	for i, example := range examples {
		if err := ctx.Err(); err != nil {
			return manifest.Layer{}, err
		}
		prompt := tok.Encode(example.Prompt, tok.AddBOS())
		answer := tok.EncodeLiteral(example.Response)
		// Bound the full-context forward and the [answer length, vocabulary]
		// logits and gradients. Never silently truncate a training target.
		if len(prompt) == 0 || len(answer) == 0 || len(answer) > 256 || len(prompt)+len(answer) > min(student.MaxContextLength(), 2048) {
			return manifest.Layer{}, fmt.Errorf("example %d: expected non-empty text, at most 256 response tokens and 2048 total tokens", i+1)
		}
		rows[i] = trainingRow{input: append(prompt, answer...), target: append(answer, end)}
	}
	tensors, err := loadTensorsFromManifest(root, nil)
	if err != nil {
		return manifest.Layer{}, err
	}
	if err := student.LoadWeights(tensors); err != nil {
		return manifest.Layer{}, err
	}
	mlx.Eval(mlx.Collect(student)...)
	proj, err := studentProjection(student, base, tensors)
	if err != nil {
		return manifest.Layer{}, err
	}

	rng := rand.New(rand.NewPCG(1, 2))
	shuffle := func(rows []trainingRow) {
		rng.Shuffle(len(rows), func(i, j int) { rows[i], rows[j] = rows[j], rows[i] })
	}
	shuffle(rows)
	n := max(1, len(rows)/5)
	heldOut, training := rows[:n], rows[n:]
	fmt.Fprintf(progress, "training on %d examples, holding out %d\n", len(training), n)
	if err := evaluate(ctx, proj.model, heldOut, "base", progress); err != nil {
		return manifest.Layer{}, err
	}

	original := *proj.layer
	opt := proj.optimizer(rng, training)
	defer opt.scope.Close()
	for epoch := range epochs {
		shuffle(training)
		var total float64
		for _, row := range training {
			if err := ctx.Err(); err != nil {
				return manifest.Layer{}, err
			}
			loss := opt.step(func(params ...*mlx.Array) *mlx.Array {
				*proj.layer = &loraLinear{original, params[0], params[1], opt.rows}
				defer func() { *proj.layer = original }()
				return row.loss(row.logits(proj.model))
			})
			if math.IsNaN(loss) || math.IsInf(loss, 0) {
				return manifest.Layer{}, errors.New("non-finite training loss")
			}
			total += loss
		}
		fmt.Fprintf(progress, "epoch %d/%d    loss %.4f\n", epoch+1, epochs, total/float64(len(training)))
	}

	// Evaluate exactly the weights we will save, including BF16 rounding.
	merged, err := opt.merge(original)
	if err != nil {
		return manifest.Layer{}, err
	}
	*proj.layer = merged
	if err := evaluate(ctx, proj.model, heldOut, "trained", progress); err != nil {
		return manifest.Layer{}, err
	}

	if err := ctx.Err(); err != nil {
		return manifest.Layer{}, err
	}
	return saveTrainedWeight(proj.name, merged.Weight)
}

type trainingProjection struct {
	model   model.Model
	name    string
	layer   *nn.LinearLayer
	in, out int
}

// The shared output head is much wider than an MLP. Only train rows for
// tokens in the training answers, including the stop token. All other tokens
// still compete in the full softmax, but their weights remain unchanged.
func (p trainingProjection) optimizer(rng *rand.Rand, training []trainingRow) *loraOptimizer {
	if _, ok := p.model.(*outputStudent); !ok {
		return newLoRA(rng, p.in, p.out)
	}
	var ids []int32
	for _, row := range training {
		ids = append(ids, row.target...)
	}
	slices.Sort(ids)
	ids = slices.Compact(ids)
	opt := newLoRA(rng, p.in, len(ids))
	opt.rows = mlx.FromValues(ids, len(ids))
	opt.scope.Attach(opt.rows)
	return opt
}

type trainingHead interface {
	TrainingHead() (string, func(*mlx.Array) *mlx.Array)
}

// Inkling routes through a mixture of experts. Adapt its shared vocabulary
// projection so that all experts and all passes through the loop stay frozen.
type outputStudent struct {
	model.Model
	head   nn.LinearLayer
	finish func(*mlx.Array) *mlx.Array
}

func (s *outputStudent) Unembed(h *mlx.Array) *mlx.Array {
	x := h.Reshape(-1, h.Dim(2)).AsType(mlx.DTypeFloat32)
	return s.finish(s.head.Forward(x))
}

func studentProjection(student model.Model, base *manifest.Manifest, tensors map[string]*mlx.Array) (trainingProjection, error) {
	if head, ok := student.(trainingHead); ok {
		name, finish := head.TrainingHead()
		w := tensors[name]
		if w == nil || w.NumDims() != 2 || w.DType() != mlx.DTypeBFloat16 {
			return trainingProjection{}, fmt.Errorf("training requires a BF16 %s", name)
		}
		s := &outputStudent{student, nn.NewLinear(w, nil), finish}
		return trainingProjection{s, name, &s.head, w.Dim(1), w.Dim(0)}, nil
	}
	m, ok := student.(*qwen3_5.Model)
	if !ok || m.NumExperts != 0 || len(m.Layers) == 0 {
		return trainingProjection{}, errors.New("expected a dense Qwen3.5 model")
	}
	last := len(m.Layers) - 1
	mlp, ok := m.Layers[last].MLP.(*qwen3_5.DenseMLP)
	if !ok {
		return trainingProjection{}, errors.New("expected a dense final layer")
	}
	suffix := fmt.Sprintf("layers.%d.mlp.down_proj.weight", last)
	var name string
	for _, l := range base.TensorLayers() {
		if strings.HasSuffix(l.Name, suffix) && !strings.HasPrefix(l.Name, "draft.") {
			if name != "" {
				return trainingProjection{}, fmt.Errorf("ambiguous tensor %s", suffix)
			}
			name = l.Name
		}
	}
	if name == "" {
		return trainingProjection{}, fmt.Errorf("missing tensor %s", suffix)
	}
	return trainingProjection{m, name, &mlp.DownProj, int(m.IntermediateSize), int(m.HiddenSize)}, nil
}

func saveTrainedWeight(name string, merged *mlx.Array) (manifest.Layer, error) {
	dir, err := manifest.BlobsPath("")
	if err != nil {
		return manifest.Layer{}, err
	}
	tmp, err := os.MkdirTemp(dir, "train-")
	if err != nil {
		return manifest.Layer{}, err
	}
	defer os.RemoveAll(tmp)
	path := filepath.Join(tmp, "weight.safetensors")
	if err := mlx.SaveSafetensors(path, map[string]*mlx.Array{name: merged}); err != nil {
		return manifest.Layer{}, err
	}
	layer, err := manifest.NewLayerFromFile(path, manifest.MediaTypeImageTensor)
	layer.Name = name
	return layer, err
}

type trainingRow struct {
	input  []int32 // prompt followed by answer
	target []int32 // answer followed by end of turn
}

func (r trainingRow) logits(m model.Model) *mlx.Array {
	b := &batch.Batch{
		InputIDs:     mlx.FromValues(r.input, 1, len(r.input)),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{int32(len(r.input))},
	}
	h, _ := m.Forward(b, nil)
	// The last prompt token predicts the first answer token. Discard all
	// earlier positions before projecting to the vocabulary.
	h = h.Slice(mlx.Slice(), mlx.Slice(-len(r.target), mlx.End), mlx.Slice())
	return m.Unembed(h).Reshape(len(r.target), -1).AsType(mlx.DTypeFloat32)
}

func (r trainingRow) loss(logits *mlx.Array) *mlx.Array {
	targets := mlx.FromValues(r.target, len(r.target), 1)
	nll := logits.LogsumexpAxis(1, true).Subtract(logits.TakeAlongAxis(targets, 1))
	return mlx.Mean(nll.Reshape(-1), 0, false)
}

// A greedy answer matches exactly iff the argmax at every reference prefix
// matches the next token, including the end of turn.
func evaluate(ctx context.Context, m model.Model, rows []trainingRow, label string, progress io.Writer) error {
	var total float64
	var matches int
	for _, row := range rows {
		if err := ctx.Err(); err != nil {
			return err
		}
		mlx.Scoped(func() {
			out := mlx.ScopedEval(func() []*mlx.Array {
				logits := row.logits(m)
				return []*mlx.Array{row.loss(logits), logits.Argmax(1, false).AsType(mlx.DTypeInt32)}
			})
			total += float64(out[0].Float())
			if slices.Equal(out[1].Ints(), row.target) {
				matches++
			}
		})
	}
	if math.IsNaN(total) || math.IsInf(total, 0) {
		return errors.New("non-finite evaluation loss")
	}
	fmt.Fprintf(progress, "%-10s   held-out loss %.4f, exact matches %d/%d\n", label, total/float64(len(rows)), matches, len(rows))
	return nil
}
