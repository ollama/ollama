package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"slices"
	"strings"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/create"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
)

type trainOptions struct {
	from, teacher    string
	data, saveData   string
	examples, epochs int
	taskOnly         bool
}

func newTrainCommand() *cobra.Command {
	var opts trainOptions
	cmd := &cobra.Command{
		Use:   "train MODEL [TASK]",
		Short: "Train a small local model with a teacher (experimental)",
		Long: `Train a local Qwen3.5 or Inkling 2 Mini model for a short text task (experimental, requires MLX).

The teacher generates examples from TASK or answers unlabeled prompts in
--data. A cloud teacher receives the task and any unlabeled prompts.
With labeled data, you can train locally without a teacher.

The trained model keeps the student's chat settings. TASK guides the teacher.
Use self-contained prompts in --data. To make TASK the permanent system prompt
of a dedicated text model, add --task-only.`,
		Example: `  ollama train assistant "Write and explain Unix cron schedules" --from inkling-2-mini --teacher kimi-k3.1-pro:cloud
  ollama train triage "Classify a ticket as billing, access, or bug. Reply with one label." --teacher kimi-k3.1-pro:cloud --task-only
  ollama run triage "I was charged twice"
  ollama train support --data tickets.jsonl`,
		Args: cobra.RangeArgs(1, 2),
		RunE: opts.run,
	}
	cmd.Flags().StringVar(&opts.from, "from", "qwen3.5:4b", "Local student model to fine-tune")
	cmd.Flags().StringVar(&opts.teacher, "teacher", "", "Ollama model that supplies examples (e.g. kimi-k3.1-pro:cloud)")
	cmd.Flags().StringVar(&opts.data, "data", "", "JSONL file with a prompt and optional response per line")
	cmd.Flags().StringVar(&opts.saveData, "save-data", "", "Save the labeled examples to a new JSONL file for review or reuse")
	cmd.Flags().IntVar(&opts.examples, "examples", 32, "Number of examples to generate when no data file is given")
	cmd.Flags().IntVar(&opts.epochs, "epochs", 2, "Number of passes over the training examples")
	cmd.Flags().BoolVar(&opts.taskOnly, "task-only", false, "Use TASK as a fixed system prompt with text-only, greedy decoding")
	cmd.MarkFlagsMutuallyExclusive("data", "examples")
	return cmd
}

func (o *trainOptions) run(cmd *cobra.Command, args []string) error {
	ctx, stop := signal.NotifyContext(cmd.Context(), os.Interrupt)
	defer stop()
	cmd.SetContext(ctx)
	var task string
	if len(args) == 2 {
		task = strings.TrimSpace(args[1])
	}
	name := model.ParseName(args[0])
	if !name.IsValid() || manifest.IsDigestReferenceName(name) || modelref.HasExplicitCloudSource(args[0]) || modelref.HasExplicitLocalSource(args[0]) {
		return fmt.Errorf("invalid output model name %q", args[0])
	}
	ref, err := modelref.ParseRef(o.from)
	from := model.ParseName(ref.Base)
	if err != nil || ref.Source == modelref.ModelSourceCloud || !from.IsValid() {
		return fmt.Errorf("expected a local student model for --from, got %q", o.from)
	}
	if name.EqualFold(from) {
		return errors.New("choose a new model name to keep the student unchanged")
	}
	if o.epochs < 1 || o.examples < 2 {
		return errors.New("use at least 1 epoch and 2 examples")
	}
	if o.data == "" && task == "" {
		return errors.New("describe a task or supply --data examples.jsonl")
	}
	if !isLocalhost() {
		return errors.New("training requires a local Ollama host and model store")
	}
	if err := checkTrainDestination(name); err != nil {
		return err
	}

	var rows []trainExample
	if o.data != "" {
		rows, err = readTrainData(o.data)
		if err != nil {
			return err
		}
	}
	needsTeacher := o.data == "" || slices.ContainsFunc(rows, func(row trainExample) bool { return row.Response == "" })
	if needsTeacher && strings.TrimSpace(o.teacher) == "" {
		return errors.New("choose a teacher with --teacher kimi-k3.1-pro:cloud or supply labeled examples with --data")
	}
	if o.saveData != "" {
		if _, err := os.Lstat(o.saveData); err == nil {
			return fmt.Errorf("%s already exists, choose a new file for --save-data", o.saveData)
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	if envconfig.LogLevel() == slog.LevelInfo {
		previous := slog.SetLogLoggerLevel(slog.LevelWarn)
		defer slog.SetLogLoggerLevel(previous)
	}
	if err := mlxrunner.CheckRuntime(); err != nil {
		return err
	}
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return err
	}
	base, err := o.student(cmd, client, from)
	if err != nil {
		return err
	}
	config, err := readConfigV2(base)
	if err != nil {
		return err
	}
	if config.ModelFormat != manifest.FormatSafetensors || (config.Renderer != "qwen3.5" && config.Renderer != "inkling2") || config.RemoteHost != "" {
		return errors.New("training requires a local dense Qwen3.5 or Inkling 2 Mini MLX model")
	}

	prefix, err := o.studentPrefix(base, task)
	if err != nil {
		return err
	}
	trainer, err := mlxrunner.NewTrainer(base)
	if err != nil {
		return err
	}
	defer trainer.Close()

	out := cmd.ErrOrStderr()
	fmt.Fprintf(out, "training %s from %s (experimental)\n", args[0], o.from)
	if !needsTeacher && task != "" && !o.taskOnly {
		fmt.Fprintln(out, "all examples are labeled, so TASK is unused. Add --task-only to set a fixed system prompt.")
	}
	if needsTeacher {
		if err := checkServerHeartbeat(cmd, args); err != nil {
			return err
		}
		if modelref.HasExplicitCloudSource(o.teacher) {
			fmt.Fprintf(out, "sending the task and any unlabeled prompts to %s on Ollama Cloud\n", o.teacher)
		}
		rows, err = o.teach(ctx, client, task, rows, out)
		if err != nil {
			return err
		}
	}
	if o.saveData != "" {
		if err := writeTrainData(o.saveData, rows); err != nil {
			return err
		}
		fmt.Fprintf(out, "saved %d examples to %s\n", len(rows), o.saveData)
	}
	examples, err := renderTrainExamples(config.Renderer, prefix, rows)
	if err != nil {
		return err
	}
	if !o.taskOnly && config.Renderer == "inkling2" {
		fmt.Fprintln(out, "evaluating direct answers during training. Chat may use reasoning and give different results.")
	}
	layer, err := trainer.Train(ctx, examples, o.epochs, out)
	if err != nil {
		return err
	}
	if err := o.saveTrainedModel(ctx, name, base, *config, task, layer); err != nil {
		return err
	}
	cmd.Printf("Run your model with 'ollama run %s'\n", args[0])
	return nil
}

func (o *trainOptions) student(cmd *cobra.Command, client *api.Client, from model.Name) (*manifest.Manifest, error) {
	ctx := cmd.Context()
	base, err := manifest.FindNamedManifestForRunner(from, manifest.RunnerMLX)
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, manifest.ErrNoCompatibleManifest) {
		if err := checkServerHeartbeat(cmd, nil); err != nil {
			return nil, err
		}
		if err := pullModelWithProgress(ctx, client, from.DisplayShortest(), manifest.RunnerMLX, false, false); err != nil {
			return nil, fmt.Errorf("pulling MLX student %s: %w", o.from, err)
		}
		base, err = manifest.FindNamedManifestForRunner(from, manifest.RunnerMLX)
	}
	if err != nil {
		return nil, fmt.Errorf("loading MLX student %s: %w", o.from, err)
	}
	return base, nil
}

// Match the student's chat prefix without sending it to the teacher.
func (o trainOptions) studentPrefix(base *manifest.Manifest, task string) ([]api.Message, error) {
	var system string
	var messages []api.Message
	if o.taskOnly {
		system = task
	} else {
		for _, layer := range base.Layers {
			if layer.MediaType != manifest.MediaTypeImageSystem && layer.MediaType != manifest.MediaTypeImageMessages {
				continue
			}
			path, err := manifest.BlobsPath(layer.Digest)
			if err != nil {
				return nil, err
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return nil, err
			}
			if layer.MediaType == manifest.MediaTypeImageSystem {
				system = string(data)
			} else if err := json.Unmarshal(data, &messages); err != nil {
				return nil, fmt.Errorf("reading student messages: %w", err)
			}
		}
	}
	if system != "" {
		messages = append([]api.Message{{Role: "system", Content: system}}, messages...)
	}
	return messages, nil
}

// Train only the answer inside Inkling's text frame. In chat the model
// selects the frame itself. Task-only models prefill it on every turn.
const inklingTextPrefix = "<|message_model|><|content_text|>"
const inklingTextTemplate = `{{ if .System }}<|message_system|><|content_text|>{{ .System }}<|end_message|>{{ end -}}
<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
{{- range .Messages }}{{ if eq .Role "user" }}<|message_user|><|content_text|>{{ .Content }}<|end_message|>
{{- else if eq .Role "assistant" }}` + inklingTextPrefix + `{{ .Content }}<|end_message|>{{ end }}{{ end }}` + inklingTextPrefix

func renderTrainExamples(renderer string, prefix []api.Message, rows []trainExample) ([]mlxrunner.TrainingExample, error) {
	examples := make([]mlxrunner.TrainingExample, len(rows))
	for i, row := range rows {
		messages := append(slices.Clone(prefix), api.Message{Role: "user", Content: row.Prompt})
		prompt, err := renderers.RenderWithRenderer(renderer, messages, nil, &api.ThinkValue{Value: false})
		if err != nil {
			return nil, err
		}
		if renderer == "inkling2" {
			prompt += inklingTextPrefix
		}
		examples[i] = mlxrunner.TrainingExample{Prompt: prompt, Response: row.Response}
	}
	return examples, nil
}

func checkTrainDestination(name model.Name) error {
	_, err := manifest.FindNamedManifestForRunner(name, "")
	if err == nil {
		return fmt.Errorf("model %s already exists, choose a new name", name.DisplayShortest())
	}
	if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

func (o trainOptions) saveTrainedModel(ctx context.Context, name model.Name, base *manifest.Manifest, config model.ConfigV2, task string, weight manifest.Layer) error {
	if err := checkTrainDestination(name); err != nil {
		return err
	}
	config.BaseName = base.Name().DisplayShortest()
	var layers []create.LayerInfo
	replaced := false
	for _, layer := range base.Layers {
		if o.taskOnly && (isDraftLayer(layer) || layer.MediaType == manifest.MediaTypeImageMessages || layer.MediaType == manifest.MediaTypeImageSystem || layer.MediaType == manifest.MediaTypeImageTemplate) {
			continue
		}
		if layer.MediaType == manifest.MediaTypeImageTensor && layer.Name == weight.Name {
			layer = weight
			replaced = true
		}
		layers = append(layers, create.LayerInfo{Digest: layer.Digest, Size: layer.Size, MediaType: layer.MediaType, Name: layer.Name})
	}
	if !replaced {
		return fmt.Errorf("missing trained tensor %q in student", weight.Name)
	}
	var opts create.SafetensorsManifestOptions
	if o.taskOnly {
		config.Capabilities = []string{"completion"}
		config.Parser = ""
		config.Draft = nil
		opts.System = task
		opts.Parameters = map[string]any{"temperature": 0, "repeat_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0}
		if config.Renderer == "inkling2" {
			config.Renderer = ""
			opts.Template = inklingTextTemplate
			opts.Parameters["stop"] = []string{"<|end_message|>"}
		}
	}
	write := create.NewSafetensorsManifestWriter(opts)
	return write(ctx, name.String(), create.ManifestInfo{ModelConfig: config, Layers: layers})
}
