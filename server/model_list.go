package server

import (
	"cmp"
	"context"
	"encoding/json"
	"log/slog"
	"slices"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// listModels builds /api/tags from the manifests and the per-blob metadata
// files, extracting for any blob that has none yet. Manifest lists contribute
// one row for the locally preferred child.
func listModels(ctx context.Context) ([]api.ListModelResponse, error) {
	manifests, err := manifest.Manifests(true)
	if err != nil {
		return nil, err
	}

	models := make([]api.ListModelResponse, 0, len(manifests))
	for name, mf := range manifests {
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		// Suppress showing the downgrade guard tag
		if name.EqualFold(model.ParseName(manifest.RunnerLlamaCPP + ":" + mf.Digest())) {
			continue
		}

		row, err := describeModelFromManifest(name, mf)
		if err != nil {
			slog.Warn("failed to describe model", "model", name.String(), "error", err)
			continue
		}
		models = append(models, row)
	}

	sortListModelResponses(models)
	return models, nil
}

// Manifests already resolved the preferred child and retained the named
// manifest's file info. Use that snapshot for the entire row, even if the
// tag is updated while we're listing models.
func describeModelFromManifest(name model.Name, mf *manifest.Manifest) (api.ListModelResponse, error) {
	// Clients pass the list entry's runner back to /api/show. The resolved
	// child may declare a different runner.
	entry := mf.SelectedEntry()
	runner, err := normalizeRunner(entry.Runner)
	if err != nil {
		return api.ListModelResponse{}, err
	}

	var cfg model.ConfigV2
	m, err := modelFromManifest(name, mf)
	if err != nil {
		// Keep models with broken templates or other layers visible for removal.
		slog.Warn("could not load model to describe it", "model", name.String(), "error", err)
		cfg, err = readModelListConfig(mf)
		if err != nil {
			return api.ListModelResponse{}, err
		}
	} else {
		cfg = m.Config
	}

	// Legacy manifests predate runner metadata. Use the scheduler's default.
	if runner == "" {
		runner, _ = manifest.MetadataForConfig(cfg)
	}

	var modified time.Time
	if fi := mf.FileInfo(); fi != nil {
		modified = fi.ModTime()
	}

	summary := api.ListModelResponse{
		Model:       name.DisplayShortest(),
		Name:        name.DisplayShortest(),
		RemoteModel: cfg.RemoteModel,
		RemoteHost:  cfg.RemoteHost,
		Size:        mf.Size(),
		Digest:      entry.Digest(),
		ModifiedAt:  modified,
		Details: api.ModelDetails{
			Format:            cfg.ModelFormat,
			Family:            cfg.ModelFamily,
			Families:          append([]string(nil), cfg.ModelFamilies...),
			ParameterSize:     cfg.ModelType,
			QuantizationLevel: cfg.FileType,
			ContextLength:     cfg.ContextLen,
			EmbeddingLength:   cfg.EmbedLen,
			Runner:            runner,
		},
	}

	if m == nil {
		return summary, nil
	}
	summary.Details.ParentModel = m.ParentModel
	summary.Capabilities = m.publicCapabilities()

	if m.ModelPath != "" && m.isGGUF() {
		if summary.Details.ContextLength == 0 {
			summary.Details.ContextLength = int(m.metadata.Int("context_length"))
		}
		if summary.Details.EmbeddingLength == 0 {
			summary.Details.EmbeddingLength = int(m.metadata.Int("embedding_length"))
		}
		if m.metadata.Valid("general.file_type") {
			fileType := gguf.FileType(m.metadata.Int("general.file_type")).String()
			if isUnknownQuantization(summary.Details.QuantizationLevel) && !isUnknownQuantization(fileType) {
				summary.Details.QuantizationLevel = fileType
			}
		}
	}

	return summary, nil
}

func readModelListConfig(mf *manifest.Manifest) (model.ConfigV2, error) {
	var cfg model.ConfigV2
	if mf == nil || mf.Config.Digest == "" {
		return cfg, nil
	}

	f, err := mf.Config.Open()
	if err != nil {
		return cfg, err
	}
	defer f.Close()

	if err := json.NewDecoder(f).Decode(&cfg); err != nil {
		return cfg, err
	}

	return cfg, nil
}

func isUnknownQuantization(quantization string) bool {
	return quantization == "" || quantization == "unknown"
}

func sortListModelResponses(models []api.ListModelResponse) {
	slices.SortStableFunc(models, func(i, j api.ListModelResponse) int {
		// Preserve the existing /api/tags order: most recently modified first.
		if c := j.ModifiedAt.Compare(i.ModifiedAt); c != 0 {
			return c
		}
		// Rows that share an mtime (manifest-list children under one parent,
		// models created within the same instant) would otherwise follow map
		// iteration order; tie-break so row order is deterministic.
		if c := cmp.Compare(i.Name, j.Name); c != 0 {
			return c
		}
		return cmp.Compare(i.Digest, j.Digest)
	})
}
