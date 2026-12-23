package molmo3

import (
	"bytes"
	"errors"
	"fmt"
	"image"

	"github.com/ollama/ollama/internal/contextlength"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
	modelmolmo3 "github.com/ollama/ollama/model/molmo3"
)

type imageFeatureSpan struct {
	start        int
	count        int
	featureStart int
}

type imageForwardState struct {
	length                        int
	spans                         []imageFeatureSpan
	tokenPooling                  []int32
	tokenPoolingShape             [2]int
	patchPosIDs                   []int32
	patchPosShape                 [3]int
	originalWidth, originalHeight int
	mapping                       []int32
	mappingShape                  [2]int
	numGlobalTokens               int
}

var _ model.MediaModel = (*Model)(nil)

const maxSourceImagePixels = 64 << 20

func validateImageDimensions(width, height int) error {
	if width <= 0 || height <= 0 || width > maxSourceImagePixels/height {
		return fmt.Errorf("molmo3: image dimensions %dx%d exceed the 64-megapixel limit", width, height)
	}
	return nil
}

func (m *Model) PrepareMedia(segments []model.Segment) (*model.PreparedRequest, error) {
	totalTokens := 0
	limit := m.MaxContextLength()
	for i, segment := range segments {
		switch segment.Kind {
		case "":
			totalTokens += len(segment.Tokens)
		case "image":
			if m.Vision == nil {
				return nil, fmt.Errorf("molmo3: image input requires a vision configuration")
			}
			metadata, _, err := image.DecodeConfig(bytes.NewReader(segment.Data))
			if err != nil {
				return nil, fmt.Errorf("molmo3: decode image: %w", err)
			}
			if err := validateImageDimensions(metadata.Width, metadata.Height); err != nil {
				return nil, err
			}
			count, err := modelmolmo3.ImageTokenCount(segment.Data, DefaultMaxCrops)
			if err != nil {
				return nil, err
			}
			totalTokens += count
		default:
			return nil, fmt.Errorf("molmo3: unsupported %s input", segment.Kind)
		}
		if totalTokens >= limit {
			if i == len(segments)-1 {
				return nil, errors.New(contextlength.WithCounts(totalTokens, limit))
			}
			return nil, errors.New(contextlength.Message)
		}
	}

	prepared := &model.PreparedRequest{}
	var timeOffset int32
	for s, segment := range segments {
		switch segment.Kind {
		case "":
			prepared.Tokens = append(prepared.Tokens, segment.Tokens...)
		case "image":
			processed, err := modelmolmo3.ProcessImageBytes(segment.Data, DefaultMaxCrops)
			if err != nil {
				return nil, err
			}
			positions := append([]int32(nil), processed.PatchPosIDs...)
			for i := 0; i < len(positions); i += 3 {
				positions[i] += timeOffset
			}
			timeOffset += 2

			tokens, state := m.expandImage(processed)
			state.tokenPooling = processed.TokenPooling
			state.tokenPoolingShape = processed.TokenPoolingShape
			state.patchPosIDs = positions
			state.patchPosShape = processed.PatchPosShape
			start := len(prepared.Tokens)
			prepared.Tokens = append(prepared.Tokens, tokens...)
			prepared.Items = append(prepared.Items, model.PreparedItem{
				Range: [2]int{start, len(prepared.Tokens)}, Source: s,
				MediaData: processed.Pixels, Dims: []int{processed.PixelShape[0], processed.PixelShape[1], processed.PixelShape[2]},
				Opaque: state,
			})
		default:
			return nil, fmt.Errorf("molmo3: unsupported %s input", segment.Kind)
		}
	}
	if len(prepared.Items) > 0 && prepared.Items[len(prepared.Items)-1].Range[1] == len(prepared.Tokens) {
		return nil, fmt.Errorf("molmo3: trailing image input requires following text")
	}
	return prepared, nil
}

func (m *Model) expandImage(processed *ImageProcessorResult) ([]int32, imageForwardState) {
	var tokens []int32
	state := imageForwardState{originalWidth: processed.OriginalWidth, originalHeight: processed.OriginalHeight, mapping: processed.Mapping, mappingShape: processed.MappingShape, numGlobalTokens: processed.NumGlobalTokens}
	lowTokens := processed.NumGlobalTokens
	tokens = append(tokens, m.Config.LowResImageStartTokenID)
	state.spans = append(state.spans, imageFeatureSpan{start: len(tokens), count: lowTokens})
	for range lowTokens {
		tokens = append(tokens, m.Config.ImageLowResID)
	}
	tokens = append(tokens, m.Config.ImageEndTokenID, m.Config.ImageStartTokenID)
	for row := range processed.Grid[2] {
		state.spans = append(state.spans, imageFeatureSpan{
			start: len(tokens), count: processed.Grid[3], featureStart: lowTokens + row*processed.Grid[3],
		})
		for range processed.Grid[3] {
			tokens = append(tokens, m.Config.ImagePatchID)
		}
		tokens = append(tokens, m.Config.ImageColID)
	}
	tokens = append(tokens, m.Config.ImageEndTokenID)
	state.length = len(tokens)
	return tokens, state
}

func (m *Model) EncodeMedia(item *model.PreparedItem, data *mlx.Array) *mlx.Array {
	state, ok := mediaImageState(item.Opaque)
	if !ok {
		panic("molmo3: unknown media item")
	}
	pooling := mlx.FromValues(state.tokenPooling, 1, state.tokenPoolingShape[0], state.tokenPoolingShape[1])
	positions := mlx.FromValues(state.patchPosIDs, 1, state.patchPosShape[0], state.patchPosShape[1], state.patchPosShape[2])
	return m.Vision.Encode(data.ExpandDims(0), pooling, positions)
}

func (m *Model) embedInput(b *batch.Batch) *mlx.Array {
	ids := b.InputIDs
	if m.Config.ImageLowResID != m.Config.ImagePatchID {
		low := mlx.FromValue(int(m.Config.ImageLowResID)).AsType(ids.DType())
		patch := mlx.FromValue(int(m.Config.ImagePatchID)).AsType(ids.DType())
		ids = mlx.Where(ids.Equal(low), patch, ids)
	}
	return m.scatterMedia(m.EmbedTokens.Forward(ids), b)
}

func (m *Model) scatterMedia(hidden *mlx.Array, b *batch.Batch) *mlx.Array {
	for _, item := range b.Media {
		state, ok := mediaImageState(item.Opaque)
		if !ok || item.Features == nil {
			continue
		}
		offset := int(b.SeqOffsets[item.Seq])
		queryEnd := offset + int(b.SeqQueryLens[item.Seq])
		for _, span := range state.spans {
			start := item.Pos + span.start
			end := start + span.count
			lo, hi := max(start, offset), min(end, queryEnd)
			if hi <= lo {
				continue
			}
			featureStart := span.featureStart + lo - start
			features := item.Features.Slice(mlx.Slice(featureStart, featureStart+hi-lo), mlx.Slice())
			features = mlx.Reshape(features.AsType(hidden.DType()), 1, int32(hi-lo), int32(hidden.Dim(2)))
			hidden = hidden.SliceUpdate(features,
				mlx.Slice(item.Seq, item.Seq+1), mlx.Slice(lo-offset, hi-offset), mlx.Slice())
		}
	}
	return hidden
}

func mediaImageState(opaque any) (imageForwardState, bool) {
	switch state := opaque.(type) {
	case imageForwardState:
		return state, true
	case *imageForwardState:
		return *state, true
	default:
		return imageForwardState{}, false
	}
}

func (m *Model) mediaMask(b *batch.Batch) nn.AttentionMask {
	mask := nn.CausalMask()
	type run struct{ seq, start, end int }
	var current run
	flush := func() {
		if current.end <= current.start {
			return
		}
		offset := int(b.SeqOffsets[current.seq])
		queryEnd := offset + int(b.SeqQueryLens[current.seq])
		if current.end > offset && current.start < queryEnd {
			mask = mask.Relax(current.seq, current.start, current.end, current.start, current.end)
		}
	}
	for _, item := range b.Media {
		state, ok := mediaImageState(item.Opaque)
		if !ok {
			continue
		}
		start, end := item.Pos, item.Pos+state.length
		if current.end > current.start && current.seq == item.Seq && start == current.end {
			current.end = end
			continue
		}
		flush()
		current = run{seq: item.Seq, start: start, end: end}
	}
	flush()
	return mask
}
