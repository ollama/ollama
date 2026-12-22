package glm5

import (
	"bytes"
	"fmt"
	"image"
	"math"
	"sort"

	"golang.org/x/image/draw"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
)

type imageProcessor struct {
	Patch   int        `json:"patch_size"`
	Merge   int        `json:"merge_size"`
	Frames  int        `json:"temporal_patch_size"`
	Min     int        `json:"min_image_tokens"`
	Max     int        `json:"max_image_tokens"`
	Mean    [3]float32 `json:"image_mean"`
	Std     [3]float32 `json:"image_std"`
	Expand  int        `json:"patch_expand_factor"`
	Rescale bool       `json:"do_rescale"`
}

type flashModel struct {
	*Model
	processor            imageProcessor
	imageStart, imageEnd int32
}

func (p imageProcessor) validate(vision visionConfig) error {
	if p.Patch != vision.Patch || p.Merge != vision.Merge || p.Frames != vision.Frames || p.Min <= 0 || p.Max < p.Min || p.Expand != 1 || !p.Rescale {
		return fmt.Errorf("unsupported GLM Flash image processor configuration")
	}
	for _, std := range p.Std {
		if std <= 0 {
			return fmt.Errorf("invalid GLM Flash image normalization")
		}
	}
	return nil
}

func (p imageProcessor) canvas(width, height int) (w, h, fitWidth, fitHeight int) {
	cell := p.Patch * p.Merge
	align := func(n int) int { return (n + cell - 1) / cell * cell }
	w, h = align(width), align(height)
	if w/cell*(h/cell) < p.Min {
		scale := math.Sqrt(float64(p.Min*cell*cell) / float64(width*height))
		w, h = align(int(math.Ceil(float64(width)*scale))), align(int(math.Ceil(float64(height)*scale)))
	}
	if w/cell*(h/cell) > p.Max {
		firstTooTall := sort.Search(height, func(i int) bool {
			n := i + 1
			return align(n)/cell*(align(max(1, width*n/height))/cell) > p.Max
		})
		h, w = align(max(1, firstTooTall)), align(max(1, width*max(1, firstTooTall)/height))
		if w/cell*(h/cell) > p.Max {
			w, h = cell, cell
		}
	}
	scale := min(float64(w)/float64(width), float64(h)/float64(height))
	if width*height >= p.Min*cell*cell {
		scale = min(scale, 1)
	}
	return w, h, max(1, min(w, int(math.Floor(float64(width)*scale)))), max(1, min(h, int(math.Floor(float64(height)*scale))))
}

func (p imageProcessor) preprocess(data []byte) ([]float32, imageGrid, error) {
	info, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, imageGrid{}, fmt.Errorf("read GLM Flash image dimensions: %w", err)
	}
	const maxSourcePixels = 50_000_000
	if info.Width <= 0 || info.Height <= 0 || int64(info.Width)*int64(info.Height) > maxSourcePixels {
		return nil, imageGrid{}, fmt.Errorf("unsupported GLM Flash image dimensions %dx%d", info.Width, info.Height)
	}
	source, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, imageGrid{}, fmt.Errorf("decode GLM Flash image: %w", err)
	}
	w, h, contentW, contentH := p.canvas(info.Width, info.Height)
	pixels := image.NewNRGBA(image.Rect(0, 0, w, h))
	draw.CatmullRom.Scale(pixels, image.Rect(0, 0, contentW, contentH), source, source.Bounds(), draw.Src, nil)
	grid := imageGrid{h / p.Patch, w / p.Patch}
	size := p.Patch
	patches := make([]float32, 0, grid.rows*grid.cols*3*p.Frames*size*size)
	for by := 0; by < grid.rows; by += p.Merge {
		for bx := 0; bx < grid.cols; bx += p.Merge {
			for py := range p.Merge {
				for px := range p.Merge {
					for c := range 3 {
						for range p.Frames {
							for y := range size {
								offset := ((by+py)*size+y)*pixels.Stride + (bx+px)*size*4 + c
								for x := range size {
									pixel := float32(pixels.Pix[offset+4*x]) / 255
									patches = append(patches, (pixel-p.Mean[c])/p.Std[c])
								}
							}
						}
					}
				}
			}
		}
	}
	return patches, grid, nil
}

func (m *flashModel) PrepareMedia(segments []model.Segment) (*model.PreparedRequest, error) {
	result := &model.PreparedRequest{}
	p := m.processor
	for i, segment := range segments {
		if segment.Data == nil {
			result.Tokens = append(result.Tokens, segment.Tokens...)
			continue
		}
		if segment.Kind != "image" {
			return nil, fmt.Errorf("GLM Flash does not support %s input through this runner", segment.Kind)
		}
		patches, grid, err := p.preprocess(segment.Data)
		if err != nil {
			return nil, err
		}
		result.Tokens = append(result.Tokens, m.imageStart)
		start := len(result.Tokens)
		for range grid.rows * grid.cols / (p.Merge * p.Merge) {
			result.Tokens = append(result.Tokens, m.flash.ImageToken)
		}
		result.Items = append(result.Items, model.PreparedItem{
			Range: [2]int{start, len(result.Tokens)}, Source: i, MediaData: patches,
			Dims: []int{grid.rows * grid.cols, 3 * p.Frames * p.Patch * p.Patch}, Opaque: grid, Causal: true,
		})
		result.Tokens = append(result.Tokens, m.imageEnd)
	}
	return result, nil
}

func (m *flashModel) EncodeMedia(item *model.PreparedItem, data *mlx.Array) *mlx.Array {
	return m.Vision.forward(data, item.Opaque.(imageGrid))
}

func (m *Model) insertImageFeatures(x *mlx.Array, b *batch.Batch) *mlx.Array {
	for _, item := range b.Media {
		if item.Features == nil {
			continue
		}
		offset := int(b.SeqOffsets[item.Seq])
		start := max(item.Pos, offset)
		end := min(item.Pos+item.Features.Dim(0), offset+int(b.SeqQueryLens[item.Seq]))
		if start >= end {
			continue
		}
		values := item.Features.Slice(mlx.Slice(start-item.Pos, end-item.Pos), mlx.Slice()).AsType(x.DType())
		x = x.SliceUpdate(mlx.ExpandDims(values, 0), mlx.Slice(item.Seq, item.Seq+1), mlx.Slice(start-offset, end-offset), mlx.Slice())
	}
	return x
}
