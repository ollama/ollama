package nemochonk

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"math"
)

var (
	imageMean = [3]float32{0.48145466, 0.4578275, 0.40821073}
	imageStd  = [3]float32{0.26862954, 0.26130258, 0.27577711}
)

// imageSize returns the grid that covers an image once its longer side fits
// the maximum image size.
func (c *visionConfig) imageSize(width, height int) imageGrid {
	ratio := max(float64(height)/float64(c.MaxImageSize), float64(width)/float64(c.MaxImageSize))
	if ratio > 1 {
		width = max(int(math.RoundToEven(float64(width)/ratio)), 1)
		height = max(int(math.RoundToEven(float64(height)/ratio)), 1)
	}
	side := c.Patch * c.Merge
	return imageGrid{rows: (height-1)/side + 1, cols: (width-1)/side + 1}
}

// preprocess decodes, resizes and normalizes an image as mistral_common does,
// and returns its patches in row order, each channel first.
func (c *visionConfig) preprocess(data []byte) ([]float32, imageGrid, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, imageGrid{}, fmt.Errorf("decode image: %w", err)
	}
	size := img.Bounds().Size()
	if size.X <= 0 || size.Y <= 0 {
		return nil, imageGrid{}, fmt.Errorf("invalid image size %dx%d", size.X, size.Y)
	}
	grid := c.imageSize(size.X, size.Y)
	width, height := grid.cols*c.Patch*c.Merge, grid.rows*c.Patch*c.Merge
	pixels := resizeArea(img, width, height)

	patches := make([]float32, 0, len(pixels))
	for top := 0; top < height; top += c.Patch {
		for left := 0; left < width; left += c.Patch {
			for ch := range 3 {
				for y := top; y < top+c.Patch; y++ {
					for x := left; x < left+c.Patch; x++ {
						patches = append(patches, (pixels[3*(y*width+x)+ch]/255-imageMean[ch])/imageStd[ch])
					}
				}
			}
		}
	}
	return patches, grid, nil
}

// resizeArea is OpenCV's INTER_AREA on float32 RGB, over a white background.
func resizeArea(img image.Image, width, height int) []float32 {
	b := img.Bounds()
	area := b.Dx() >= width && b.Dy() >= height
	cols, rows := areaWeights(b.Dx(), width, area), areaWeights(b.Dy(), height, area)

	src := make([]float32, 3*b.Dx())
	line := make([]float32, 3*width)
	out := make([]float32, 3*width*height)
	next := 0
	for y := range b.Dy() {
		for next < height && rows[next].start+len(rows[next].weights) <= y {
			next++
		}
		if next == height {
			break
		}
		if rows[next].start > y {
			continue
		}
		readRow(img, b.Min.Y+y, src)
		for x, col := range cols {
			var sum [3]float32
			for i, w := range col.weights {
				p := src[3*(col.start+i):]
				sum[0] += p[0] * w
				sum[1] += p[1] * w
				sum[2] += p[2] * w
			}
			copy(line[3*x:], sum[:])
		}
		for r := next; r < height && rows[r].start <= y; r++ {
			if i := y - rows[r].start; i < len(rows[r].weights) {
				w := rows[r].weights[i]
				for x, v := range line {
					out[3*width*r+x] += v * w
				}
			}
		}
	}
	return out
}

func readRow(img image.Image, y int, dst []float32) {
	minX := img.Bounds().Min.X
	for x := range len(dst) / 3 {
		p := color.NRGBAModel.Convert(img.At(minX+x, y)).(color.NRGBA)
		for ch, v := range [3]uint8{p.R, p.G, p.B} {
			a := int(p.A)
			dst[3*x+ch] = float32((int(v)*a + 255*(255-a) + 127) / 255)
		}
	}
}

// resampleWeights are the source pixels that make up an output pixel.
type resampleWeights struct {
	start   int
	weights []float32
}

// areaWeights returns the weights along one axis. OpenCV averages the covered
// area only when neither axis grows, and otherwise mixes two neighbors.
func areaWeights(in, out int, area bool) []resampleWeights {
	weights := make([]resampleWeights, out)
	inverse := float64(out) / float64(in)
	scale := 1 / inverse
	for i := range weights {
		if !area {
			start := int(math.Floor(float64(i) * scale))
			f := float32(float64(i+1) - float64(start+1)*inverse)
			if f <= 0 {
				f = 0
			} else {
				f -= float32(math.Floor(float64(f)))
			}
			if start >= in-1 {
				weights[i] = resampleWeights{in - 1, []float32{1}}
			} else {
				weights[i] = resampleWeights{start, []float32{1 - f, f}}
			}
			continue
		}
		from, to := float64(i)*scale, float64(i)*scale+scale
		cell := min(scale, float64(in)-from)
		last := min(int(math.Floor(to)), in-1)
		first := min(int(math.Ceil(from)), last)
		w := resampleWeights{start: first}
		if float64(first)-from > 1e-3 {
			w.start = first - 1
			w.weights = append(w.weights, float32((float64(first)-from)/cell))
		}
		for range last - first {
			w.weights = append(w.weights, float32(1/cell))
		}
		if to-float64(last) > 1e-3 {
			w.weights = append(w.weights, float32(min(to-float64(last), 1, cell)/cell))
		}
		weights[i] = w
	}
	return weights
}
