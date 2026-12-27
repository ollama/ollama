package molmo3

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"slices"
)

// DefaultMaxCrops is the reference-validated still-image crop budget.
const DefaultMaxCrops = 8

// ImageProcessorResult is the pure-CPU output for one still image. Pixels,
// TokenPooling, and PatchPosIDs are flattened in row-major order using their
// corresponding shape fields. Pixel values are unnormalized RGB in [0, 255].
type ImageProcessorResult struct {
	OriginalWidth, OriginalHeight int
	Mapping                       []int32 // high-resolution raster to crop patch index
	MappingShape                  [2]int  // [patch rows, patch columns]
	Pixels                        []float32
	PixelShape                    [3]int // [crops, 729, 588]
	TokenPooling                  []int32
	TokenPoolingShape             [2]int // [tokens, 4]
	PatchPosIDs                   []int32
	PatchPosShape                 [3]int // [crops, 729, 3]

	NumGlobalTokens int
	Grid            [4]int
}

type rgbImage struct {
	width, height int
	pix           []uint8
}

type resizeAxis struct {
	lo, hi int
	w0, w1 float32
}

func resizeBilinear(src rgbImage, targetH, targetW int) rgbImage {
	if src.height == targetH && src.width == targetW {
		return rgbImage{width: targetW, height: targetH, pix: slices.Clone(src.pix)}
	}
	xs := bilinearAxis(src.width, targetW)
	ys := bilinearAxis(src.height, targetH)
	dst := rgbImage{width: targetW, height: targetH, pix: make([]uint8, targetH*targetW*3)}
	for y, ya := range ys {
		for x, xa := range xs {
			for c := range 3 {
				p00 := float32(src.pix[(ya.lo*src.width+xa.lo)*3+c])
				p01 := float32(src.pix[(ya.lo*src.width+xa.hi)*3+c])
				p10 := float32(src.pix[(ya.hi*src.width+xa.lo)*3+c])
				p11 := float32(src.pix[(ya.hi*src.width+xa.hi)*3+c])
				top := fma32(xa.w0, p00, xa.w1*p01)
				bottom := fma32(xa.w0, p10, xa.w1*p11)
				value := fma32(ya.w0, top, ya.w1*bottom)
				dst.pix[(y*targetW+x)*3+c] = uint8(math.RoundToEven(float64(value)))
			}
		}
	}
	return dst
}

func fma32(a, b, addend float32) float32 {
	// The publisher's ARM64 vector kernel fuses the first product into the
	// already-rounded second product. Evaluate in float64 to avoid an
	// intermediate float32 rounding of the fused product.
	return float32(math.FMA(float64(a), float64(b), float64(addend)))
}

func bilinearAxis(sourceSize, targetSize int) []resizeAxis {
	scale := float32(sourceSize) / float32(targetSize)
	out := make([]resizeAxis, targetSize)
	for i := range out {
		center := (float32(i) + 0.5) * scale
		coordinate := center - 0.5
		if coordinate < 0 {
			coordinate = 0
		}
		lo := int(coordinate)
		hi := min(lo+1, sourceSize-1)
		w1 := coordinate - float32(lo)
		out[i] = resizeAxis{lo: lo, hi: hi, w0: 1 - w1, w1: w1}
	}
	return out
}

func patchifyCrops(crops []rgbImage) []float32 {
	const patch = 14
	total := 0
	for _, crop := range crops {
		total += (crop.height / patch) * (crop.width / patch) * patch * patch * 3
	}
	out := make([]float32, total)
	offset := 0
	for _, crop := range crops {
		gridW := crop.width / patch
		nPatches := (crop.height / patch) * gridW
		for patchY := range crop.height / patch {
			for patchX := range gridW {
				dst := out[offset+(patchY*gridW+patchX)*patch*patch*3:]
				for y := range patch {
					for x := range patch {
						src := ((patchY*patch+y)*crop.width + patchX*patch + x) * 3
						dstAt := (y*patch + x) * 3
						for c := range 3 {
							dst[dstAt+c] = float32(crop.pix[src+c])
						}
					}
				}
			}
		}
		offset += nPatches * patch * patch * 3
	}
	return out
}

func poolWindows(idx []int32, height, width, pool int) ([]int32, [2]int) {
	hPad := (pool - height%pool) % pool
	wPad := (pool - width%pool) % pool
	hBefore, wBefore := hPad/2, wPad/2
	outH, outW := (height+hPad)/pool, (width+wPad)/pool
	out := make([]int32, outH*outW*pool*pool)
	for oh := range outH {
		for ow := range outW {
			window := out[(oh*outW+ow)*pool*pool:]
			for py := range pool {
				for px := range pool {
					y := oh*pool + py - hBefore
					x := ow*pool + px - wBefore
					value := int32(-1)
					if y >= 0 && y < height && x >= 0 && x < width {
						value = idx[y*width+x]
					}
					window[py*pool+px] = value
				}
			}
		}
	}
	return out, [2]int{outH * outW, pool * pool}
}

func selectTiling(height, width, tile, maxCrops int) [2]int {
	// Python sorts by (crop count, rows), then takes the first extremum.
	// Enumerating area and then rows produces precisely that order.
	var down, up [2]int
	var downScale, upScale float32
	allBelow := true
	for area := 1; area <= maxCrops; area++ {
		for rows := 1; rows <= maxCrops; rows++ {
			if area%rows != 0 {
				continue
			}
			cols := area / rows
			if cols > maxCrops {
				continue
			}
			scale := min(float32(rows*tile)/float32(height), float32(cols*tile)/float32(width))
			if scale < 1 {
				if down == [2]int{} || scale > downScale {
					down, downScale = [2]int{rows, cols}, scale
				}
				continue
			}
			allBelow = false
			if up == [2]int{} || scale < upScale {
				up, upScale = [2]int{rows, cols}, scale
			}
		}
	}
	if allBelow {
		return down
	}
	return up
}

const (
	molmo3CropSize    = 378
	molmo3PatchSize   = 14
	molmo3Grid        = molmo3CropSize / molmo3PatchSize
	molmo3Patches     = molmo3Grid * molmo3Grid
	molmo3Overlap     = 4
	molmo3ImagePool   = 2
	molmo3PatchValues = molmo3PatchSize * molmo3PatchSize * 3
)

type molmo3ImageLayout struct {
	mapping         []int32
	mappingShape    [2]int
	tiling          [2]int
	resizedHW       [2]int
	window          int
	tokenPooling    []int32
	patchPosIDs     []int32
	numGlobalTokens int
	grid            [4]int
}

func makeMolmo3ImageLayout(height, width, maxCrops int) molmo3ImageLayout {
	margin := 2 * molmo3Overlap * molmo3PatchSize
	window := (molmo3Grid - 2*molmo3Overlap) * molmo3PatchSize
	tiling := selectTiling(height-margin, width-margin, window, maxCrops)
	rows, cols := tiling[0], tiling[1]
	crops := make([][]int32, rows*cols)
	for i := range rows {
		for j := range cols {
			crop := make([]int32, molmo3Patches)
			for p := range crop {
				crop[p] = int32((i*cols+j)*molmo3Patches + p)
			}
			for y := range molmo3Grid {
				for x := range molmo3Grid {
					if (i != 0 && y < molmo3Overlap) ||
						(j != 0 && x < molmo3Overlap) ||
						(i != rows-1 && y >= molmo3Grid-molmo3Overlap) ||
						(j != cols-1 && x >= molmo3Grid-molmo3Overlap) {
						crop[y*molmo3Grid+x] = -1
					}
				}
			}
			crops[i*cols+j] = crop
		}
	}

	resizedH, resizedW := rows*window+margin, cols*window+margin
	mappingH, mappingW := resizedH/molmo3PatchSize, resizedW/molmo3PatchSize
	mapping := make([]int32, 0, mappingH*mappingW)
	for i := range rows {
		for y := range molmo3Grid {
			for j := range cols {
				crop := crops[i*cols+j]
				for x := range molmo3Grid {
					if value := crop[y*molmo3Grid+x]; value >= 0 {
						mapping = append(mapping, value+molmo3Patches)
					}
				}
			}
		}
	}

	globalIdx := make([]int32, molmo3Patches)
	for i := range globalIdx {
		globalIdx[i] = int32(i)
	}
	globalPooling, _ := poolWindows(globalIdx, molmo3Grid, molmo3Grid, molmo3ImagePool)
	highPooling, _ := poolWindows(mapping, mappingH, mappingW, molmo3ImagePool)
	tokenPooling := append(globalPooling, highPooling...)

	positions := make([]int32, (1+len(crops))*molmo3Patches*3)
	for p := range molmo3Patches {
		positions[p*3+1] = int32(p / molmo3Grid)
		positions[p*3+2] = int32(p % molmo3Grid)
	}
	for i, value := range mapping {
		crop, patch := int(value)/molmo3Patches, int(value)%molmo3Patches
		at := (crop*molmo3Patches + patch) * 3
		positions[at] = 1
		positions[at+1] = int32(i / mappingW)
		positions[at+2] = int32(i % mappingW)
	}
	nGlobal := (molmo3Grid + molmo3ImagePool - 1) / molmo3ImagePool
	gridH := (mappingH + molmo3ImagePool - 1) / molmo3ImagePool
	gridW := (mappingW + molmo3ImagePool - 1) / molmo3ImagePool
	return molmo3ImageLayout{
		mapping: mapping, mappingShape: [2]int{mappingH, mappingW},
		tiling: tiling, resizedHW: [2]int{resizedH, resizedW}, window: window,
		tokenPooling: tokenPooling, patchPosIDs: positions,
		numGlobalTokens: nGlobal * nGlobal, grid: [4]int{nGlobal, nGlobal, gridH, gridW},
	}
}

// ImageTokenCount returns the still-image expansion length without decoding pixels.
func ImageTokenCount(data []byte, maxCrops int) (int, error) {
	metadata, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return 0, fmt.Errorf("molmo3: decode image: %w", err)
	}
	width, height := metadata.Width, metadata.Height
	if err := validateImageDimensions(width, height); err != nil {
		return 0, err
	}
	if format == "gif" {
		var ok bool
		_, width, height, ok = gifFirstFrame(data)
		if !ok {
			return 0, fmt.Errorf("molmo3: decode image: invalid GIF frame descriptor")
		}
		if err := validateImageDimensions(width, height); err != nil {
			return 0, err
		}
	}
	if maxCrops <= 0 {
		return 0, fmt.Errorf("molmo3: max crops must be positive, got %d", maxCrops)
	}
	layout := makeMolmo3ImageLayout(height, width, maxCrops)
	return 1 + layout.numGlobalTokens + 2 + layout.grid[2]*(layout.grid[3]+1) + 1, nil
}

func convertMolmo3RGB(src image.Image) (rgbImage, error) {
	if src == nil {
		return rgbImage{}, fmt.Errorf("molmo3: nil image")
	}
	bounds := src.Bounds()
	width, height := bounds.Dx(), bounds.Dy()
	if width <= 0 || height <= 0 {
		return rgbImage{}, fmt.Errorf("molmo3: invalid image size %dx%d", width, height)
	}
	maxInt := int(^uint(0) >> 1)
	if width > maxInt/3 || height > maxInt/(width*3) {
		return rgbImage{}, fmt.Errorf("molmo3: image size %dx%d overflows address space", width, height)
	}
	out := rgbImage{width: width, height: height, pix: make([]uint8, width*height*3)}
	if img, ok := src.(*image.NRGBA); ok {
		for y := range height {
			row := img.PixOffset(bounds.Min.X, bounds.Min.Y+y)
			for x := range width {
				copy(out.pix[(y*width+x)*3:], img.Pix[row+x*4:row+x*4+3])
			}
		}
		return out, nil
	}
	for y := range height {
		for x := range width {
			pixel := color.NRGBAModel.Convert(src.At(bounds.Min.X+x, bounds.Min.Y+y)).(color.NRGBA)
			copy(out.pix[(y*width+x)*3:], []uint8{pixel.R, pixel.G, pixel.B})
		}
	}
	return out, nil
}

// decodeImage preserves the palette RGB of transparent GIF pixels.
func decodeImage(data []byte, format string) (image.Image, error) {
	if format == "gif" {
		return gif.Decode(bytes.NewReader(gifWithOpaquePalette(data)))
	}
	decoded, _, err := image.Decode(bytes.NewReader(data))
	return decoded, err
}

func gifFirstFrame(data []byte) (control, width, height int, ok bool) {
	control = -1
	if len(data) < 13 {
		return
	}
	i := 13
	if data[10]&0x80 != 0 {
		i += 3 * (1 << (uint(data[10]&7) + 1))
	}
	for i < len(data) {
		switch data[i] {
		case 0x21:
			if len(data)-i < 2 {
				return
			}
			label := data[i+1]
			i += 2
			if label == 0xf9 && len(data)-i >= 6 && data[i] == 4 {
				control = i + 1
			}
			for {
				if i >= len(data) {
					return
				}
				size := int(data[i])
				i++
				if size == 0 {
					break
				}
				if size > len(data)-i {
					return
				}
				i += size
			}
		case 0x2c:
			if len(data)-i < 10 {
				return
			}
			return control, int(binary.LittleEndian.Uint16(data[i+5 : i+7])), int(binary.LittleEndian.Uint16(data[i+7 : i+9])), true
		default:
			return
		}
	}
	return
}

func gifWithOpaquePalette(data []byte) []byte {
	control, _, _, ok := gifFirstFrame(data)
	if ok && control >= 0 && data[control]&1 != 0 {
		cloned := bytes.Clone(data)
		cloned[control] &^= 1
		return cloned
	}
	return data
}

const maxSourceImagePixels = 64 << 20

func validateImageDimensions(width, height int) error {
	if width <= 0 || height <= 0 || width > maxSourceImagePixels/height {
		return fmt.Errorf("molmo3: image dimensions %dx%d exceed the 64-megapixel limit", width, height)
	}
	return nil
}

// ProcessImageBytes checks dimensions before decoding and processing pixels.
func ProcessImageBytes(data []byte, maxCrops int) (*ImageProcessorResult, error) {
	metadata, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("molmo3: decode image: %w", err)
	}
	if err := validateImageDimensions(metadata.Width, metadata.Height); err != nil {
		return nil, err
	}
	decoded, err := decodeImage(data, format)
	if err != nil {
		return nil, fmt.Errorf("molmo3: decode image: %w", err)
	}
	return ProcessImage(decoded, maxCrops)
}

// ProcessImage converts and tiles one image using the Molmo 3 publisher layout.
func ProcessImage(src image.Image, maxCrops int) (*ImageProcessorResult, error) {
	if maxCrops <= 0 {
		return nil, fmt.Errorf("molmo3: max crops must be positive, got %d", maxCrops)
	}
	rgb, err := convertMolmo3RGB(src)
	if err != nil {
		return nil, err
	}
	layout := makeMolmo3ImageLayout(rgb.height, rgb.width, maxCrops)
	resized := resizeBilinear(rgb, layout.resizedHW[0], layout.resizedHW[1])
	crops := make([]rgbImage, 1, 1+layout.tiling[0]*layout.tiling[1])
	crops[0] = resizeBilinear(rgb, molmo3CropSize, molmo3CropSize)
	for i := range layout.tiling[0] {
		for j := range layout.tiling[1] {
			crop := rgbImage{width: molmo3CropSize, height: molmo3CropSize, pix: make([]uint8, molmo3CropSize*molmo3CropSize*3)}
			for y := range molmo3CropSize {
				srcAt := ((i*layout.window+y)*resized.width + j*layout.window) * 3
				copy(crop.pix[y*molmo3CropSize*3:(y+1)*molmo3CropSize*3], resized.pix[srcAt:srcAt+molmo3CropSize*3])
			}
			crops = append(crops, crop)
		}
	}
	cropCount := len(crops)
	return &ImageProcessorResult{
		OriginalWidth: rgb.width, OriginalHeight: rgb.height,
		Mapping: layout.mapping, MappingShape: layout.mappingShape,
		Pixels: patchifyCrops(crops), PixelShape: [3]int{cropCount, molmo3Patches, molmo3PatchValues},
		TokenPooling: layout.tokenPooling, TokenPoolingShape: [2]int{len(layout.tokenPooling) / 4, 4},
		PatchPosIDs: layout.patchPosIDs, PatchPosShape: [3]int{cropCount, molmo3Patches, 3},
		NumGlobalTokens: layout.numGlobalTokens, Grid: layout.grid,
	}, nil
}
