package molmo3

import (
	"bytes"
	"encoding/hex"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"slices"
	"testing"
)

const transparentGIFHex = "47494638396101000100810000d2214d00000000000000000021f90401000000002c000000000100010000080400010404003b"

func transparentGIF(t *testing.T, localPalette bool) []byte {
	t.Helper()
	data, err := hex.DecodeString(transparentGIFHex)
	if err != nil {
		t.Fatal(err)
	}
	if !localPalette {
		return data
	}
	local := append([]byte(nil), data[:13]...)
	local[10] &^= 0x80
	local = append(local, data[25:43]...)
	local[len(local)-1] = 0x81
	local = append(local, data[13:25]...)
	return append(local, data[43:]...)
}

func TestProcessImageBytesTransparentGIFRGB(t *testing.T) {
	for _, local := range []bool{false, true} {
		name := "global palette"
		if local {
			name = "local palette"
		}
		t.Run(name, func(t *testing.T) {
			processed, err := ProcessImageBytes(transparentGIF(t, local), DefaultMaxCrops)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(processed.Pixels[:3], []float32{210, 33, 77}) {
				t.Fatalf("transparent pixel RGB = %v, want [210 33 77]", processed.Pixels[:3])
			}
		})
	}
}

func TestProcessImageBytesOpaqueGIFRGB(t *testing.T) {
	data := transparentGIF(t, false)
	data[28] &^= 1
	original := slices.Clone(data)
	processed, err := ProcessImageBytes(data, DefaultMaxCrops)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(processed.Pixels[:3], []float32{210, 33, 77}) || !slices.Equal(data, original) {
		t.Fatalf("opaque GIF RGB = %v, original bytes preserved = %t", processed.Pixels[:3], slices.Equal(data, original))
	}
}

func TestImageDimensionOverflow(t *testing.T) {
	width := int(^uint32(0))
	if err := validateImageDimensions(width, width); err == nil {
		t.Fatal("image dimensions whose pixel count overflows accepted")
	}
}

func TestProcessImageMatchesReferenceLayout(t *testing.T) {
	tiny := image.NewNRGBA(image.Rect(0, 0, 2, 3))
	colors := [3][2]color.NRGBA{
		{{R: 10, G: 20, B: 30, A: 255}, {R: 210, G: 50, B: 80, A: 255}},
		{{R: 30, G: 200, B: 40, A: 255}, {R: 40, G: 50, B: 220, A: 255}},
		{{R: 255, G: 255, B: 255, A: 255}, {A: 255}},
	}
	for y, row := range colors {
		for x, c := range row {
			tiny.SetNRGBA(x, y, c)
		}
	}
	wide := image.NewNRGBA(image.Rect(0, 0, 1024, 600))
	draw.Draw(wide, wide.Bounds(), image.NewUniform(color.NRGBA{R: 210, G: 33, B: 77, A: 255}), image.Point{}, draw.Src)

	for _, tc := range []struct {
		name      string
		image     image.Image
		shape     [3]int
		poolCount int
		lastPool  []int32
		lastPos   []int32
		pixels    []float32
		tokens    int
	}{
		{"tiny", tiny, [3]int{2, 729, 588}, 392, []int32{1457, -1, -1, -1}, []int32{1, 26, 26}, []float32{10, 10, 10, 30, 0}, 410},
		{"wide", wide, [3]int{9, 729, 588}, 1162, []int32{6532, 6533, 6559, 6560}, []int32{1, 45, 83}, []float32{210, 210, 210, 77, 210}, 1189},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ProcessImage(tc.image, DefaultMaxCrops)
			if err != nil {
				t.Fatal(err)
			}
			if got.PixelShape != tc.shape || got.TokenPoolingShape != [2]int{tc.poolCount, 4} {
				t.Fatalf("shapes = %v, %v, want %v, [%d 4]", got.PixelShape, got.TokenPoolingShape, tc.shape, tc.poolCount)
			}
			for at, want := range map[int][]int32{
				0: {0, 1, 27, 28}, 195: {728, -1, -1, -1}, 196: {729, 730, 756, 757},
			} {
				if actual := got.TokenPooling[at*4 : at*4+4]; !slices.Equal(actual, want) {
					t.Errorf("pool %d = %v, want %v", at, actual, want)
				}
			}
			if actual := got.TokenPooling[len(got.TokenPooling)-4:]; !slices.Equal(actual, tc.lastPool) {
				t.Errorf("last pool = %v, want %v", actual, tc.lastPool)
			}
			if actual := got.PatchPosIDs[len(got.PatchPosIDs)-3:]; !slices.Equal(actual, tc.lastPos) {
				t.Errorf("last position = %v, want %v", actual, tc.lastPos)
			}
			var sampled []float32
			for _, at := range []int{0, 3, 42, 587} {
				sampled = append(sampled, got.Pixels[at])
			}
			sampled = append(sampled, got.Pixels[len(got.Pixels)-588])
			if !slices.Equal(sampled, tc.pixels) {
				t.Errorf("pixel samples = %v, want %v", sampled, tc.pixels)
			}
			var encoded bytes.Buffer
			if err := png.Encode(&encoded, tc.image); err != nil {
				t.Fatal(err)
			}
			count, err := ImageTokenCount(encoded.Bytes(), DefaultMaxCrops)
			if err != nil || count != tc.tokens {
				t.Errorf("token count = %d, %v, want %d", count, err, tc.tokens)
			}
		})
	}
}
