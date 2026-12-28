package nemochonk

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlxrunner/model"
)

func testVisionConfig() *visionConfig {
	return &visionConfig{ImageToken: 10, BreakToken: 12, EndToken: 13, Channels: 3, Patch: 14, Merge: 2, MaxImageSize: 1540}
}

// The values are cv2.resize(..., interpolation=cv2.INTER_AREA) on float32.
func TestResizeArea(t *testing.T) {
	for _, c := range []struct {
		w, h, width, height int
		want                []float32
	}{
		{7, 5, 3, 2, []float32{99.3429, 134.543, 147.8, 120.6, 139.343, 136.143}},
		{6, 4, 3, 2, []float32{67.25, 154.25, 113.25, 134.25, 145.25, 156.25}},
		{3, 2, 7, 5, []float32{
			0, 0, 24.6667, 37, 49.3333, 74, 74, 0, 0, 24.6667, 37, 49.3333, 74, 74, 45.5, 45.5, 74.5, 89, 103.5, 132.5, 132.5,
			91, 91, 124.333, 141, 157.667, 191, 191, 91, 91, 124.333, 141, 157.667, 191, 191,
		}},
		{7, 2, 3, 5, []float32{
			21.1429, 100.429, 179.714, 21.1429, 100.429, 179.714, 70.3571, 163.571, 128.786, 119.571, 226.714, 77.8571, 119.571, 226.714, 77.8571,
		}},
	} {
		img := image.NewGray(image.Rect(0, 0, c.w, c.h))
		for y := range c.h {
			for x := range c.w {
				img.SetGray(x, y, color.Gray{Y: uint8((37*x + 91*y + 13*x*y) % 256)})
			}
		}
		got := resizeArea(img, c.width, c.height)
		for i, want := range c.want {
			if math.Abs(float64(got[3*i]-want)) > 1e-3 {
				t.Errorf("%dx%d to %dx%d: pixel %d = %v, want %v", c.w, c.h, c.width, c.height, i, got[3*i], want)
			}
		}
	}
}

func TestImageSize(t *testing.T) {
	for _, c := range []struct {
		width, height int
		want          imageGrid
	}{
		{1, 1, imageGrid{1, 1}},
		{28, 29, imageGrid{2, 1}},
		{640, 427, imageGrid{16, 23}},
		{1540, 1540, imageGrid{55, 55}},
		{3000, 2000, imageGrid{37, 55}},
		{4000, 1, imageGrid{1, 55}},
	} {
		if got := testVisionConfig().imageSize(c.width, c.height); got != c.want {
			t.Errorf("%dx%d: grid %v, want %v", c.width, c.height, got, c.want)
		}
	}
}

func TestPrepareMedia(t *testing.T) {
	var data bytes.Buffer
	if err := png.Encode(&data, image.NewRGBA(image.Rect(0, 0, 56, 40))); err != nil {
		t.Fatal(err)
	}
	m := &Model{Vision: &visionEncoder{cfg: testVisionConfig()}}
	got, err := m.PrepareMedia([]model.Segment{{Tokens: []int32{1, 3}}, {Kind: "image", Data: data.Bytes()}, {Tokens: []int32{4}}})
	if err != nil {
		t.Fatal(err)
	}
	if want := []int32{1, 3, 10, 10, 12, 10, 10, 13, 4}; !slices.Equal(got.Tokens, want) {
		t.Errorf("tokens %v, want %v", got.Tokens, want)
	}
	item := got.Items[0]
	if item.Range != [2]int{2, 8} || !slices.Equal(item.Dims, []int{16, 588}) || len(item.MediaData) != 16*588 {
		t.Errorf("range %v, dims %v, %d values", item.Range, item.Dims, len(item.MediaData))
	}
	// A transparent image is white.
	if want := (1 - imageMean[0]) / imageStd[0]; math.Abs(float64(item.MediaData[0]-want)) > 1e-6 {
		t.Errorf("first value %v, want %v", item.MediaData[0], want)
	}
	if _, err := (&Model{}).PrepareMedia([]model.Segment{{Kind: "image", Data: data.Bytes()}}); err == nil {
		t.Error("image accepted without a vision encoder")
	}
}
