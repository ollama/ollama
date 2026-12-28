// Package nemochonk shares the vision format between import and inference.
package nemochonk

import (
	"fmt"
	"image"
	"image/color"
	"math"
)

type VisionConfig struct {
	ImageToken   int32   `json:"image_token_id"`
	BreakToken   int32   `json:"image_break_token_id"`
	EndToken     int32   `json:"image_end_token_id"`
	Width        int     `json:"hidden_size"`
	Layers       int     `json:"num_hidden_layers"`
	Heads        int     `json:"num_attention_heads"`
	Channels     int     `json:"num_channels"`
	Patch        int     `json:"patch_size"`
	Merge        int     `json:"spatial_merge_size"`
	MaxImageSize int     `json:"max_image_size"`
	RopeTheta    float64 `json:"rope_theta"`
	Projector    string  `json:"mm_projector_id"`
	PreNorm      bool    `json:"add_pre_mm_projector_layer_norm"`
	AdapterBias  bool    `json:"adapter_bias"`
	TanhGELU     bool    `json:"projector_gelu_tanh_approximate"`
}

func (c *VisionConfig) Validate(vocab int32) error {
	if c.Width <= 0 || c.Layers <= 0 || c.Heads <= 0 || c.Width%c.Heads != 0 || (c.Width/c.Heads)%4 != 0 ||
		c.Patch <= 0 || c.Merge <= 0 || c.MaxImageSize <= 0 || c.RopeTheta <= 0 {
		return fmt.Errorf("nemochonk: invalid vision dimensions")
	}
	if c.Channels != 3 || c.Projector != "patch_merge" || !c.PreNorm || c.AdapterBias {
		return fmt.Errorf("nemochonk: unsupported vision config %+v", *c)
	}
	for _, id := range []int32{c.ImageToken, c.BreakToken, c.EndToken} {
		if id <= 0 || id >= vocab {
			return fmt.Errorf("nemochonk: image token %d is outside the vocabulary", id)
		}
	}
	return nil
}

// ImageGrid returns the grid that covers an image once its longer side fits
// the maximum image size.
func (c *VisionConfig) ImageGrid(width, height int) (rows, cols int) {
	ratio := max(float64(height)/float64(c.MaxImageSize), float64(width)/float64(c.MaxImageSize))
	if ratio > 1 {
		width = max(int(math.RoundToEven(float64(width)/ratio)), 1)
		height = max(int(math.RoundToEven(float64(height)/ratio)), 1)
	}
	side := c.Patch * c.Merge
	return (height-1)/side + 1, (width-1)/side + 1
}

// RGB composites a pixel over white before resizing, as mistral_common does.
func RGB(pixel color.Color) [3]uint8 {
	p := color.NRGBAModel.Convert(pixel).(color.NRGBA)
	rgb := [3]uint8{p.R, p.G, p.B}
	if p.A != 255 {
		a := int(p.A)
		for i, v := range rgb {
			rgb[i] = uint8((int(v)*a + 255*(255-a) + 127) / 255)
		}
	}
	return rgb
}

func OnWhite(src image.Image) *image.RGBA {
	b := src.Bounds()
	dst := image.NewRGBA(b)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			rgb := RGB(src.At(x, y))
			dst.SetRGBA(x, y, color.RGBA{R: rgb[0], G: rgb[1], B: rgb[2], A: 255})
		}
	}
	return dst
}
