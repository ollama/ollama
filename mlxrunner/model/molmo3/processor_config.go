package molmo3

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"

	modelmolmo3 "github.com/ollama/ollama/model/molmo3"
)

const (
	molmo3CropSize  = 378
	molmo3PatchSize = 14
)

type processorConfig struct {
	ImageProcessor struct {
		DoConvertRGB   bool      `json:"do_convert_rgb"`
		DoNormalize    bool      `json:"do_normalize"`
		DoRescale      bool      `json:"do_rescale"`
		DoResize       bool      `json:"do_resize"`
		ImageMean      []float32 `json:"image_mean"`
		ImageStd       []float32 `json:"image_std"`
		MaxCrops       int       `json:"max_crops"`
		OverlapMargins []int     `json:"overlap_margins"`
		PatchSize      int       `json:"patch_size"`
		PoolingSize    []int     `json:"pooling_size"`
		Resample       int       `json:"resample"`
		RescaleFactor  float64   `json:"rescale_factor"`
		Size           struct {
			Height int `json:"height"`
			Width  int `json:"width"`
		} `json:"size"`
	} `json:"image_processor"`
}

func validateProcessorConfig(data []byte) error {
	var cfg processorConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return fmt.Errorf("parse processor config: %w", err)
	}
	image := cfg.ImageProcessor
	if !image.DoConvertRGB || !image.DoNormalize || !image.DoRescale || !image.DoResize {
		return fmt.Errorf("unsupported processor conversion, normalization, rescale, or resize setting")
	}
	if !slices.Equal(image.ImageMean, []float32{0.5, 0.5, 0.5}) || !slices.Equal(image.ImageStd, []float32{0.5, 0.5, 0.5}) {
		return fmt.Errorf("unsupported image_mean or image_std")
	}
	if image.MaxCrops != modelmolmo3.DefaultMaxCrops {
		return fmt.Errorf("unsupported max_crops %d", image.MaxCrops)
	}
	if !slices.Equal(image.OverlapMargins, []int{4, 4}) {
		return fmt.Errorf("unsupported overlap_margins %v", image.OverlapMargins)
	}
	if image.PatchSize != molmo3PatchSize {
		return fmt.Errorf("unsupported patch_size %d", image.PatchSize)
	}
	if !slices.Equal(image.PoolingSize, []int{2, 2}) {
		return fmt.Errorf("unsupported pooling_size %v", image.PoolingSize)
	}
	if image.Resample != 2 {
		return fmt.Errorf("unsupported resample %d", image.Resample)
	}
	if math.Abs(image.RescaleFactor-1.0/255) > 1e-12 {
		return fmt.Errorf("unsupported rescale_factor %g", image.RescaleFactor)
	}
	if image.Size.Height != molmo3CropSize || image.Size.Width != molmo3CropSize {
		return fmt.Errorf("unsupported crop size %dx%d", image.Size.Height, image.Size.Width)
	}
	return nil
}
