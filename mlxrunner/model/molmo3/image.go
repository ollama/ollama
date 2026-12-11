package molmo3

import (
	"image"

	modelmolmo3 "github.com/ollama/ollama/model/molmo3"
)

const (
	molmo3CropSize  = 378
	molmo3PatchSize = 14
	molmo3Patches   = (molmo3CropSize / molmo3PatchSize) * (molmo3CropSize / molmo3PatchSize)
	DefaultMaxCrops = modelmolmo3.DefaultMaxCrops
)

// ImageProcessorResult is the pure-CPU output for one still image.
type ImageProcessorResult = modelmolmo3.ImageProcessorResult

// ProcessImage converts and tiles one image using the Molmo 3 publisher layout.
func ProcessImage(src image.Image, maxCrops int) (*ImageProcessorResult, error) {
	return modelmolmo3.ProcessImage(src, maxCrops)
}
