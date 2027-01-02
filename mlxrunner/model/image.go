package model

import (
	"bytes"
	"fmt"
	"image"
)

// MaxImagePixels is the largest image accepted (8192×8192).
const MaxImagePixels = 64 << 20

// MaxImageAspectRatio is the most elongated image accepted. Resizing a very
// thin image costs far more memory than its pixel count suggests.
const MaxImageAspectRatio = 200

// DecodeImageConfig reads an image's header and rejects it if its
// dimensions are out of bounds.
func DecodeImageConfig(data []byte) (image.Config, error) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return image.Config{}, fmt.Errorf("decode image: %w", err)
	}
	if err := checkImageDimensions(cfg.Width, cfg.Height); err != nil {
		return image.Config{}, err
	}
	return cfg, nil
}

// DecodeImage checks the header before decoding, so an image that declares
// huge dimensions is rejected without allocating for them.
func DecodeImage(data []byte) (image.Image, error) {
	if _, err := DecodeImageConfig(data); err != nil {
		return nil, err
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode image: %w", err)
	}
	// A GIF's first frame can differ in size from its header.
	b := img.Bounds()
	if err := checkImageDimensions(b.Dx(), b.Dy()); err != nil {
		return nil, err
	}
	return img, nil
}

func checkImageDimensions(width, height int) error {
	if width <= 0 || height <= 0 {
		return fmt.Errorf("invalid image dimensions %dx%d", width, height)
	}
	if width > MaxImagePixels/height {
		return fmt.Errorf("image dimensions %dx%d exceed the %d-pixel limit", width, height, MaxImagePixels)
	}
	if max(width, height) > MaxImageAspectRatio*min(width, height) {
		return fmt.Errorf("image dimensions %dx%d exceed the %d:1 aspect ratio limit", width, height, MaxImageAspectRatio)
	}
	return nil
}
