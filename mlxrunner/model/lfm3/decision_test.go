package lfm3

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/png"
	"strings"
	"testing"
)

func TestCapImagePixels(t *testing.T) {
	encode := func(w, h int) []byte {
		var b bytes.Buffer
		if err := png.Encode(&b, image.NewNRGBA(image.Rect(0, 0, w, h))); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}

	small := encode(40, 30)
	got, err := CapImagePixels(small, 1200)
	if err != nil || !bytes.Equal(got, small) {
		t.Fatalf("in-limit image: err = %v, returned as is = %v", err, bytes.Equal(got, small))
	}

	got, err = CapImagePixels(encode(100, 50), 1250)
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(got))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Width != 50 || cfg.Height != 25 {
		t.Fatalf("capped to %dx%d; want 50x25", cfg.Width, cfg.Height)
	}

	var ihdr [13]byte
	binary.BigEndian.PutUint32(ihdr[0:], 20000)
	binary.BigEndian.PutUint32(ihdr[4:], 20000)
	ihdr[8], ihdr[9] = 8, 6
	chunk := append([]byte("IHDR"), ihdr[:]...)
	bomb := append([]byte("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d"), chunk...)
	bomb = binary.BigEndian.AppendUint32(bomb, crc32.ChecksumIEEE(chunk))
	if _, err := CapImagePixels(bomb, 1200); err == nil || !strings.Contains(err.Error(), "limit") {
		t.Fatalf("oversized header: err = %v; want the pixel-limit error", err)
	}
}
