package model

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"math"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

// pngHeader returns just a PNG signature and an IHDR declaring width×height.
func pngHeader(width, height uint32) []byte {
	var ihdr [13]byte
	binary.BigEndian.PutUint32(ihdr[0:], width)
	binary.BigEndian.PutUint32(ihdr[4:], height)
	ihdr[8], ihdr[9] = 8, 6 // 8-bit RGBA
	var b bytes.Buffer
	b.WriteString("\x89PNG\r\n\x1a\n")
	binary.Write(&b, binary.BigEndian, uint32(len(ihdr)))
	chunk := append([]byte("IHDR"), ihdr[:]...)
	b.Write(chunk)
	binary.Write(&b, binary.BigEndian, crc32.ChecksumIEEE(chunk))
	return b.Bytes()
}

// gifHeader declares a width×height logical screen with no frames.
func gifHeader(width, height uint16) []byte {
	b := []byte("GIF89a")
	b = binary.LittleEndian.AppendUint16(b, width)
	b = binary.LittleEndian.AppendUint16(b, height)
	return append(b, 0, 0, 0, 0x3b)
}

// jpegWithSize encodes a small JPEG and rewrites its SOF0 dimensions.
func jpegWithSize(t *testing.T, width, height uint16) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := jpeg.Encode(&b, image.NewGray(image.Rect(0, 0, 8, 8)), nil); err != nil {
		t.Fatal(err)
	}
	data := b.Bytes()
	i := bytes.Index(data, []byte{0xff, 0xc0})
	if i < 0 {
		t.Fatal("no SOF0 marker")
	}
	binary.BigEndian.PutUint16(data[i+5:], height)
	binary.BigEndian.PutUint16(data[i+7:], width)
	return data
}

// webpVP8XHeader declares a width×height extended-format canvas.
func webpVP8XHeader(width, height uint32) []byte {
	chunk := []byte("VP8X")
	chunk = binary.LittleEndian.AppendUint32(chunk, 10)
	chunk = append(chunk, 0, 0, 0, 0)
	chunk = append(chunk, byte(width-1), byte((width-1)>>8), byte((width-1)>>16))
	chunk = append(chunk, byte(height-1), byte((height-1)>>8), byte((height-1)>>16))
	b := []byte("RIFF")
	b = binary.LittleEndian.AppendUint32(b, uint32(4+len(chunk)))
	b = append(b, "WEBP"...)
	return append(b, chunk...)
}

func TestDecodeImageRejectsOversizedHeaderWithoutDecoding(t *testing.T) {
	cases := map[string][]byte{
		"png 20000x20000":         pngHeader(20000, 20000),
		"png 2^20 square":         pngHeader(1<<20, 1<<20),
		"png 8193x8192":           pngHeader(8193, 8192),
		"gif 65535x65535":         gifHeader(65535, 65535),
		"jpeg 65535x65535":        jpegWithSize(t, 65535, 65535),
		"webp vp8x 16384x16384":   webpVP8XHeader(16384, 16384),
		"png 2^31-1 x 1 (narrow)": pngHeader(math.MaxInt32, 1),
		"png 1x1048576 (tall)":    pngHeader(1, 1<<20),
		"gif 65535x1 (wide)":      gifHeader(65535, 1),
	}
	for name, data := range cases {
		t.Run(name, func(t *testing.T) {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			img, err := DecodeImage(data)
			runtime.ReadMemStats(&after)
			if err == nil {
				t.Fatalf("decoded %v; want a size error", img.Bounds())
			}
			if !strings.Contains(err.Error(), "limit") {
				t.Fatalf("err = %v; want a limit error", err)
			}
			if grew := after.TotalAlloc - before.TotalAlloc; grew > 1<<20 {
				t.Fatalf("rejecting the header allocated %d bytes", grew)
			}
		})
	}
}

func TestDecodeImageRejectsEmptyDimensions(t *testing.T) {
	for name, data := range map[string][]byte{
		"gif 0x0":  gifHeader(0, 0),
		"gif 0x10": gifHeader(0, 10),
		"png 0x10": pngHeader(0, 10),
	} {
		if _, err := DecodeImage(data); err == nil {
			t.Errorf("%s: decoded; want an error", name)
		}
	}
}

func TestCheckImageDimensions(t *testing.T) {
	cases := []struct {
		w, h int
		ok   bool
	}{
		{1, 1, true},
		{8192, 8192, true},
		{8193, 8192, false},
		{8192, 8193, false},
		{200, 1, true},
		{201, 1, false},
		{1, 201, false},
		{115800, 579, true},
		{115801, 579, false},
		{579, 115801, false},
		{0, 1, false},
		{1, 0, false},
		{-1, -1, false},
		{1 << 32, 1 << 32, false},
		{math.MaxInt, math.MaxInt, false},
	}
	for _, c := range cases {
		err := checkImageDimensions(c.w, c.h)
		if (err == nil) != c.ok {
			t.Errorf("checkImageDimensions(%d, %d) = %v; want ok=%v", c.w, c.h, err, c.ok)
		}
	}
}

func TestDecodeImageMatchesImageDecode(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 37, 23))
	for i := range src.Pix {
		src.Pix[i] = byte(i * 31)
	}
	var pngData, jpegData, gifData bytes.Buffer
	if err := png.Encode(&pngData, src); err != nil {
		t.Fatal(err)
	}
	if err := jpeg.Encode(&jpegData, src, nil); err != nil {
		t.Fatal(err)
	}
	frame := image.NewPaletted(image.Rect(2, 3, 6, 8), color.Palette{color.Black, color.White})
	frame.Pix[5] = 1
	if err := gif.EncodeAll(&gifData, &gif.GIF{
		Image: []*image.Paletted{frame}, Delay: []int{0},
		Config: image.Config{ColorModel: frame.Palette, Width: 10, Height: 10},
	}); err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{"png": pngData.Bytes(), "jpeg": jpegData.Bytes(), "gif": gifData.Bytes()} {
		want, _, err := image.Decode(bytes.NewReader(data))
		if err != nil {
			t.Fatalf("%s: image.Decode: %v", name, err)
		}
		got, err := DecodeImage(data)
		if err != nil {
			t.Fatalf("%s: DecodeImage: %v", name, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: DecodeImage result differs from image.Decode", name)
		}
	}
}

// The logical screen passes the header check; the first frame is 300x1.
func TestDecodeImageChecksDecodedFrameShape(t *testing.T) {
	frame := image.NewPaletted(image.Rect(0, 0, 300, 1), color.Palette{color.Black, color.White})
	var b bytes.Buffer
	if err := gif.EncodeAll(&b, &gif.GIF{
		Image: []*image.Paletted{frame}, Delay: []int{0},
		Config: image.Config{ColorModel: frame.Palette, Width: 300, Height: 300},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := DecodeImage(b.Bytes()); err == nil || !strings.Contains(err.Error(), "aspect ratio") {
		t.Fatalf("err = %v; want the aspect-ratio error", err)
	}
}
