package molmo3

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"hash/crc32"
	"image"
	"image/png"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/types/errtypes"
)

const transparentPaletteGIF = "47494638396101000100810000d2214d00000000000000000021f90401000000002c000000000100010000080400010404003b"

func TestPrepareMediaRejectsVideo(t *testing.T) {
	loaded, err := newModel(testModelRoot(t, testConfig))
	if err != nil {
		t.Fatal(err)
	}
	_, err = loaded.(*Model).PrepareMedia([]model.Segment{{Kind: "video"}})
	if err == nil || !strings.Contains(err.Error(), "video") {
		t.Fatalf("error = %v, want video rejection", err)
	}
}

func TestImageDimensionBounds(t *testing.T) {
	if err := validateImageDimensions(8192, 8192); err != nil {
		t.Fatalf("64-megapixel image rejected: %v", err)
	}
	if err := validateImageDimensions(8193, 8192); err == nil {
		t.Fatal("oversized image accepted")
	}
	width := int(^uint32(0))
	if err := validateImageDimensions(width, width); err == nil {
		t.Fatal("image dimensions whose pixel count overflows accepted")
	}
}

func TestPrepareMediaRejectsOverContextBeforeDecode(t *testing.T) {
	m := &Model{Config: &Config{TextConfig: TextConfig{MaxPositionEmbeddings: 16384}}, Vision: &Vision{}}
	data := encodePNG(t, image.NewNRGBA(image.Rect(0, 0, 64, 64)))
	segments := make([]model.Segment, 0, 41)
	for range 39 {
		segments = append(segments, model.Segment{Kind: "image", Data: data})
	}
	segments = append(segments, model.Segment{Kind: "image", Data: data[:33]}, model.Segment{Tokens: []int32{1}})
	if _, _, err := image.DecodeConfig(bytes.NewReader(data[:33])); err != nil {
		t.Fatalf("truncated image header is invalid: %v", err)
	}
	_, err := m.PrepareMedia(segments)
	var tooLong errtypes.PromptTooLongError
	if !errors.As(err, &tooLong) || tooLong.ContextLength != 16384 || tooLong.PromptTokens < 16384 || !strings.HasPrefix(err.Error(), "molmo3: input length") {
		t.Fatalf("PrepareMedia error = %v, want a context error before pixel decode", err)
	}
}

func TestPrepareMediaAllowsTotalImagePixels(t *testing.T) {
	m := &Model{Config: &Config{TextConfig: TextConfig{MaxPositionEmbeddings: 16384}}, Vision: &Vision{}}
	header := pngHeader(t, 8192, 8192)
	if config, _, err := image.DecodeConfig(bytes.NewReader(header)); err != nil || config.Width != 8192 || config.Height != 8192 {
		t.Fatalf("large image header = %+v, %v", config, err)
	}
	segments := []model.Segment{{Kind: "image", Data: header}, {Kind: "image", Data: header}, {Tokens: []int32{1}}}
	// Headers only: reaching pixel decoding proves the aggregate area was admitted.
	if _, err := m.PrepareMedia(segments); err == nil || !strings.Contains(err.Error(), "decode image: unexpected EOF") {
		t.Fatalf("PrepareMedia error = %v, want pixel decoding after admitting both headers", err)
	}
}

func TestPrepareMediaPreservesTransparentGIFRGB(t *testing.T) {
	data, err := hex.DecodeString(transparentPaletteGIF)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Config: &Config{TextConfig: TextConfig{MaxPositionEmbeddings: 16384}}, Vision: &Vision{}}
	prepared, err := m.PrepareMedia([]model.Segment{{Kind: "image", Data: data}, {Tokens: []int32{1}}})
	if err != nil {
		t.Fatal(err)
	}
	if got := prepared.Items[0].MediaData[:3]; got[0] != 210 || got[1] != 33 || got[2] != 77 {
		t.Fatalf("transparent pixel RGB = %v, want [210 33 77]", got)
	}
}

func TestPrepareMediaCountsGIFFrameDimensions(t *testing.T) {
	data, err := hex.DecodeString(transparentPaletteGIF)
	if err != nil {
		t.Fatal(err)
	}
	binary.LittleEndian.PutUint16(data[6:8], 1024)
	binary.LittleEndian.PutUint16(data[8:10], 600)
	metadata, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || metadata.Width != 1024 || metadata.Height != 600 {
		t.Fatalf("GIF logical screen = %+v, %v", metadata, err)
	}
	text := make([]int32, 15500)
	for i := range text {
		text[i] = 1
	}
	m := &Model{Config: &Config{TextConfig: TextConfig{MaxPositionEmbeddings: 16384}}, Vision: &Vision{}}
	prepared, err := m.PrepareMedia([]model.Segment{
		{Tokens: text}, {Kind: "image", Data: data}, {Tokens: []int32{1}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := len(prepared.Tokens), len(text)+410+1; got != want {
		t.Fatalf("expanded tokens = %d, want %d", got, want)
	}
}

func pngHeader(t *testing.T, width, height int) []byte {
	t.Helper()
	data := encodePNG(t, image.NewNRGBA(image.Rect(0, 0, 1, 1)))
	header := append([]byte(nil), data[:33]...)
	binary.BigEndian.PutUint32(header[16:20], uint32(width))
	binary.BigEndian.PutUint32(header[20:24], uint32(height))
	binary.BigEndian.PutUint32(header[29:33], crc32.ChecksumIEEE(header[12:29]))
	return header
}

func encodePNG(t *testing.T, img image.Image) []byte {
	t.Helper()
	var out bytes.Buffer
	if err := png.Encode(&out, img); err != nil {
		t.Fatal(err)
	}
	return out.Bytes()
}
