package glimmer

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/png"
	"runtime"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlxrunner/model"
)

func testVisionModel() *Model {
	return &Model{
		VisionEncoder: &VisionEncoder{},
		Config: &Config{
			HasVision:              true,
			PatchTokenID:           7,
			ImageStartTokenID:      8,
			ImageEndTokenID:        9,
			VisionPatchSize:        14,
			VisionPatchTemporal:    1,
			VisionDownsampleFactor: 2,
		},
	}
}

func testPNG(t *testing.T, w, h int) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewNRGBA(image.Rect(0, 0, w, h))); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestPrepareMediaSplicesExpansion(t *testing.T) {
	m := testVisionModel()
	prepared, err := m.PrepareMedia([]model.Segment{
		{Tokens: []int32{1, 2}},
		{Kind: "image", Data: testPNG(t, 56, 56)},
		{Tokens: []int32{3}},
	})
	if err != nil {
		t.Fatal(err)
	}

	// 56x56 at patch stride 28 (14*2) is a 2x2 downsampled grid: 4 output
	// tokens over a 4x4 patch grid.
	wantTokens := []int32{1, 2, 8, 7, 7, 7, 7, 9, 3}
	if len(prepared.Tokens) != len(wantTokens) {
		t.Fatalf("tokens = %v, want %v", prepared.Tokens, wantTokens)
	}
	for i, tok := range wantTokens {
		if prepared.Tokens[i] != tok {
			t.Fatalf("tokens = %v, want %v", prepared.Tokens, wantTokens)
		}
	}

	if len(prepared.Items) != 1 {
		t.Fatalf("items = %d, want 1", len(prepared.Items))
	}
	item := prepared.Items[0]
	if item.Range != [2]int{2, 8} {
		t.Fatalf("range = %v, want [2 8]", item.Range)
	}
	if item.Source != 1 {
		t.Fatalf("source = %d, want 1", item.Source)
	}
	if !item.Causal {
		t.Fatal("expected causal expansion")
	}

	geom := item.Opaque.(preparedImage)
	if geom.gridH != 4 || geom.gridW != 4 || geom.outputTokens != 4 {
		t.Fatalf("geometry = %+v, want 4x4 grid with 4 output tokens", geom)
	}
	want := 1
	for _, d := range item.Dims {
		want *= d
	}
	if len(item.MediaData) != want {
		t.Fatalf("media data length %d does not match dims %v", len(item.MediaData), item.Dims)
	}
}

func TestPrepareMediaRejectsUnsupportedKind(t *testing.T) {
	m := testVisionModel()
	_, err := m.PrepareMedia([]model.Segment{{Kind: "audio", Data: []byte{1}}})
	if err == nil {
		t.Fatal("expected error for audio input")
	}

	text := &Model{Config: &Config{}}
	_, err = text.PrepareMedia([]model.Segment{{Kind: "image", Data: []byte{1}}})
	if err == nil {
		t.Fatal("expected error for text-only model")
	}
}

func TestPrepareMediaRejectsOversizedImage(t *testing.T) {
	var ihdr [13]byte
	binary.BigEndian.PutUint32(ihdr[0:], 20000)
	binary.BigEndian.PutUint32(ihdr[4:], 20000)
	ihdr[8], ihdr[9] = 8, 6
	chunk := append([]byte("IHDR"), ihdr[:]...)
	bomb := append([]byte("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d"), chunk...)
	bomb = binary.BigEndian.AppendUint32(bomb, crc32.ChecksumIEEE(chunk))

	// A uniform image survives resizing exactly, so every value is known.
	gray := image.NewNRGBA(image.Rect(0, 0, 56, 56))
	for i := range gray.Pix {
		gray.Pix[i] = 51
	}
	var normal bytes.Buffer
	if err := png.Encode(&normal, gray); err != nil {
		t.Fatal(err)
	}

	m := testVisionModel()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	_, err := m.PrepareMedia([]model.Segment{
		{Tokens: []int32{1}},
		{Kind: "image", Data: normal.Bytes()},
		{Kind: "image", Data: bomb},
		{Tokens: []int32{2}},
	})
	runtime.ReadMemStats(&after)
	if err == nil || !strings.Contains(err.Error(), "exceed the 67108864-pixel limit") {
		t.Fatalf("err = %v; want the pixel-limit error", err)
	}
	if grew := after.TotalAlloc - before.TotalAlloc; grew > 64<<20 {
		t.Fatalf("rejected request allocated %d bytes", grew)
	}

	// About 4 KB; resizing it allocated over 1.5 GB without the aspect check.
	var tall bytes.Buffer
	if err := png.Encode(&tall, image.NewGray(image.Rect(0, 0, 1, 1<<20))); err != nil {
		t.Fatal(err)
	}
	runtime.ReadMemStats(&before)
	_, err = m.PrepareMedia([]model.Segment{{Kind: "image", Data: tall.Bytes()}, {Tokens: []int32{2}}})
	runtime.ReadMemStats(&after)
	if err == nil || !strings.Contains(err.Error(), "aspect ratio limit") {
		t.Fatalf("tall image: err = %v; want the aspect-ratio error", err)
	}
	if grew := after.TotalAlloc - before.TotalAlloc; grew > 64<<20 {
		t.Fatalf("rejected tall image allocated %d bytes", grew)
	}

	prepared, err := m.PrepareMedia([]model.Segment{
		{Tokens: []int32{1}},
		{Kind: "image", Data: normal.Bytes()},
		{Tokens: []int32{2}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(prepared.Items) != 1 {
		t.Fatalf("items = %d, want 1", len(prepared.Items))
	}
	want := 2*float32(51)/255 - 1
	for i, v := range prepared.Items[0].MediaData {
		if v != want {
			t.Fatalf("pixel %d = %v, want %v", i, v, want)
		}
	}
}
