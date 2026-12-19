//go:build linux

package tray

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/png"

	"github.com/ollama/ollama/app/assets"
)

type pixmap struct {
	Width  int32
	Height int32
	Data   []byte
}

var pngSignature = []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}

// loadIconPixmaps extracts the PNG-compressed 256x256 image from the shared
// tray icon and converts it to the ARGB32 format used by StatusNotifierItem.
func loadIconPixmaps() []pixmap {
	data, err := assets.GetIcon("tray.ico")
	if err != nil || len(data) < 6 {
		return nil
	}
	count := int(binary.LittleEndian.Uint16(data[4:6]))
	for i := range count {
		off := 6 + i*16
		if off+16 > len(data) {
			break
		}
		size := int(binary.LittleEndian.Uint32(data[off+8 : off+12]))
		imgOff := int(binary.LittleEndian.Uint32(data[off+12 : off+16]))
		if size < len(pngSignature) || imgOff < 0 || imgOff+size > len(data) {
			continue
		}
		entry := data[imgOff : imgOff+size]
		if !bytes.HasPrefix(entry, pngSignature) {
			continue
		}
		img, err := png.Decode(bytes.NewReader(entry))
		if err != nil {
			continue
		}
		return []pixmap{toPixmap(img)}
	}
	return nil
}

func toPixmap(img image.Image) pixmap {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	data := make([]byte, w*h*4)
	i := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, a := img.At(x, y).RGBA()
			v := (a&0xff00)<<16 | (r&0xff00)<<8 | (g & 0xff00) | (bl >> 8)
			binary.NativeEndian.PutUint32(data[i:i+4], v)
			i += 4
		}
	}
	return pixmap{Width: int32(w), Height: int32(h), Data: data}
}
