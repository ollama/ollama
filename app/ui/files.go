//go:build windows || darwin

package ui

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	"image/jpeg"
	_ "image/png"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/ledongthuc/pdf"
	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"

	"github.com/ollama/ollama/api"
)

// Attached is a file a message came with, as the page shows it: its name,
// its path when it has one, and for an image, a small copy of it. data is
// what history keeps of a file without a path: the file itself.
type Attached struct {
	Name  string `json:"name"`
	Path  string `json:"path,omitempty"`
	Thumb string `json:"thumb,omitempty"`
	data  []byte
}

// upload is a file the page sends with a message: one the person chose,
// by its path, or one they pasted or dropped, as base64.
type upload struct {
	Name string `json:"name"`
	Path string `json:"path,omitempty"`
	Data string `json:"data,omitempty"`
}

// A message comes with at most maxFiles files. An image the model sees, or
// a file sent as data, is at most maxData bytes, and the model hears at most
// maxText bytes of a file's text.
const (
	maxFiles = 10
	maxData  = 20 << 20
	maxText  = 100_000
	// thumbSize is how big an image's small copy is on its longer side:
	// enough for a bubble on a Retina screen.
	thumbSize = 480
)

// imageExts are the images Ollama can show a model.
var imageExts = []string{".png", ".jpg", ".jpeg", ".gif", ".webp"}

// pickFiles has the person choose files, and says what each is.
func (s *Server) pickFiles() ([]Attached, error) {
	if s.Host.PickFiles == nil {
		return nil, errors.New("this app can't add files")
	}
	paths, err := s.Host.PickFiles("Add photos and files")
	if err != nil || len(paths) == 0 {
		return []Attached{}, err
	}
	files := make([]Attached, 0, len(paths))
	for _, p := range paths {
		if info, err := os.Stat(p); err != nil || !info.Mode().IsRegular() {
			continue
		}
		f := Attached{Name: filepath.Base(p), Path: p}
		if data, ok := readImage(p); ok {
			f.Thumb = thumbnail(data)
		}
		files = append(files, f)
	}
	return files, nil
}

// attach turns what the page sent with a message into what the chat
// shows and what the model gets: the images it sees, the text of PDFs and
// text files, and where the files are, to work on them.
func (s *Server) attach(ctx context.Context, model string, uploads []upload) (message, error) {
	if len(uploads) > maxFiles {
		return message{}, fmt.Errorf("a message can have up to %d files", maxFiles)
	}
	var m message
	for _, u := range uploads {
		f := Attached{Name: u.Name, Path: u.Path}
		var data []byte
		switch {
		case u.Data != "":
			b, err := base64.StdEncoding.DecodeString(u.Data)
			if err != nil {
				return message{}, fmt.Errorf("%s couldn't be read", cmp.Or(u.Name, "The file"))
			}
			if len(b) > maxData {
				return message{}, fmt.Errorf("%s is too big: files can be up to %d MB", cmp.Or(u.Name, "The file"), maxData>>20)
			}
			data, f.data = b, b
		case u.Path != "":
			info, err := os.Stat(u.Path)
			if err != nil || !info.Mode().IsRegular() {
				return message{}, fmt.Errorf("%s isn't there anymore", filepath.Base(u.Path))
			}
			f.Name = filepath.Base(u.Path)
			data, _ = readFile(u.Path)
			m.paths = append(m.paths, u.Path)
		default:
			continue
		}
		if f.Name == "" {
			f.Name = "Image"
		}
		if isImage(data) {
			m.images = append(m.images, data)
			f.Thumb = thumbnail(data)
		} else if text, ok := textOf(f.Name, data); ok {
			m.files += inline(f.Name, text)
		} else if u.Path == "" {
			return message{}, fmt.Errorf("%s isn't a file Ollama can read. Add it with + instead", f.Name)
		}
		m.shown = append(m.shown, f)
	}
	if len(m.images) > 0 && !s.sees(ctx, model) {
		return message{}, fmt.Errorf("%s can't see images. Choose a model that can, such as Gemma 4", model)
	}
	return m, nil
}

// readFile reads a file a message came with, unless it's too big to send.
func readFile(path string) ([]byte, bool) {
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() || info.Size() > maxData {
		return nil, false
	}
	data, err := os.ReadFile(path)
	return data, err == nil
}

// textOf is the text in a file: a PDF's, or the file's own if it's text,
// up to maxText bytes. ok is false for other files, such as images.
func textOf(name string, data []byte) (text string, ok bool) {
	switch {
	case len(data) == 0:
		return "", false
	case bytes.HasPrefix(data, []byte("%PDF-")) || strings.EqualFold(filepath.Ext(name), ".pdf"):
		text = pdfText(data)
		if strings.TrimSpace(text) == "" {
			return "[No text could be read from this PDF.]", true
		}
	case strings.HasPrefix(http.DetectContentType(data), "text/") && utf8.Valid(data):
		text = string(data)
	default:
		return "", false
	}
	if len(text) > maxText {
		text = strings.ToValidUTF8(text[:maxText], "") + "\n[The rest is left out.]"
	}
	return text, true
}

// pdfText is the text on a PDF's pages, or "" if it has none that can be
// read.
func pdfText(data []byte) (text string) {
	// The PDF reader panics on some malformed files.
	defer func() {
		if recover() != nil {
			text = ""
		}
	}()
	r, err := pdf.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return ""
	}
	var b strings.Builder
	for i := 1; i <= r.NumPage(); i++ {
		page := r.Page(i)
		if page.V.IsNull() {
			continue
		}
		if t, err := page.GetPlainText(nil); err == nil && strings.TrimSpace(t) != "" {
			if b.Len() > 0 {
				fmt.Fprintf(&b, "\n\n--- Page %d ---\n", i)
			}
			b.WriteString(t)
		}
		if b.Len() > maxText {
			break
		}
	}
	return b.String()
}

// inline is a file's text set apart in a message, as the Ollama app sent
// it.
func inline(name, text string) string {
	return fmt.Sprintf("\n--- File: %s ---\n%s\n--- End of %s ---", name, text, name)
}

// sees says whether a model can see images. When Ollama can't say, the
// model gets them.
func (s *Server) sees(ctx context.Context, name string) bool {
	show, err := s.Client.Show(ctx, &api.ShowRequest{Model: name})
	return err != nil || slices.Contains(show.Capabilities, "vision")
}

// readImage reads a file that's an image Ollama can show a model.
func readImage(path string) ([]byte, bool) {
	if !slices.Contains(imageExts, strings.ToLower(filepath.Ext(path))) {
		return nil, false
	}
	if info, err := os.Stat(path); err != nil || info.Size() > maxData {
		return nil, false
	}
	data, err := os.ReadFile(path)
	if err != nil || !isImage(data) {
		return nil, false
	}
	return data, true
}

func isImage(data []byte) bool {
	_, _, err := image.DecodeConfig(bytes.NewReader(data))
	return err == nil
}

// thumbnail is a small copy of an image, as a data URL, on white for
// what's see-through, or "" if it isn't an image.
func thumbnail(data []byte) string {
	src, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return ""
	}
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if w == 0 || h == 0 {
		return ""
	}
	if scale := float64(thumbSize) / float64(max(w, h)); scale < 1 {
		w, h = max(1, int(float64(w)*scale+0.5)), max(1, int(float64(h)*scale+0.5))
	}
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(dst, dst.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.CatmullRom.Scale(dst, dst.Bounds(), src, b, draw.Over, nil)
	var out bytes.Buffer
	if err := jpeg.Encode(&out, dst, &jpeg.Options{Quality: 82}); err != nil {
		return ""
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(out.Bytes())
}

// thumbData is the image in a thumbnail's data URL, to keep: none, but
// not nil, for a file that isn't an image, since the database keeps
// something.
func thumbData(thumb string) []byte {
	_, enc, _ := strings.Cut(thumb, ";base64,")
	data, err := base64.StdEncoding.DecodeString(enc)
	if err != nil || data == nil {
		return []byte{}
	}
	return data
}

// keptThumb is a kept file's small copy: the kept image's own, or one made
// from a whole image the Ollama app kept before.
func keptThumb(data []byte) string {
	if len(data) == 0 || !strings.HasPrefix(http.DetectContentType(data), "image/") {
		return ""
	}
	if cfg, _, err := image.DecodeConfig(bytes.NewReader(data)); err == nil && max(cfg.Width, cfg.Height) <= thumbSize && strings.HasPrefix(http.DetectContentType(data), "image/jpeg") {
		return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(data)
	}
	return thumbnail(data)
}
