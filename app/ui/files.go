//go:build windows || darwin

package ui

import (
	"archive/zip"
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/xml"
	"errors"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	"image/jpeg"
	_ "image/png"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"unicode/utf8"

	"github.com/ledongthuc/pdf"
	"golang.org/x/image/draw"
	"golang.org/x/image/math/f64"
	_ "golang.org/x/image/webp"
	"golang.org/x/text/encoding/htmlindex"
	"golang.org/x/text/encoding/unicode"
	"golang.org/x/text/language"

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
		s.mu.Lock()
		s.chosen[p] = true
		s.mu.Unlock()
	}
	return files, nil
}

// picture is a picture all of its size, as a data URL: the nth file a message
// came with, or with no message, one the person chose, by its path. It's "" if
// it isn't there anymore.
func (s *Server) picture(id, block string, n int, path string) (string, error) {
	var f Attached
	if block != "" {
		files, err := s.chats.sentFiles(id, block)
		if err != nil || n < 0 || n >= len(files) {
			return "", err
		}
		f = files[n]
	} else {
		s.mu.Lock()
		if s.chosen[path] {
			f.Path = path
		}
		s.mu.Unlock()
	}
	data := f.data
	if f.Path != "" {
		data, _ = readFile(f.Path)
	}
	if !isImage(data) {
		return "", nil
	}
	return "data:" + http.DetectContentType(data) + ";base64," + base64.StdEncoding.EncodeToString(data), nil
}

// attach turns what the page sent with a message into what the chat
// shows and what the model gets: the images it sees, the text of PDFs, Word
// documents and text files, and in agent mode, where the files are, to work on
// them.
func (s *Server) attach(ctx context.Context, model string, agentMode bool, uploads []upload) (message, error) {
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
		default:
			continue
		}
		if f.Name == "" {
			f.Name = "Image"
		}
		// Other files are only where they are, for agent mode to work on.
		if !m.add(f, data) {
			if u.Path == "" {
				return message{}, fmt.Errorf("%s isn't a file Ollama can read. Add it with + instead", f.Name)
			}
			if !agentMode {
				return message{}, fmt.Errorf("%s isn't a photo, PDF, Word or text file", f.Name)
			}
		}
	}
	return m, s.canSee(ctx, model, m)
}

// add adds a file to a message, with what's in it. It reports false if the
// model can't be shown it, only told where it is.
func (m *message) add(f Attached, data []byte) bool {
	ok := true
	if isImage(data) {
		m.images = append(m.images, data)
		if f.Thumb == "" {
			f.Thumb = thumbnail(data)
		}
	} else if text, is := textOf(f.Name, data); is {
		m.files += inline(f.Name, text)
	} else {
		ok = false
	}
	if f.Path != "" {
		m.paths = append(m.paths, f.Path)
	}
	m.shown = append(m.shown, f)
	return ok
}

// again is a message with the files one came with before.
func (s *Server) again(ctx context.Context, model string, files []Attached) (message, error) {
	m := withFiles(files)
	return m, s.canSee(ctx, model, m)
}

// withFiles is a message with files another came with. An image that's gone
// since is as its small copy has it.
func withFiles(files []Attached) message {
	var m message
	for _, f := range files {
		data := f.data
		if f.Path != "" {
			data, _ = readFile(f.Path)
		}
		if len(data) == 0 {
			data = thumbData(f.Thumb)
		}
		m.add(f, data)
	}
	return m
}

// canSee says if a message has images its model can't see.
func (s *Server) canSee(ctx context.Context, model string, m message) error {
	if len(m.images) > 0 && !s.sees(ctx, model) {
		return fmt.Errorf("%s can't see images. Choose a model that can, such as Gemma 4", model)
	}
	return nil
}

// readFile reads a file a message came with, unless it's too big to send.
func readFile(path string) ([]byte, bool) {
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() || info.Size() > maxData {
		return nil, false
	}
	data, err := os.ReadFile(path)
	return data, err == nil
}

// textOf is the text in a file: a PDF's or a Word document's, or the file's own
// if it's text, up to maxText bytes. ok is false for other files, such as
// images.
func textOf(name string, data []byte) (text string, ok bool) {
	switch {
	case len(data) == 0:
		return "", false
	case bytes.HasPrefix(data, []byte("%PDF-")) || strings.EqualFold(filepath.Ext(name), ".pdf"):
		text = pdfText(data)
		if strings.TrimSpace(text) == "" {
			return "[No text could be read from this PDF.]", true
		}
	case bytes.HasPrefix(data, []byte("PK\x03\x04")):
		if text, ok = wordText(data); !ok {
			return "", false
		}
		if strings.TrimSpace(text) == "" {
			return "[There's no text in this document.]", true
		}
	default:
		if text, ok = plainText(data); !ok {
			return "", false
		}
	}
	if len(text) > maxText {
		text = strings.ToValidUTF8(text[:maxText], "") + "\n[The rest is left out.]"
	}
	return text, true
}

// personLanguage is the person's language, as the page says it, such as ja-JP.
var personLanguage atomic.Value

// plainText is a text file's text, however it was saved: in UTF-8, in UTF-16
// with the mark that says so, or as Windows saved text before Unicode, in a way
// of its own for each language. ok is false if it isn't text.
func plainText(data []byte) (text string, ok bool) {
	wide := bytes.HasPrefix(data, []byte{0xff, 0xfe}) || bytes.HasPrefix(data, []byte{0xfe, 0xff})
	if !strings.HasPrefix(http.DetectContentType(data), "text/") || !wide && bytes.IndexByte(data, 0) >= 0 {
		return "", false
	}
	switch {
	case wide:
		data, _ = unicode.UTF16(unicode.LittleEndian, unicode.UseBOM).NewDecoder().Bytes(data)
	case !utf8.Valid(data):
		name, _ := personLanguage.Load().(string)
		old, err := htmlindex.Get(htmlindex.LanguageDefault(language.Make(name)))
		if err != nil {
			return "", false
		}
		if data, err = old.NewDecoder().Bytes(data); err != nil {
			return "", false
		}
	}
	return strings.TrimPrefix(string(data), "\ufeff"), true
}

// maxDocument is how much of a Word document is read, unpacked.
const maxDocument = 64 << 20

// wordText is the text of a Word document (.docx) as Markdown: a paragraph to
// a line, with its headings, lists and tables marked. ok is false if it isn't
// one.
func wordText(data []byte) (text string, ok bool) {
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return "", false
	}
	f, err := z.Open("word/document.xml")
	if err != nil {
		return "", false
	}
	defer f.Close()
	var b strings.Builder
	d := xml.NewDecoder(io.LimitReader(f, maxDocument))
	words, cells := false, 0
	for b.Len() <= maxText {
		t, err := d.Token()
		if err != nil {
			break
		}
		switch t := t.(type) {
		case xml.StartElement:
			switch t.Name.Local {
			case "Fallback", "tabs":
				// What's in a shape comes twice, and these tabs are only where
				// tabs stop.
				d.Skip()
			case "pStyle":
				if n, ok := strings.CutPrefix(attribute(t, "val"), "Heading"); ok && len(n) == 1 && n >= "1" && n <= "6" {
					b.WriteString(strings.Repeat("#", int(n[0]-'0')) + " ")
				}
			case "numPr":
				b.WriteString("- ")
			case "t":
				words = true
			case "tab":
				b.WriteByte('\t')
			case "br", "cr":
				b.WriteByte('\n')
			case "tr":
				b.WriteString("|")
			case "tc":
				b.WriteByte(' ')
				cells++
			}
		case xml.CharData:
			if words {
				b.Write(t)
			}
		case xml.EndElement:
			switch t.Name.Local {
			case "t":
				words = false
			case "p":
				// A cell is one line, however many paragraphs it has.
				if cells > 0 {
					b.WriteByte(' ')
				} else {
					b.WriteByte('\n')
				}
			case "tc":
				b.WriteString("|")
				cells--
			case "tr":
				b.WriteByte('\n')
			}
		}
	}
	return b.String(), true
}

// attribute is one of an element's attributes, by name.
func attribute(e xml.StartElement, name string) string {
	for _, a := range e.Attr {
		if a.Name.Local == name {
			return a.Value
		}
	}
	return ""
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

// maxPixels is as big an image as is opened: a small file can hold one that
// takes all of the computer's memory.
const maxPixels = 200_000_000

func openImage(data []byte) (image.Image, error) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if cfg.Width > maxPixels/max(cfg.Height, 1) {
		return nil, errors.New("the image is too big")
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	return img, err
}

// thumbnail is a small copy of an image, as a data URL, on white for
// what's see-through, or "" if it isn't an image.
func thumbnail(data []byte) string {
	src, err := openImage(data)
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
	// A big image is made small roughly first, which is much quicker.
	if b.Dx() > 4*w {
		rough := image.NewRGBA(image.Rect(0, 0, 4*w, 4*h))
		draw.NearestNeighbor.Scale(rough, rough.Bounds(), src, b, draw.Src, nil)
		src, b = rough, rough.Bounds()
	}
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(dst, dst.Bounds(), image.White, image.Point{}, draw.Src)
	draw.CatmullRom.Scale(dst, dst.Bounds(), src, b, draw.Over, nil)
	var out bytes.Buffer
	if err := jpeg.Encode(&out, upright(dst, turned(data)), &jpeg.Options{Quality: 82}); err != nil {
		return ""
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(out.Bytes())
}

// turned is how a photo is turned, as a phone notes it in the photo rather than
// turning it: 1 is upright, and 2 to 8 are Exif's other ways.
func turned(photo []byte) int {
	const start, segment = "\xff\xd8", "Exif\x00\x00"
	if !bytes.HasPrefix(photo, []byte(start)) {
		return 1
	}
	for b := photo[2:]; len(b) > 4 && b[0] == 0xff && b[1] != 0xda; {
		n := 2 + int(binary.BigEndian.Uint16(b[2:]))
		if n > len(b) {
			break
		}
		exif, ok := bytes.CutPrefix(b[4:n], []byte(segment))
		b = b[n:]
		if !ok || len(exif) < 8 {
			continue
		}
		var order binary.ByteOrder = binary.BigEndian
		if exif[0] == 'I' {
			order = binary.LittleEndian
		}
		at := int(order.Uint32(exif[4:]))
		if at < 8 || at+2 > len(exif) {
			break
		}
		for tag := exif[at+2:]; len(tag) >= 12; tag = tag[12:] {
			if way := int(order.Uint16(tag[8:])); order.Uint16(tag) == 0x0112 && way >= 1 && way <= 8 {
				return way
			}
		}
		break
	}
	return 1
}

// upright turns a photo the right way up.
func upright(img *image.RGBA, way int) *image.RGBA {
	w, h := float64(img.Rect.Dx()), float64(img.Rect.Dy())
	turn, ok := map[int]f64.Aff3{
		2: {-1, 0, w, 0, 1, 0},
		3: {-1, 0, w, 0, -1, h},
		4: {1, 0, 0, 0, -1, h},
		5: {0, 1, 0, 1, 0, 0},
		6: {0, -1, h, 1, 0, 0},
		7: {0, -1, h, -1, 0, w},
		8: {0, 1, 0, -1, 0, w},
	}[way]
	if !ok {
		return img
	}
	size := img.Rect.Size()
	if way > 4 {
		size.X, size.Y = size.Y, size.X
	}
	dst := image.NewRGBA(image.Rectangle{Max: size})
	draw.NearestNeighbor.Transform(dst, turn, img, img.Rect, draw.Src, nil)
	return dst
}

// onWhite puts images that are clear in places on white, and turned photos
// upright, as the page shows them. Models see what's clear as black, and a
// black drawing on it not at all.
func onWhite(images []api.ImageData) []api.ImageData {
	out := slices.Clone(images)
	for i, data := range images {
		way := turned(data)
		// Most images are photos, which are never clear.
		if cfg, _, err := image.DecodeConfig(bytes.NewReader(data)); err != nil || way == 1 && cfg.ColorModel == color.YCbCrModel {
			continue
		}
		src, err := openImage(data)
		if err != nil {
			continue
		}
		if o, ok := src.(interface{ Opaque() bool }); ok && o.Opaque() && way == 1 {
			continue
		}
		dst := image.NewRGBA(src.Bounds())
		draw.Draw(dst, dst.Bounds(), image.White, image.Point{}, draw.Src)
		draw.Draw(dst, dst.Bounds(), src, src.Bounds().Min, draw.Over)
		var b bytes.Buffer
		if jpeg.Encode(&b, upright(dst, way), &jpeg.Options{Quality: 95}) == nil {
			out[i] = b.Bytes()
		}
	}
	return out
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
