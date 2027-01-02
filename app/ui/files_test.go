//go:build windows || darwin

package ui

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"image/png"
	"io"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// makePDF writes a one-page PDF that says text.
func makePDF(text string) []byte {
	content := "BT /F1 24 Tf 72 700 Td (" + text + ") Tj ET"
	objects := []string{
		"<< /Type /Catalog /Pages 2 0 R >>",
		"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
		"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
		fmt.Sprintf("<< /Length %d >>\nstream\n%s\nendstream", len(content), content),
		"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
	}
	var b bytes.Buffer
	b.WriteString("%PDF-1.4\n")
	offsets := make([]int, len(objects))
	for i, o := range objects {
		offsets[i] = b.Len()
		fmt.Fprintf(&b, "%d 0 obj\n%s\nendobj\n", i+1, o)
	}
	xref := b.Len()
	fmt.Fprintf(&b, "xref\n0 %d\n0000000000 65535 f \n", len(objects)+1)
	for _, o := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", o)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(objects)+1, xref)
	return b.Bytes()
}

// The model hears the text of PDFs and text files, cut to maxText, and of
// nothing else.
func TestTextOf(t *testing.T) {
	if text, ok := textOf("report.pdf", makePDF("Revenue rose")); !ok || !strings.Contains(text, "Revenue rose") {
		t.Errorf("PDF = %q, %v", text, ok)
	}
	pdf := makePDF("Revenue rose")
	if text, ok := textOf("broken.pdf", pdf[:len(pdf)/2]); !ok || text != "[No text could be read from this PDF.]" {
		t.Errorf("broken PDF = %q, %v", text, ok)
	}
	if text, ok := textOf("notes.md", []byte("# Notes")); !ok || text != "# Notes" {
		t.Errorf("text = %q, %v", text, ok)
	}
	if text, _ := textOf("long.txt", bytes.Repeat([]byte("a"), maxText+10)); len(text) > maxText+30 || !strings.HasSuffix(text, "[The rest is left out.]") {
		t.Errorf("long text is %d bytes", len(text))
	}
	for name, data := range map[string][]byte{"archive.zip": {'P', 'K', 3, 4}, "empty.txt": nil} {
		if text, ok := textOf(name, data); ok {
			t.Errorf("%s = %q", name, text)
		}
	}
}

// A Word document reads as Markdown, and text as itself, however it was saved.
func TestReadsOldFiles(t *testing.T) {
	var doc bytes.Buffer
	z := zip.NewWriter(&doc)
	f, _ := z.Create("word/document.xml")
	io.WriteString(f, `<w:document xmlns:w="w"><w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/><w:tabs><w:tab w:val="left"/></w:tabs></w:pPr><w:r><w:t>Project plan</w:t></w:r></w:p>
<w:p><w:r><w:t xml:space="preserve">Launch moves </w:t></w:r><w:r><w:t>to Friday &amp; stays.</w:t></w:r></w:p>
<w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>Call Sam</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Who</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>When</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
</w:body></w:document>`)
	z.Close()
	want := "# Project plan\nLaunch moves to Friday & stays.\n- Call Sam\n| Who | When |\n"
	if text, ok := textOf("plan.docx", doc.Bytes()); !ok || text != want {
		t.Errorf("Word document = %q, %v, want %q", text, ok, want)
	}
	if text, ok := textOf("cut.docx", doc.Bytes()[:doc.Len()/2]); ok {
		t.Errorf("half a Word document = %q", text)
	}

	defer personLanguage.Store("")
	for _, tt := range []struct{ language, data, want string }{
		{"", "\xef\xbb\xbfcaf\u00e9", "caf\u00e9"},
		{"", "\xff\xfec\x00a\x00f\x00\xe9\x00", "caf\u00e9"},
		{"", "\xfe\xff\x00c\x00a\x00f\x00\xe9", "caf\u00e9"},
		{"en-US", "caf\xe9 costs \x803", "caf\u00e9 costs \u20ac3"},
		{"ja-JP", "\x93\xfa\x96\x7b", "\u65e5\u672c"},
		{"ru", "\xcf\xf0\xe8\xe2\xe5\xf2", "\u041f\u0440\u0438\u0432\u0435\u0442"},
	} {
		personLanguage.Store(tt.language)
		if text, ok := textOf("old.txt", []byte(tt.data)); !ok || text != tt.want {
			t.Errorf("%q in %q = %q, %v, want %q", tt.data, tt.language, text, ok, tt.want)
		}
	}
	if text, ok := textOf("data.bin", []byte("text at first\x00\x01\x02")); ok {
		t.Errorf("a file with zeros in it = %q", text)
	}
}

func TestPickerRejectsOversizedBatch(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "chat.db"))
	defer s.Close()
	s.Host.PickFiles = func(string) ([]string, error) {
		return make([]string, maxFiles+1), nil
	}
	if files, err := s.pickFiles(); err != errTooManyFiles || len(files) != 0 {
		t.Fatalf("got %v, %v", files, err)
	}
}

func TestAttachLargeFile(t *testing.T) {
	s := newServer(t, filepath.Join(t.TempDir(), "chat.db"))
	defer s.Close()
	path := filepath.Join(t.TempDir(), "scan.pdf")
	os.WriteFile(path, makePDF("Revenue rose"), 0o644)
	for _, tt := range []struct {
		name      string
		size      int64
		agentMode bool
		want      string
	}{
		{"at the limit", maxData, false, ""},
		{"over the limit", maxData + 1, false, "scan.pdf is too big. Files can be up to 20 MB"},
		{"over the limit in agent mode", maxData + 1, true, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if err := os.Truncate(path, tt.size); err != nil {
				t.Fatal(err)
			}
			files, err := s.attach(tt.agentMode, []upload{{Path: path}})
			if tt.want != "" {
				if err == nil || err.Error() != tt.want {
					t.Errorf("got %v, want %q", err, tt.want)
				}
				return
			}
			if err != nil || len(files) != 1 || files[0].Path != path {
				t.Errorf("got %+v, %v", files, err)
			}
		})
	}
}

// TestFiles checks the files a message comes with: chosen ones say what
// they are; a model that can't see isn't sent images; a model that can sees
// them, reads the PDFs and text files, and hears where the files are; and
// the chat shows them, and carries on with them after the app starts again.
func TestFiles(t *testing.T) {
	fake := &model{}
	ts := httptest.NewServer(fake)
	defer ts.Close()
	t.Setenv("OLLAMA_HOST", ts.URL)
	db := filepath.Join(t.TempDir(), "db.sqlite")

	dir := t.TempDir()
	img := image.NewRGBA(image.Rect(0, 0, 960, 480))
	for x := range 960 {
		for y := range 480 {
			img.Set(x, y, color.RGBA{R: uint8(x), G: uint8(y), B: 200, A: 255})
		}
	}
	var pic bytes.Buffer
	png.Encode(&pic, img)
	photo, notes, report := filepath.Join(dir, "photo.png"), filepath.Join(dir, "notes.txt"), filepath.Join(dir, "report.pdf")
	os.WriteFile(photo, pic.Bytes(), 0o644)
	os.WriteFile(notes, []byte("buy milk"), 0o644)
	os.WriteFile(report, makePDF("Revenue rose"), 0o644)

	s := newServer(t, db)
	s.Host.PickFiles = func(string) ([]string, error) { return []string{photo, notes, dir}, nil }
	picked := handle[[]Attached](t, s, "files.pick", nil)
	if len(picked) != 2 || picked[0].Name != "photo.png" || picked[1].Path != notes {
		t.Fatalf("picked = %+v", picked)
	}
	if picked[1].Thumb != "" {
		t.Error("a text file has a thumbnail")
	}
	thumb, _, err := image.DecodeConfig(bytes.NewReader(thumbData(picked[0].Thumb)))
	if err != nil || thumb.Width != thumbSize || thumb.Height != thumbSize/2 {
		t.Errorf("thumbnail = %dx%d, %v; want %dx%d", thumb.Width, thumb.Height, err, thumbSize, thumbSize/2)
	}

	// One the person chose opens whole, and nothing else does.
	whole := "data:image/png;base64," + base64.StdEncoding.EncodeToString(pic.Bytes())
	other := filepath.Join(dir, "other.png")
	os.WriteFile(other, pic.Bytes(), 0o644)
	for path, want := range map[string]string{photo: whole, notes: "", other: ""} {
		if got := handle[string](t, s, "files.picture", map[string]any{"path": path}); got != want {
			t.Errorf("the picture at %s is %d bytes, want %d", filepath.Base(path), len(got), len(want))
		}
	}

	chat := handle[Summary](t, s, "chat.new", nil)
	files := []upload{
		{Path: photo},
		{Path: notes},
		{Path: report},
		{Name: "Pasted image", Data: base64.StdEncoding.EncodeToString(pic.Bytes())},
		{Name: "brief.pdf", Data: base64.StdEncoding.EncodeToString(makePDF("Ship on Friday"))},
	}
	args, _ := json.Marshal(map[string]any{"id": chat.ID, "files": []upload{{Name: "data.zip", Data: base64.StdEncoding.EncodeToString([]byte{'P', 'K', 3, 4})}}})
	if _, err := s.Handle(context.Background(), "chat.send", args); err == nil || err.Error() != "use + to add data.zip" {
		t.Errorf("sending a zip as data: %v", err)
	}

	// heard checks the model got every file: the images, the PDFs' and the
	// text file's text, and where the chosen files are.
	heard := func(when string, m api.Message) {
		t.Helper()
		for _, want := range []string{photo, notes, report, "buy milk", "Revenue rose", "Ship on Friday"} {
			if !strings.Contains(m.Content, want) {
				t.Errorf("%s: the model didn't hear %q: %q", when, want, m.Content)
			}
		}
		if len(m.Images) != 2 {
			t.Errorf("%s: the model was sent %d images, want 2", when, len(m.Images))
		}
	}
	fake.vision.Store(true)
	handle[any](t, s, "chat.send", map[string]any{"id": chat.ID, "files": files})
	snap := waitDone(t, s, chat.ID)
	check := func(when string, blocks []Block) {
		t.Helper()
		if len(blocks) == 0 || blocks[0].Kind != "user" || blocks[0].Text != "" {
			t.Fatalf("%s: blocks = %+v", when, blocks)
		}
		got := blocks[0].Files
		if len(got) != 5 || got[0].Path != photo || got[1].Path != notes || got[2].Path != report || got[3].Name != "Pasted image" || got[3].Path != "" || got[4].Name != "brief.pdf" {
			t.Fatalf("%s: files = %+v", when, got)
		}
		if got[0].Thumb == "" || got[1].Thumb != "" || got[2].Thumb != "" || got[3].Thumb == "" || got[4].Thumb != "" {
			t.Errorf("%s: thumbnails = %t %t %t %t %t", when, got[0].Thumb != "", got[1].Thumb != "", got[2].Thumb != "", got[3].Thumb != "", got[4].Thumb != "")
		}
	}
	check("sent", snap.Blocks)
	var sent api.ChatRequest
	json.Unmarshal([]byte(fake.last()), &sent)
	if n := len(sent.Messages); n > 0 {
		heard("sent", sent.Messages[n-1])
	}
	s.Close()

	// The model still sees the files as they were, whatever has become of them.
	os.WriteFile(photo, makePDF("not a photo"), 0o644)
	os.WriteFile(notes, []byte("not for the model"), 0o644)
	os.Remove(report)
	s = newServer(t, db)
	defer s.Close()
	check("kept", handle[Snapshot](t, s, "chat.open", map[string]string{"id": chat.ID}).Blocks)
	handle[any](t, s, "chat.send", map[string]any{"id": chat.ID, "text": "and now?"})
	waitDone(t, s, chat.ID)
	sent = api.ChatRequest{}
	json.Unmarshal([]byte(fake.last()), &sent)
	for _, m := range sent.Messages {
		if m.Role == "user" {
			heard("carried on", m)
			if strings.Contains(m.Content, "not for the model") {
				t.Errorf("a file was read again: %q", m.Content)
			}
			if len(m.Images) == 2 && len(m.Images[1]) != pic.Len() {
				t.Errorf("the pasted image came back as %d bytes, not the whole image's %d", len(m.Images[1]), pic.Len())
			}
			break
		}
	}
}

// TestOnWhite checks a drawing that's clear behind is on white for the
// model, and other images stay as they were.
func TestOnWhite(t *testing.T) {
	clear, solid := image.NewNRGBA(image.Rect(0, 0, 8, 8)), image.NewNRGBA(image.Rect(0, 0, 8, 8))
	for i := range solid.Pix {
		solid.Pix[i] = 255
	}
	var a, b bytes.Buffer
	png.Encode(&a, clear)
	png.Encode(&b, solid)
	got := onWhite([]api.ImageData{a.Bytes(), b.Bytes(), []byte("not an image")})
	img, _, err := image.Decode(bytes.NewReader(got[0]))
	if err != nil {
		t.Fatal(err)
	}
	if r, g, b, _ := img.At(4, 4).RGBA(); min(r, g, b) < 0xf000 {
		t.Errorf("what was clear is %x %x %x, want white", r, g, b)
	}
	if !bytes.Equal(got[1], b.Bytes()) || string(got[2]) != "not an image" {
		t.Error("an image with nothing clear changed")
	}
}

// A phone's photo is upright, whichever way it was held.
func TestTurned(t *testing.T) {
	// The photo has red in its top left corner, and is wider than it's tall.
	red := image.Pt(4, 4)
	for way, at := range map[int]image.Point{1: red, 2: {60, 4}, 3: {60, 28}, 4: {4, 28}, 5: red, 6: {4, 60}, 7: {28, 60}, 8: {28, 4}} {
		// Kept as the phone keeps it: the corner is where turning it brings it back.
		w, h := 64, 32
		if way > 4 {
			w, h = h, w
		}
		kept := image.NewRGBA(image.Rect(0, 0, w, h))
		draw.Draw(kept, kept.Bounds(), image.White, image.Point{}, draw.Src)
		draw.Draw(kept, image.Rectangle{Min: at.Sub(red), Max: at.Add(red)}, image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
		var b bytes.Buffer
		jpeg.Encode(&b, kept, &jpeg.Options{Quality: 100})
		exif := "\xff\xe1\x00\x22Exif\x00\x00MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00" + string(rune(way)) + "\x00\x00\x00\x00\x00\x00"
		photo := slices.Concat(b.Bytes()[:2], []byte(exif), b.Bytes()[2:])

		for name, data := range map[string][]byte{"small copy": thumbData(thumbnail(photo)), "what the model sees": onWhite([]api.ImageData{photo})[0]} {
			img, err := openImage(data)
			if err != nil {
				t.Fatal(err)
			}
			r, g, _, _ := img.At(red.X, red.Y).RGBA()
			if img.Bounds().Dx() != 64 || r < 0xc000 || g > 0x4000 {
				t.Errorf("turned %d: the %s is %v, with %x %x in its corner", way, name, img.Bounds(), r, g)
			}
		}
	}
	for _, bad := range []string{"", "\xff\xd8", "\xff\xd8\xff\xe1\xff\xff", "\xff\xd8\xff\xe1\x00\x10Exif\x00\x00MM\x00\x2a\xff\xff\xff\xff", "not a photo"} {
		if way := turned([]byte(bad)); way != 1 {
			t.Errorf("turned(%q) = %d", bad, way)
		}
	}
}
