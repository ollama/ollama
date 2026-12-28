package filedata

import (
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNormalizePathMalformedWindowsFileURL(t *testing.T) {
	got := NormalizePath(`file://C:%5CUsers%5Cjdoe%5CPictures%5Cimg.png`)
	want := filepath.Clean(`C:\Users\jdoe\Pictures\img.png`)
	if got != want {
		t.Fatalf("path = %q, want %q", got, want)
	}
}

func TestNormalizePathTwoSlashWindowsFileURL(t *testing.T) {
	got := NormalizePath(`file://C:/Users/jdoe/Pictures/img.png`)
	want := filepath.Clean(`C:/Users/jdoe/Pictures/img.png`)
	if got != want {
		t.Fatalf("path = %q, want %q", got, want)
	}
}

func TestNormalizePathLocalhostWindowsFileURL(t *testing.T) {
	got := NormalizePath(`file://localhost/C:/Users/jdoe/Pictures/img.png`)
	want := filepath.Clean(`C:/Users/jdoe/Pictures/img.png`)
	if got != want {
		t.Fatalf("path = %q, want %q", got, want)
	}
}

func TestExtractNames(t *testing.T) {
	// Unix style paths
	input := ` some preamble
 ./relative\ path/one.png inbetween1 ./not a valid two.jpg inbetween2 ./1.svg
/unescaped space /three.jpeg inbetween3 /valid\ path/dir/four.png "./quoted with spaces/five.JPG
/unescaped space /six.webp inbetween6 /valid\ path/dir/seven.WEBP`
	res := ExtractNames(input)
	if len(res) != 7 {
		t.Fatalf("len = %d, want 7", len(res))
	}
	assertContains(t, res[0], "one.png")
	assertContains(t, res[1], "two.jpg")
	assertContains(t, res[2], "three.jpeg")
	assertContains(t, res[3], "four.png")
	assertContains(t, res[4], "five.JPG")
	assertContains(t, res[5], "six.webp")
	assertContains(t, res[6], "seven.WEBP")
	assertNotContains(t, res[4], "\"")
	for _, r := range res {
		assertNotContains(t, r, "inbetween1")
	}
	assertNotContainsSlice(t, res, "./1.svg")
}

func TestExtractNamesWindowsPaths(t *testing.T) {
	input := ` some preamble
 c:/users/jdoe/one.png inbetween1 c:/program files/someplace/two.jpg inbetween2
 /absolute/nospace/three.jpeg inbetween3 /absolute/with space/four.png inbetween4
./relative\ path/five.JPG inbetween5 "./relative with/spaces/six.png inbetween6
d:\path with\spaces\seven.JPEG inbetween7 c:\users\jdoe\eight.png inbetween8
 d:\program files\someplace\nine.png inbetween9 "E:\program files\someplace\ten.PNG
c:/users/jdoe/eleven.webp inbetween11 c:/program files/someplace/twelve.WebP inbetween12
d:\path with\spaces\thirteen.WEBP some ending
`
	res := ExtractNames(input)
	if len(res) != 13 {
		t.Fatalf("len = %d, want 13", len(res))
	}
	assertNotContainsSlice(t, res, "inbetween2")
	assertContains(t, res[0], "one.png")
	assertContains(t, res[0], "c:")
	assertContains(t, res[1], "two.jpg")
	assertContains(t, res[1], "c:")
	assertContains(t, res[2], "three.jpeg")
	assertContains(t, res[3], "four.png")
	assertContains(t, res[4], "five.JPG")
	assertContains(t, res[5], "six.png")
	assertContains(t, res[6], "seven.JPEG")
	assertContains(t, res[6], "d:")
	assertContains(t, res[7], "eight.png")
	assertContains(t, res[7], "c:")
	assertContains(t, res[8], "nine.png")
	assertContains(t, res[8], "d:")
	assertContains(t, res[9], "ten.PNG")
	assertContains(t, res[9], "E:")
	assertContains(t, res[10], "eleven.webp")
	assertContains(t, res[10], "c:")
	assertContains(t, res[11], "twelve.WebP")
	assertContains(t, res[11], "c:")
	assertContains(t, res[12], "thirteen.WEBP")
	assertContains(t, res[12], "d:")
}

func TestExtractNamesDragDropPaths(t *testing.T) {
	input := `file:///Users/jdoe/Pictures/one.png file://localhost/C:/Users/jdoe/Pictures/two.webp file:///C:/Users/jdoe/Pictures/three.jpg .\relative\four.png`
	res := ExtractNames(input)
	if len(res) != 4 {
		t.Fatalf("len = %d, want 4", len(res))
	}
	assertContains(t, res[0], "file:///Users/jdoe/Pictures/one.png")
	assertContains(t, res[1], "file://localhost/C:/Users/jdoe/Pictures/two.webp")
	assertContains(t, res[2], "file:///C:/Users/jdoe/Pictures/three.jpg")
	assertContains(t, res[3], `.\relative\four.png`)
}

func TestNormalizePathFileURL(t *testing.T) {
	got := NormalizePath("file:///C:/Users/jdoe/Pictures/img.png")
	want := filepath.FromSlash("C:/Users/jdoe/Pictures/img.png")
	if got != want {
		t.Fatalf("path = %q, want %q", got, want)
	}
}

func TestNormalizePathShellEscapes(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  string
	}{
		{
			name:  "shell quoted apostrophe",
			input: `/home/rick/filename with '\''.jpg`,
			want:  `/home/rick/filename with '.jpg`,
		},
		{
			name:  "multiple shell quoted apostrophes",
			input: `/home/rick/it'\''s ol'\'' jack'\''s.jpg`,
			want:  `/home/rick/it's ol' jack's.jpg`,
		},
		{
			name:  "double quoted apostrophe form",
			input: `/home/rick/it'"'"'s.jpg`,
			want:  `/home/rick/it's.jpg`,
		},
		{
			name:  "backslash escaped apostrophe",
			input: `/home/rick/bob\'s.jpg`,
			want:  `/home/rick/bob's.jpg`,
		},
		{
			name:  "bare apostrophe",
			input: `/home/rick/bob's.jpg`,
			want:  `/home/rick/bob's.jpg`,
		},
		{
			name:  "escaped spaces and tildes",
			input: `/Users/ollama/Library/Mobile\ Documents/com\~apple\~CloudDocs/screenshots/CleanShot\ 2025-04-17\ at\ 21.26.40@2x.png`,
			want:  `/Users/ollama/Library/Mobile Documents/com~apple~CloudDocs/screenshots/CleanShot 2025-04-17 at 21.26.40@2x.png`,
		},
		{
			name:  "escaped shell metacharacters",
			input: `/tmp/a\ b\!c\"d\#e\$f\%g\&h\'i\(j\)k\*l\,m\;n\<o\=p\>q\?r\@s\[t\\u\]v\^w\` + "`" + `x\{y\|z\}~.jpg`,
			want:  `/tmp/a b!c"d#e$f%g&h'i(j)k*l,m;n<o=p>q?r@s[t\u]v^w` + "`" + `x{y|z}~.jpg`,
		},
		{
			name:  "windows path preserves separators",
			input: `C:\Users\jdoe\Pictures\img.png`,
			want:  `C:\Users\jdoe\Pictures\img.png`,
		},
		{
			name:  "windows path with punctuation directory",
			input: `C:\Users\jdoe\(test)\img.png`,
			want:  `C:\Users\jdoe\(test)\img.png`,
		},
		{
			name:  "windows UNC path",
			input: `\\server\share\img.png`,
			want:  `\\server\share\img.png`,
		},
		{
			name:  "windows relative path",
			input: `.\assets\_shots\one.png`,
			want:  `.\assets\_shots\one.png`,
		},
		{
			name:  "windows parent relative path",
			input: `..\_x\a.png`,
			want:  `..\_x\a.png`,
		},
		{
			name:  "windows relative hidden directory",
			input: `.\.cache\x.png`,
			want:  `.\.cache\x.png`,
		},
		{
			name:  "windows rooted path",
			input: `\.\cache\x.png`,
			want:  `\.\cache\x.png`,
		},
		{
			name:  "windows relative path with punctuation directory",
			input: `.\dir-1\@shots\(test)\img.png`,
			want:  `.\dir-1\@shots\(test)\img.png`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := NormalizePath(tt.input); got != tt.want {
				t.Fatalf("NormalizePath(%q) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestNormalizePathTilde(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)

	tests := []struct {
		input string
		rel   []string
	}{
		{"~/Pictures/shot.png", []string{"Pictures", "shot.png"}},
		{`~/Pictures/my\ photo.jpg`, []string{"Pictures", "my photo.jpg"}},
	}
	for _, tt := range tests {
		want := filepath.Join(append([]string{home}, tt.rel...)...)
		if got := NormalizePath(tt.input); got != want {
			t.Fatalf("NormalizePath(%q) = %q, want %q", tt.input, got, want)
		}
	}
}

func TestExtractNamesTilde(t *testing.T) {
	input := `look at ~/Pictures/one.png and ~/Pictures/two\ photos.jpg and '~/Pictures/three.webp'`
	res := ExtractNames(input)
	if len(res) != 3 {
		t.Fatalf("len = %d, want 3: %q", len(res), res)
	}
	assertContains(t, res[0], "~/Pictures/one.png")
	assertContains(t, res[1], `~/Pictures/two\ photos.jpg`)
	assertContains(t, res[2], "~/Pictures/three.webp")
}

func writeTestJPEG(t *testing.T, path string) {
	t.Helper()
	data := make([]byte, 600)
	copy(data, []byte{
		0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 'J', 'F', 'I', 'F',
		0x00, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0xff, 0xd9,
	})
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("failed to create test dir: %v", err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("failed to write test image: %v", err)
	}
}

func TestExtractShellQuotedApostrophe(t *testing.T) {
	dir := t.TempDir()
	fp := filepath.Join(dir, "it's a photo.jpg")
	writeTestJPEG(t, fp)

	// Linux terminals wrap dragged paths in single quotes and escape
	// embedded apostrophes as '\''.
	quoted := "'" + strings.ReplaceAll(fp, "'", `'\''`) + "'"
	input := "describe " + quoted + " please"

	cleaned, imgs, err := Extract(input)
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	if len(imgs) != 1 {
		t.Fatalf("imgs = %d, want 1", len(imgs))
	}
	want, err := os.ReadFile(fp)
	if err != nil {
		t.Fatal(err)
	}
	if string(imgs[0]) != string(want) {
		t.Fatalf("image data does not match %q", fp)
	}
	if cleaned != "describe  please" {
		t.Fatalf("cleaned = %q, want %q", cleaned, "describe  please")
	}
}

func TestExtractTildePath(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	fp := filepath.Join(home, "Pictures", "shot.png")
	data := make([]byte, 600)
	copy(data, []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	if err := os.MkdirAll(filepath.Dir(fp), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fp, data, 0o600); err != nil {
		t.Fatal(err)
	}

	cleaned, imgs, err := Extract("what is in ~/Pictures/shot.png ?")
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	if len(imgs) != 1 {
		t.Fatalf("imgs = %d, want 1", len(imgs))
	}
	if cleaned != "what is in  ?" {
		t.Fatalf("cleaned = %q, want %q", cleaned, "what is in  ?")
	}
}

func TestExtractRemovesQuotedFilepath(t *testing.T) {
	dir := t.TempDir()
	fp := filepath.Join(dir, "img.jpg")
	data := make([]byte, 600)
	copy(data, []byte{
		0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 'J', 'F', 'I', 'F',
		0x00, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0xff, 0xd9,
	})
	if err := os.WriteFile(fp, data, 0o600); err != nil {
		t.Fatalf("failed to write test image: %v", err)
	}

	input := "before '" + fp + "' after"
	cleaned, imgs, err := Extract(input)
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	if len(imgs) != 1 {
		t.Fatalf("imgs = %d, want 1", len(imgs))
	}
	if cleaned != "before  after" {
		t.Fatalf("cleaned = %q, want %q", cleaned, "before  after")
	}
}

func TestExtractFileURL(t *testing.T) {
	dir := t.TempDir()
	fp := filepath.Join(dir, "img.png")
	data := make([]byte, 600)
	copy(data, []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	if err := os.WriteFile(fp, data, 0o600); err != nil {
		t.Fatalf("failed to write test image: %v", err)
	}

	fileURL := (&url.URL{Scheme: "file", Path: fp}).String()
	cleaned, imgs, err := Extract("before " + fileURL + " after")
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	if len(imgs) != 1 {
		t.Fatalf("imgs = %d, want 1", len(imgs))
	}
	if cleaned != "before  after" {
		t.Fatalf("cleaned = %q, want %q", cleaned, "before  after")
	}
}

func TestExtractWAV(t *testing.T) {
	dir := t.TempDir()
	fp := filepath.Join(dir, "sample.wav")
	data := make([]byte, 600)
	copy(data[:44], []byte{
		'R', 'I', 'F', 'F',
		0x58, 0x02, 0x00, 0x00,
		'W', 'A', 'V', 'E',
		'f', 'm', 't', ' ',
		0x10, 0x00, 0x00, 0x00,
		0x01, 0x00,
		0x01, 0x00,
		0x80, 0x3e, 0x00, 0x00,
		0x00, 0x7d, 0x00, 0x00,
		0x02, 0x00,
		0x10, 0x00,
		'd', 'a', 't', 'a',
		0x34, 0x02, 0x00, 0x00,
	})
	if err := os.WriteFile(fp, data, 0o600); err != nil {
		t.Fatalf("failed to write test audio: %v", err)
	}

	input := "before " + fp + " after"
	cleaned, imgs, err := Extract(input)
	if err != nil {
		t.Fatalf("err: %v", err)
	}
	if len(imgs) != 1 {
		t.Fatalf("imgs = %d, want 1", len(imgs))
	}
	if cleaned != "before  after" {
		t.Fatalf("cleaned = %q, want %q", cleaned, "before  after")
	}
}

func assertContains(t *testing.T, s, want string) {
	t.Helper()
	if !strings.Contains(s, want) {
		t.Fatalf("%q does not contain %q", s, want)
	}
}

func assertNotContains(t *testing.T, s, want string) {
	t.Helper()
	if strings.Contains(s, want) {
		t.Fatalf("%q unexpectedly contains %q", s, want)
	}
}

func assertNotContainsSlice(t *testing.T, ss []string, want string) {
	t.Helper()
	for _, s := range ss {
		if strings.Contains(s, want) {
			t.Fatalf("slice unexpectedly contains %q in %q", want, s)
		}
	}
}
