package cmd

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/assert"
)

func TestExtractFilenames(t *testing.T) {
	// Unix style paths
	input := ` some preamble 
 ./relative\ path/one.png inbetween1 ./not a valid two.jpg inbetween2 ./1.svg
/unescaped space /three.jpeg inbetween3 /valid\ path/dir/four.png "./quoted with spaces/five.JPG
/unescaped space /six.webp inbetween6 /valid\ path/dir/seven.WEBP`
	res := extractFileNames(input)
	assert.Len(t, res, 7)
	assert.Contains(t, res[0], "one.png")
	assert.Contains(t, res[1], "two.jpg")
	assert.Contains(t, res[2], "three.jpeg")
	assert.Contains(t, res[3], "four.png")
	assert.Contains(t, res[4], "five.JPG")
	assert.Contains(t, res[5], "six.webp")
	assert.Contains(t, res[6], "seven.WEBP")
	assert.NotContains(t, res[4], '"')
	assert.NotContains(t, res, "inbetween1")
	assert.NotContains(t, res, "./1.svg")

	// Windows style paths
	input = ` some preamble
 c:/users/jdoe/one.png inbetween1 c:/program files/someplace/two.jpg inbetween2 
 /absolute/nospace/three.jpeg inbetween3 /absolute/with space/four.png inbetween4
./relative\ path/five.JPG inbetween5 "./relative with/spaces/six.png inbetween6
d:\path with\spaces\seven.JPEG inbetween7 c:\users\jdoe\eight.png inbetween8 
 d:\program files\someplace\nine.png inbetween9 "E:\program files\someplace\ten.PNG
c:/users/jdoe/eleven.webp inbetween11 c:/program files/someplace/twelve.WebP inbetween12
d:\path with\spaces\thirteen.WEBP some ending
`
	res = extractFileNames(input)
	assert.Len(t, res, 13)
	assert.NotContains(t, res, "inbetween2")
	assert.Contains(t, res[0], "one.png")
	assert.Contains(t, res[0], "c:")
	assert.Contains(t, res[1], "two.jpg")
	assert.Contains(t, res[1], "c:")
	assert.Contains(t, res[2], "three.jpeg")
	assert.Contains(t, res[3], "four.png")
	assert.Contains(t, res[4], "five.JPG")
	assert.Contains(t, res[5], "six.png")
	assert.Contains(t, res[6], "seven.JPEG")
	assert.Contains(t, res[6], "d:")
	assert.Contains(t, res[7], "eight.png")
	assert.Contains(t, res[7], "c:")
	assert.Contains(t, res[8], "nine.png")
	assert.Contains(t, res[8], "d:")
	assert.Contains(t, res[9], "ten.PNG")
	assert.Contains(t, res[9], "E:")
	assert.Contains(t, res[10], "eleven.webp")
	assert.Contains(t, res[10], "c:")
	assert.Contains(t, res[11], "twelve.WebP")
	assert.Contains(t, res[11], "c:")
	assert.Contains(t, res[12], "thirteen.WEBP")
	assert.Contains(t, res[12], "d:")
}

func writeTestImage(t *testing.T, fp string) {
	t.Helper()
	data := make([]byte, 600)
	copy(data, []byte{
		0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 'J', 'F', 'I', 'F',
		0x00, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0xff, 0xd9,
	})
	if err := os.MkdirAll(filepath.Dir(fp), 0o755); err != nil {
		t.Fatalf("failed to create test dir: %v", err)
	}
	if err := os.WriteFile(fp, data, 0o600); err != nil {
		t.Fatalf("failed to write test image: %v", err)
	}
}

// Ensure that file paths wrapped in single quotes are removed with the quotes.
func TestExtractFileDataRemovesQuotedFilepath(t *testing.T) {
	dir := t.TempDir()
	fp := filepath.Join(dir, "img.jpg")
	writeTestImage(t, fp)

	input := "before '" + fp + "' after"
	cleaned, imgs, err := extractFileData(input)
	assert.NoError(t, err)
	assert.Len(t, imgs, 1)
	assert.Equal(t, cleaned, "before  after")
}

func TestExtractFileDataShellQuotedApostrophe(t *testing.T) {
	dir := t.TempDir()
	fp := filepath.Join(dir, "jdoe's photo.jpg")
	writeTestImage(t, fp)

	// Linux terminals single-quote dragged paths and spell an embedded
	// apostrophe as '\'' (close quote, escape, reopen).
	quoted := "'" + strings.ReplaceAll(fp, "'", `'\''`) + "'"
	input := "describe this " + quoted + " please"

	cleaned, imgs, err := extractFileData(input)
	assert.NoError(t, err)
	assert.Len(t, imgs, 1)
	assert.Equal(t, "describe this  please", cleaned)
}

func TestExtractFileDataTildeEscapedPath(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	fp := filepath.Join(home, "Pictures", "CleanShot 2025-04-17 at 21.26.40.png")
	writeTestImage(t, fp)

	input := `describe ~/Pictures/CleanShot\ 2025-04-17\ at\ 21.26.40.png please`
	cleaned, imgs, err := extractFileData(input)
	assert.NoError(t, err)
	assert.Len(t, imgs, 1)
	assert.Equal(t, "describe  please", cleaned)
}

func TestEditInExternalEditorWhitespaceOnly(t *testing.T) {
	// A whitespace-only VISUAL or EDITOR is non-empty, so it bypasses the
	// editor == "" fallbacks, but strings.Fields collapses it to an empty
	// slice. Indexing that slice must not panic; it must return an error.
	cases := []struct {
		name   string
		visual string
		editor string
	}{
		{name: "VISUAL whitespace", visual: "\t "},
		{name: "EDITOR whitespace", editor: "\t "},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_EDITOR", "")
			t.Setenv("VISUAL", tt.visual)
			t.Setenv("EDITOR", tt.editor)
			_, err := editInExternalEditor("content")
			assert.Error(t, err)
		})
	}
}

func TestEditInExternalEditorParsesEditorWithArgs(t *testing.T) {
	// A well-formed editor command with arguments must still be parsed so
	// its binary is looked up (guards the normal path from regressing).
	t.Setenv("OLLAMA_EDITOR", "definitely-not-a-real-editor arg1")
	t.Setenv("VISUAL", "")
	t.Setenv("EDITOR", "")
	_, err := editInExternalEditor("content")
	assert.ErrorContains(t, err, "definitely-not-a-real-editor")
}

func TestExtractFileDataWAV(t *testing.T) {
	dir := t.TempDir()
	fp := filepath.Join(dir, "sample.wav")
	data := make([]byte, 600)
	copy(data[:44], []byte{
		'R', 'I', 'F', 'F',
		0x58, 0x02, 0x00, 0x00, // file size - 8
		'W', 'A', 'V', 'E',
		'f', 'm', 't', ' ',
		0x10, 0x00, 0x00, 0x00, // fmt chunk size
		0x01, 0x00, // PCM
		0x01, 0x00, // mono
		0x80, 0x3e, 0x00, 0x00, // 16000 Hz
		0x00, 0x7d, 0x00, 0x00, // byte rate
		0x02, 0x00, // block align
		0x10, 0x00, // 16-bit
		'd', 'a', 't', 'a',
		0x34, 0x02, 0x00, 0x00, // data size
	})
	if err := os.WriteFile(fp, data, 0o600); err != nil {
		t.Fatalf("failed to write test audio: %v", err)
	}

	input := "before " + fp + " after"
	cleaned, imgs, err := extractFileData(input)
	assert.NoError(t, err)
	assert.Len(t, imgs, 1)
	assert.Equal(t, "before  after", cleaned)
}

func TestSetUsageThinkingOptions(t *testing.T) {
	for _, tt := range []struct {
		name     string
		thinking *model.Thinking
		want     string
		bareHelp string
	}{
		{"requested example", &model.Thinking{Values: []any{false, "low", "high", "max"}, Default: "high"}, "Set thinking mode (false, low, high, max)", "Enable thinking (default: high)"},
		{"named levels", &model.Thinking{Values: []any{false, "low", "medium", "high", "xhigh", "max"}, Default: "high"}, "Set thinking mode (false, low, medium, high, xhigh, max)", "Enable thinking (default: high)"},
		{"boolean controls", &model.Thinking{Values: []any{false, true}, Default: true}, "Set thinking mode (false, true)", "Enable thinking (default: true)"},
		{"fixed thinking", &model.Thinking{Values: []any{true}, Default: true}, "Set thinking mode (true)", "Enable thinking (default: true)"},
		{"no metadata", nil, "", "Enable thinking"},
		{"invalid metadata", &model.Thinking{Values: []any{false, false}, Default: false}, "", "Enable thinking"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			writeSetUsage(&out, tt.thinking, false)
			if tt.want != "" {
				assert.Contains(t, out.String(), tt.want)
			}
			assert.Contains(t, out.String(), "/set think             "+tt.bareHelp)
			assert.Contains(t, out.String(), "/set nothink           Disable thinking")
			assert.NotContains(t, out.String(), "Alias for /set think false")
			assert.NotContains(t, out.String(), "No named thinking values advertised")
			if !tt.thinking.Valid() {
				assert.NotContains(t, out.String(), "/set think <value>")
			}
		})
	}
}

func TestSetUsageOmitsThinkingWhenUnsupported(t *testing.T) {
	for _, thinking := range []*model.Thinking{
		{Values: []any{false}, Default: false},
		nil,
	} {
		var out bytes.Buffer
		writeSetUsage(&out, thinking, true)
		assert.NotContains(t, out.String(), "/set think")
		assert.NotContains(t, out.String(), "/set nothink")
		assert.NotContains(t, out.String(), "No named thinking values advertised")
		assert.Contains(t, out.String(), "/set quiet")
	}
}

func TestSetInteractiveThinking(t *testing.T) {
	qwen := &model.Thinking{Values: []any{false, "low", "high"}, Default: "high"}
	for _, tt := range []struct {
		name     string
		command  string
		raw      string
		thinking *model.Thinking
		want     any
		wantErr  string
	}{
		{"bare think", "think", "", qwen, "high", ""},
		{"bare think named default", "think", "", &model.Thinking{Values: []any{false, "low", "medium", "high"}, Default: "medium"}, "medium", ""},
		{"bare think boolean default", "think", "", &model.Thinking{Values: []any{false, true}, Default: false}, false, ""},
		{"bare think without metadata", "think", "", nil, true, ""},
		{"explicit true", "think", "true", qwen, true, ""},
		{"explicit false", "think", "false", qwen, false, ""},
		{"nothink alias", "nothink", "", qwen, false, ""},
		{"named level", "think", "low", qwen, "low", ""},
		{"model-defined none", "think", "none", &model.Thinking{Values: []any{false, "none", "high"}, Default: "high"}, "none", ""},
		{"unknown level", "think", "randomvalue", qwen, nil, "supported: false, low, high"},
		{"unsupported off", "think", "off", qwen, nil, "supported: false, low, high"},
		{"case sensitive", "think", "LOW", qwen, nil, "supported: false, low, high"},
		{"missing metadata", "think", "low", nil, nil, "does not advertise levels"},
		{"invalid metadata", "think", "low", &model.Thinking{Values: []any{false, false}, Default: false}, nil, "does not advertise levels"},
		{"boolean without metadata", "think", "false", nil, false, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			opts := runOptions{Think: &api.ThinkValue{Value: "high"}, ThinkingControls: tt.thinking}
			err := setInteractiveThinking(&opts, tt.command, tt.raw)
			if tt.wantErr != "" {
				assert.ErrorContains(t, err, tt.wantErr)
				assert.Equal(t, "high", opts.Think.Value)
				return
			}
			assert.NoError(t, err)
			assert.Equal(t, tt.want, opts.Think.Value)
		})
	}
}

func TestSetInteractiveThinkingUnsupportedModel(t *testing.T) {
	for _, tt := range []struct {
		command string
		raw     string
	}{
		{"think", ""},
		{"think", "true"},
		{"think", "false"},
		{"think", "high"},
		{"nothink", ""},
	} {
		t.Run(tt.command+"/"+tt.raw, func(t *testing.T) {
			opts := runOptions{Model: "molmo3", NoThinking: true}
			err := setInteractiveThinking(&opts, tt.command, tt.raw)
			assert.ErrorContains(t, err, `"molmo3" does not support thinking`)
			assert.Nil(t, opts.Think)
		})
	}

	opts := runOptions{Model: "molmo3", NoThinking: true, Think: &api.ThinkValue{Value: "high"}}
	err := setInteractiveThinking(&opts, "think", "low")
	assert.ErrorContains(t, err, `"molmo3" does not support thinking`)
	assert.Equal(t, "high", opts.Think.Value)
}

func TestResetThinkingForLoadedModel(t *testing.T) {
	for _, tt := range []struct {
		name string
		old  any
		caps []model.Capability
		want any
	}{
		{"explicit on to nonthinking", "high", []model.Capability{model.CapabilityCompletion}, nil},
		{"implicit on to nonthinking", true, []model.Capability{model.CapabilityCompletion}, nil},
		{"explicit off to thinking", false, []model.Capability{model.CapabilityCompletion, model.CapabilityThinking}, true},
		{"named level to another thinker", "high", []model.Capability{model.CapabilityCompletion, model.CapabilityThinking}, true},
		{"thinking to decision", "high", []model.Capability{model.CapabilityDecision}, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			opts := runOptions{Think: &api.ThinkValue{Value: tt.old}}
			if err := resetThinkingForLoadedModel(&opts, tt.caps); err != nil {
				t.Fatal(err)
			}
			if tt.want == nil {
				assert.Nil(t, opts.Think)
			} else {
				assert.Equal(t, tt.want, opts.Think.Value)
			}
		})
	}
}

func TestSupportsInteractiveChat(t *testing.T) {
	for _, tt := range []struct {
		name string
		caps []model.Capability
		want bool
	}{
		{"legacy server without capabilities", nil, true},
		{"chat", []model.Capability{model.CapabilityCompletion}, true},
		{"decision", []model.Capability{model.CapabilityDecision}, true},
		{"chat and speech", []model.Capability{model.CapabilityCompletion, model.CapabilitySpeech}, true},
		{"speech only", []model.Capability{model.CapabilitySpeech}, false},
		{"embedding only", []model.Capability{model.CapabilityEmbedding}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, supportsInteractiveChat(tt.caps))
		})
	}
}
