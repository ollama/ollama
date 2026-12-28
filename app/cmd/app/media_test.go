//go:build windows || darwin

package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/app/webview"
	"github.com/ollama/ollama/mlxrunner/model/audio"
)

func TestDesktopMedia(t *testing.T) {
	dir := t.TempDir()
	clip := audio.EncodeWAV([]float32{0.1, 0.2, 0.05, 0}, 24000)
	path := filepath.Join(dir, "speech.wav")
	if err := writeSpeech(path, clip); err != nil {
		t.Fatal(err)
	}
	if err := writeSpeech(filepath.Join(dir, "speech"), audio.EncodeWAV([]float32{0.3}, 24000)); err == nil {
		t.Fatal("overwrote a destination that was not selected")
	}
	if err := writeSpeech(filepath.Join(dir, "new-file"), clip); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "new-file.wav")); err != nil {
		t.Fatal(err)
	}
	if err := writeSpeech(path, []byte("123")); err == nil {
		t.Fatal("accepted invalid audio")
	}
	if err := writeSpeech(filepath.Join(dir, "test.txt"), clip); err == nil {
		t.Fatal("accepted wrong extension")
	}
	saved, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(saved, clip) {
		t.Fatal("wrong WAV content")
	}
	files, err := readDesktopFile(path, desktopExtensions("audio"))
	if err != nil || files.Filename != "speech.wav" || files.DataURL != "data:audio/wave;base64,"+base64.StdEncoding.EncodeToString(clip) {
		t.Fatal(files, err)
	}
	if _, err := readDesktopFile(path, desktopExtensions("image")); err == nil {
		t.Fatal("wrong file type")
	}
	for _, ext := range []string{"png", "wav", "mp3", "m4a"} {
		invalid := filepath.Join(dir, "invalid."+ext)
		if err := os.WriteFile(invalid, []byte("not a media file"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := readDesktopFile(invalid, desktopExtensions("media")); err == nil {
			t.Fatalf("invalid %s accepted", ext)
		}
	}
	for _, tc := range []struct{ name, header, mime string }{
		{"memo.M4A", "\x00\x00\x00\x18ftypM4A ", "audio/mp4"},
		{"voice.mp3", "ID3\x04\x00", "audio/mpeg"},
		{"no-tags.mp3", "\xff\xfb\x90\x00", "audio/mpeg"},
	} {
		src := filepath.Join(dir, tc.name)
		if err := os.WriteFile(src, []byte(tc.header), 0o600); err != nil {
			t.Fatal(err)
		}
		for _, kind := range []string{"audio", "media", "chat"} {
			item, err := readDesktopFile(src, desktopExtensions(kind))
			if err != nil || !strings.HasPrefix(item.DataURL, "data:"+tc.mime+";base64,") {
				t.Fatal(kind, item, err)
			}
		}
		if _, err := readDesktopFile(src, desktopExtensions("image")); err == nil {
			t.Fatalf("audio accepted as image: %s", tc.name)
		}
	}
	if err := os.Truncate(path, maxDesktopFile+1); err != nil {
		t.Fatal(err)
	}
	if _, err := readDesktopFile(path, desktopExtensions("media")); err == nil {
		t.Fatal("accepted oversized audio")
	}
}

func TestDesktopSelection(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "note.txt")
	data := bytes.Repeat([]byte("Text"), 1251)
	if err := os.WriteFile(file, data, 0o600); err != nil {
		t.Fatal(err)
	}
	paths := []string{file, file}
	budget := int64(2 * len(data))
	files, err := readDesktopFiles(paths, desktopExtensions("chat"), budget)
	if err != nil || len(files) != 2 || !strings.HasSuffix(files[0].DataURL, base64.StdEncoding.EncodeToString(data)) {
		t.Fatal("incomplete picker result", err)
	}
	payload, err := json.Marshal(files)
	if err != nil || bytes.Contains(payload, []byte(dir)) || bytes.Contains(payload, []byte(`"size":`)) {
		t.Fatal("unexpected picker metadata", err)
	}
	if files, err = readDesktopFiles(paths, desktopExtensions("chat"), budget-1); err == nil || files != nil {
		t.Fatal("returned an oversized selection")
	}
}

type pickerWindow struct {
	webview.WebView
	script string
}

func (v *pickerWindow) Eval(script string) { v.script = script }
func (v *pickerWindow) Dispatch(f func())  { f() }

func TestPickerWindowLifetime(t *testing.T) {
	old, current := &pickerWindow{}, &pickerWindow{}
	w := &Webview{webview: current}
	w.sendPickerResult(old, "__selectFilesCallback", "stale", nil)
	if old.script != "" || current.script != "" {
		t.Fatal("sent a picker result after its WebView was destroyed")
	}
	w.sendPickerResult(current, "__selectFilesCallback", "current", nil)
	if !strings.Contains(current.script, `"current"`) {
		t.Fatal("missing picker response")
	}
	project, err := w.Workspace.Select(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	w.windowClosed()
	if w.session != 1 || !strings.Contains(current.script, "ollama:closed") {
		t.Fatal("window close did not invalidate the UI session")
	}
	if _, err := w.Workspace.Preview(project.ID); err == nil {
		t.Fatal("the hidden window retained its folder")
	}
}
