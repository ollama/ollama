//go:build windows || darwin

package main

import (
	"bufio"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ollama/ollama/app/dialog"
	"github.com/ollama/ollama/app/webview"
)

const (
	maxDesktopFile = 10 << 20
	// A native selection crosses the WebView bridge as a single JSON value.
	maxDesktopSelection = 32 << 20
)

type desktopFile struct {
	Filename string `json:"filename"`
	DataURL  string `json:"dataURL"`
	size     int64
}

var documentExtensions = []string{
	"pdf", "docx", "txt", "md", "csv", "json", "xml", "html", "htm",
	"js", "jsx", "ts", "tsx", "py", "java", "cpp", "c", "cc", "h", "cs", "php", "rb",
	"go", "rs", "swift", "kt", "scala", "sh", "bat", "yaml", "yml", "toml", "ini",
	"cfg", "conf", "log", "rtf",
}

func desktopExtensions(kind string) []string {
	images := []string{"png", "jpg", "jpeg", "webp"}
	audio := []string{"wav", "mp3", "m4a"}
	switch kind {
	case "image":
		return images
	case "audio":
		return audio
	case "media":
		return append(images, audio...)
	case "chat":
		return append(append(images, audio...), documentExtensions...)
	default:
		return nil
	}
}

func readDesktopFile(path string, allowed []string) (*desktopFile, error) {
	name := filepath.Base(path)
	ext := strings.ToLower(strings.TrimPrefix(filepath.Ext(name), "."))
	if !slices.Contains(allowed, ext) {
		return nil, fmt.Errorf("%s is not a supported file", name)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("couldn’t open %s", name)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return nil, fmt.Errorf("couldn’t read %s", name)
	}
	if info.Size() > maxDesktopFile {
		return nil, fmt.Errorf("%s exceeds 10 MB", name)
	}
	reader := bufio.NewReader(f)
	data, err := reader.Peek(int(min(info.Size(), 512)))
	if err != nil {
		return nil, fmt.Errorf("couldn’t read %s", name)
	}
	contentType := http.DetectContentType(data)
	switch ext {
	case "wav":
		if contentType != "audio/wave" {
			return nil, fmt.Errorf("%s is not a valid WAV file", name)
		}
	case "mp3":
		if len(data) < 4 || !(string(data[:3]) == "ID3" || (data[0] == 0xff && data[1]&0xe0 == 0xe0)) {
			return nil, fmt.Errorf("%s is not a valid MP3 file", name)
		}
		contentType = "audio/mpeg"
	case "m4a":
		if len(data) < 12 || string(data[4:8]) != "ftyp" {
			return nil, fmt.Errorf("%s is not a valid M4A file", name)
		}
		contentType = "audio/mp4"
	case "png", "jpg", "jpeg", "webp":
		if contentType != "image/png" && contentType != "image/jpeg" && contentType != "image/webp" {
			return nil, fmt.Errorf("%s is not a supported image", name)
		}
	}
	// Stream into the final data URL instead of keeping both the raw file
	// and a separate encoded copy alive while building the picker response.
	prefix := "data:" + contentType + ";base64,"
	var url strings.Builder
	url.Grow(len(prefix) + base64.StdEncoding.EncodedLen(int(info.Size())))
	url.WriteString(prefix)
	enc := base64.NewEncoder(base64.StdEncoding, &url)
	n, err := io.Copy(enc, io.LimitReader(reader, info.Size()+1))
	if err != nil || enc.Close() != nil || n != info.Size() {
		return nil, fmt.Errorf("couldn’t read %s", name)
	}
	return &desktopFile{Filename: name, DataURL: url.String(), size: n}, nil
}

func readDesktopFiles(paths []string, allowed []string, remaining int64) ([]*desktopFile, error) {
	var files []*desktopFile
	for _, path := range paths {
		item, err := readDesktopFile(path, allowed)
		if err != nil {
			return nil, err
		}
		remaining -= item.size
		if remaining < 0 {
			return nil, fmt.Errorf("choose up to %d MB of files at a time", maxDesktopSelection>>20)
		}
		files = append(files, item)
	}
	return files, nil
}

// Only the native save dialog supplies a destination. Finish writing before
// replacing an existing WAV the user confirmed in the dialog.
func writeSpeech(path string, data []byte) error {
	addSuffix := filepath.Ext(path) == ""
	if addSuffix {
		path += ".wav"
	}
	if !strings.EqualFold(filepath.Ext(path), ".wav") || len(data) <= 44 || http.DetectContentType(data) != "audio/wave" {
		return errors.New("choose a WAV filename for this recording")
	}
	file, err := os.CreateTemp(filepath.Dir(path), ".ollama-speech-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	_, err = file.Write(data)
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	if addSuffix {
		// The save panel never confirmed replacing the suffixed filename.
		return os.Link(file.Name(), path)
	}
	return os.Rename(file.Name(), path)
}

// Dispatch only to the window that opened the dialog. A native file dialog
// can outlive the WebView that requested it.
func (w *Webview) sendPickerResult(wv webview.WebView, callback string, value any, err error) {
	if errors.Is(err, dialog.ErrCancelled) {
		value = nil
	} else if err != nil {
		value = map[string]string{"error": err.Error()}
	}
	deliver := pickerReply(wv, callback, value)
	w.mutex.Lock()
	defer w.mutex.Unlock()
	if w.webview == wv {
		wv.Dispatch(deliver)
	}
}

// Prepare the script before dispatching to the UI thread. Only fixed callback
// names are used and all file data is JSON-encoded.
func pickerReply(wv webview.WebView, callback string, value any) func() {
	var script strings.Builder
	script.WriteString("window." + callback + "?.(")
	_ = json.NewEncoder(&script).Encode(value)
	script.WriteByte(')')
	return func() { wv.Eval(script.String()) }
}

func (w *Webview) bindDesktopMedia(wv webview.WebView) {
	send := func(callback string, value any, err error) {
		w.sendPickerResult(wv, callback, value, err)
	}
	selectFiles := func(kind string, multiple bool) {
		callback := "__selectMediaCallback"
		if multiple {
			callback = "__selectFilesCallback"
		}
		allowed := desktopExtensions(kind)
		if len(allowed) == 0 || (!multiple && kind == "chat") {
			send(callback, nil, errors.New("unsupported media type"))
			return
		}
		chooser := dialog.File().Filter("Supported Files", allowed...).Title("Select Files")
		if !multiple {
			path, err := chooser.Title("Choose Media").Load()
			if err != nil {
				send(callback, nil, err)
				return
			}
			item, err := readDesktopFile(path, allowed)
			send(callback, item, err)
			return
		}
		paths, err := chooser.LoadMultiple()
		if err != nil {
			send(callback, nil, err)
			return
		}
		files, err := readDesktopFiles(paths, allowed, maxDesktopSelection)
		send(callback, files, err)
	}
	wv.Bind("selectFiles", func() { go selectFiles("chat", true) })
	wv.Bind("selectMedia", func(kind string) { go selectFiles(kind, false) })
	wv.Bind("saveSpeech", func(encoded string) {
		go func() {
			const callback = "__saveSpeechCallback"
			data, err := base64.StdEncoding.DecodeString(encoded)
			if err != nil || len(data) <= 44 || http.DetectContentType(data) != "audio/wave" {
				send(callback, nil, errors.New("invalid WAV data"))
				return
			}
			path, err := dialog.File().Filter("WAV audio", "wav").SetStartFile("Speech.wav").Title("Save Speech").Save()
			if err != nil {
				send(callback, nil, err)
				return
			}
			if err := writeSpeech(path, data); errors.Is(err, os.ErrExist) {
				send(callback, nil, errors.New("a WAV file with that name already exists. Choose a different name or select the file to replace it"))
				return
			} else if err != nil {
				send(callback, nil, errors.New("couldn’t save this WAV file. Choose a writable location and a .wav filename"))
				return
			}
			send(callback, true, nil)
		}()
	})
}
