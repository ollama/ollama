//go:build linux

package main

import (
	"encoding/base64"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReadFilesFiltersAndEncodes(t *testing.T) {
	dir := t.TempDir()

	txt := filepath.Join(dir, "note.txt")
	if err := os.WriteFile(txt, []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	unsupported := filepath.Join(dir, "binary.exe")
	if err := os.WriteFile(unsupported, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	large := filepath.Join(dir, "large.txt")
	if err := os.WriteFile(large, make([]byte, maxAttachedFileSize+1), 0o644); err != nil {
		t.Fatal(err)
	}

	files := readFiles([]string{txt, unsupported, large, dir})
	if len(files) != 1 {
		t.Fatalf("readFiles returned %d files, want 1: %+v", len(files), files)
	}
	got := files[0]
	if got["filename"] != "note.txt" {
		t.Errorf("filename = %q, want note.txt", got["filename"])
	}
	if got["path"] != txt {
		t.Errorf("path = %q, want %q", got["path"], txt)
	}
	dataURL := got["dataURL"]
	if !strings.HasPrefix(dataURL, "data:text/plain") {
		t.Errorf("dataURL = %q, want text/plain", dataURL)
	}
	encoded := dataURL[strings.Index(dataURL, ",")+1:]
	decoded, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		t.Fatalf("decode data URL: %v", err)
	}
	if string(decoded) != "hello" {
		t.Errorf("decoded = %q, want hello", decoded)
	}
}
