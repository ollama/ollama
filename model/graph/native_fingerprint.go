package graph

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
)

// NativeLibraryFingerprint hashes the loaded wrapper and core libraries.
// An absent core requires a legacy image with only system dependencies.
func NativeLibraryFingerprint(wrapperPath, corePath string) (string, error) {
	wrapper, wrapperInfo, err := nativeLibraryDigest(wrapperPath, corePath == "")
	if err != nil {
		return "", err
	}
	if corePath == "" {
		return hex.EncodeToString(wrapper), nil
	}
	core, coreInfo, err := nativeLibraryDigest(corePath, false)
	if err != nil {
		return "", err
	}
	if os.SameFile(wrapperInfo, coreInfo) {
		return hex.EncodeToString(wrapper), nil
	}
	h := sha256.New()
	h.Write([]byte("native-library-fingerprint-v1\x00"))
	h.Write(wrapper)
	h.Write(core)
	return hex.EncodeToString(h.Sum(nil)), nil
}

func nativeLibraryDigest(path string, legacy bool) ([]byte, os.FileInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	info, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	if !info.Mode().IsRegular() {
		f.Close()
		return nil, nil, fmt.Errorf("native library must be regular: %s", path)
	}
	if legacy {
		if err := validateLegacyNativeLibrary(f); err != nil {
			f.Close()
			return nil, nil, err
		}
	}
	h := sha256.New()
	_, readErr := io.Copy(h, f)
	closeErr := f.Close()
	if readErr != nil {
		return nil, nil, readErr
	}
	if closeErr != nil {
		return nil, nil, closeErr
	}
	return h.Sum(nil), info, nil
}
