package graph

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	containerHeaderSize    = 24
	maxContainerIndexBytes = 8 << 20
	maxGraphMemberBytes    = 128 << 20
)

// GraphLocation identifies an admitted logical graph in a physical file.
type GraphLocation struct {
	Path           string
	Offset, Length int64
	SHA256         string
}

// ContainerEntry describes a logical graph's byte range in a container.
type ContainerEntry struct {
	Name   string `json:"name"`
	Offset int64  `json:"offset"`
	Length int64  `json:"length"`
	SHA256 string `json:"sha256"`
}

// WriteContainer packs verbatim graph bytes in name order into a fresh file.
// Sources are never removed; failure removes only the incomplete destination.
func WriteContainer(path string, files []File, paths map[string]string) (result File, err error) {
	if !validMember(filepath.Base(path)) || !strings.HasSuffix(path, ".mlxpack") {
		return File{}, fmt.Errorf("invalid graph container filename")
	}
	files, err = containerFiles(files)
	if err != nil {
		return File{}, err
	}
	dst, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0o600)
	if err != nil {
		return File{}, err
	}
	defer func() {
		if closeErr := dst.Close(); err == nil {
			err = closeErr
		}
		if err != nil {
			_ = os.Remove(path)
			result = File{}
		}
	}()
	var header [containerHeaderSize]byte
	if _, err := dst.Write(header[:]); err != nil {
		return File{}, err
	}
	offset := int64(containerHeaderSize)
	entries := make([]ContainerEntry, 0, len(files))
	for _, f := range files {
		n, err := copyContainerMember(dst, paths[f.File], f)
		if err != nil {
			return File{}, err
		}
		entries = append(entries, ContainerEntry{Name: f.File, Offset: offset, Length: n, SHA256: f.SHA256})
		offset += n
	}
	index, err := json.Marshal(entries)
	if err != nil {
		return File{}, err
	}
	if len(index) > maxContainerIndexBytes {
		return File{}, fmt.Errorf("container index size limit")
	}
	if _, err := dst.Write(index); err != nil {
		return File{}, err
	}
	copy(header[:8], "MLXPACK1")
	binary.LittleEndian.PutUint64(header[8:16], uint64(offset))
	binary.LittleEndian.PutUint64(header[16:24], uint64(len(index)))
	if _, err := dst.WriteAt(header[:], 0); err != nil {
		return File{}, err
	}
	h := sha256.New()
	if _, err := io.Copy(h, io.NewSectionReader(dst, 0, offset+int64(len(index)))); err != nil {
		return File{}, err
	}
	return File{File: filepath.Base(path), SHA256: fmt.Sprintf("%x", h.Sum(nil))}, nil
}

func containerFiles(files []File) ([]File, error) {
	if len(files) == 0 {
		return nil, fmt.Errorf("empty container member catalog")
	}
	files = slices.Clone(files)
	slices.SortFunc(files, func(a, b File) int { return cmp.Compare(a.File, b.File) })
	for i, f := range files {
		if !validMember(f.File) || !strings.HasSuffix(f.File, ".mlxfn") || (i > 0 && files[i-1].File == f.File) {
			return nil, fmt.Errorf("invalid/duplicate container member %q", f.File)
		}
		if !validDigest(f.SHA256) {
			return nil, fmt.Errorf("invalid digest for %s", f.File)
		}
	}
	return files, nil
}

func copyContainerMember(dst io.Writer, path string, expected File) (int64, error) {
	src, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer src.Close()
	info, err := src.Stat()
	if err != nil {
		return 0, err
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > maxGraphMemberBytes {
		return 0, fmt.Errorf("invalid graph member file/size: %s", expected.File)
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(dst, h), io.LimitReader(src, info.Size()+1))
	if err != nil {
		return 0, err
	}
	if n != info.Size() {
		return 0, fmt.Errorf("graph member size changed: %s", expected.File)
	}
	if fmt.Sprintf("%x", h.Sum(nil)) != expected.SHA256 {
		return 0, fmt.Errorf("digest mismatch for %s", expected.File)
	}
	return n, nil
}

// ReadContainer reads only the header and bounded JSON index, not member data.
func ReadContainer(src io.ReaderAt, size int64) ([]ContainerEntry, error) {
	var header [containerHeaderSize]byte
	if size < containerHeaderSize {
		return nil, fmt.Errorf("truncated container header")
	}
	if _, err := io.ReadFull(io.NewSectionReader(src, 0, containerHeaderSize), header[:]); err != nil {
		return nil, err
	}
	if string(header[:8]) != "MLXPACK1" {
		return nil, fmt.Errorf("unsupported graph container magic/version")
	}
	offset, length := binary.LittleEndian.Uint64(header[8:16]), binary.LittleEndian.Uint64(header[16:24])
	if offset < containerHeaderSize || offset > uint64(size) || length == 0 || length > maxContainerIndexBytes || length != uint64(size)-offset {
		return nil, fmt.Errorf("invalid container index bounds")
	}
	index := make([]byte, int(length))
	if _, err := io.ReadFull(io.NewSectionReader(src, int64(offset), int64(length)), index); err != nil {
		return nil, err
	}
	var entries []ContainerEntry
	if err := strictJSON(index, &entries); err != nil {
		return nil, fmt.Errorf("container index: %w", err)
	}
	if len(entries) == 0 {
		return nil, fmt.Errorf("empty container index")
	}
	next := int64(containerHeaderSize)
	for i, entry := range entries {
		if !validMember(entry.Name) || !strings.HasSuffix(entry.Name, ".mlxfn") || (i > 0 && entries[i-1].Name >= entry.Name) {
			return nil, fmt.Errorf("invalid/unsorted container member %q", entry.Name)
		}
		if !validDigest(entry.SHA256) {
			return nil, fmt.Errorf("invalid digest for %s", entry.Name)
		}
		// Subtract only after validating the index offset and exact next range.
		if entry.Offset != next || entry.Length <= 0 || entry.Length > maxGraphMemberBytes || entry.Length > int64(offset)-next {
			return nil, fmt.Errorf("invalid container member bounds: %s", entry.Name)
		}
		next += entry.Length
	}
	if next != int64(offset) {
		return nil, fmt.Errorf("unindexed container payload")
	}
	return entries, nil
}

// VerifyContainer streams the physical and logical digests before admission.
func VerifyContainer(path string, expected File, files []File) (map[string]GraphLocation, error) {
	if !validMember(expected.File) || !strings.HasSuffix(expected.File, ".mlxpack") || !validDigest(expected.SHA256) {
		return nil, fmt.Errorf("invalid graph container identity")
	}
	files, err := containerFiles(files)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("graph container must be regular: %s", path)
	}
	entries, err := ReadContainer(f, info.Size())
	if err != nil {
		return nil, err
	}
	if len(entries) != len(files) {
		return nil, fmt.Errorf("container member closure mismatch")
	}
	for i, entry := range entries {
		if entry.Name != files[i].File || entry.SHA256 != files[i].SHA256 {
			return nil, fmt.Errorf("container member mismatch for %s", files[i].File)
		}
	}
	if err := verifyContainerRange(f, 0, info.Size(), expected); err != nil {
		return nil, err
	}
	locations := make(map[string]GraphLocation, len(entries))
	for _, entry := range entries {
		if err := verifyContainerRange(f, entry.Offset, entry.Length, File{File: entry.Name, SHA256: entry.SHA256}); err != nil {
			return nil, err
		}
		locations[entry.Name] = GraphLocation{Path: path, Offset: entry.Offset, Length: entry.Length, SHA256: entry.SHA256}
	}
	return locations, nil
}

func verifyContainerRange(src io.ReaderAt, offset, length int64, expected File) error {
	h := sha256.New()
	if _, err := io.CopyN(h, io.NewSectionReader(src, offset, length), length); err != nil {
		return fmt.Errorf("read %s: %w", expected.File, err)
	}
	if fmt.Sprintf("%x", h.Sum(nil)) != expected.SHA256 {
		return fmt.Errorf("digest mismatch for %s", expected.File)
	}
	return nil
}
