package graph

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
)

// Admission contains resolved paths. Keep the directory immutable while loaded.
// Recheck detects accidental replacement, not a hostile concurrent writer.
type Admission struct {
	Descriptor     Descriptor
	GraphPaths     map[string]string // Physical storage names, not packed logical members.
	GraphLocations map[string]GraphLocation
	WeightPaths    map[string]string
	identities     map[string]os.FileInfo
}

// Admit checks all metadata and selected physical headers before native import.
// Explicit shard symlinks may reference an external read-only checkpoint.
func Admit(dir, nativeLibrarySHA256 string) (*Admission, error) {
	data, err := readBounded(filepath.Join(dir, "graph.json"), MaxDescriptorBytes)
	if err != nil {
		return nil, err
	}
	d, err := Read(bytes.NewReader(data), nativeLibrarySHA256)
	if err != nil {
		return nil, err
	}
	a := &Admission{Descriptor: d, GraphPaths: map[string]string{}, GraphLocations: map[string]GraphLocation{}, WeightPaths: map[string]string{}, identities: map[string]os.FileInfo{}}
	if _, err := a.remember(filepath.Join(dir, "graph.json")); err != nil {
		return nil, err
	}
	graphs := d.GraphStorageFiles()
	files := append(slices.Clone(d.Assets), graphs...)
	for _, f := range files {
		path, err := a.remember(filepath.Join(dir, f.File))
		if err != nil {
			return nil, err
		}
		if d.GraphContainer != nil && f.File == d.GraphContainer.File {
			a.GraphLocations, err = VerifyContainer(path, f, d.GraphFiles())
			if err != nil {
				return nil, err
			}
			a.GraphPaths[f.File] = path
			continue
		}
		data, err := readBounded(path, 128<<20)
		if err != nil {
			return nil, err
		}
		if fmt.Sprintf("%x", sha256.Sum256(data)) != f.SHA256 {
			return nil, fmt.Errorf("digest mismatch for %s", f.File)
		}
		if slices.ContainsFunc(graphs, func(g File) bool { return g.File == f.File }) {
			a.GraphPaths[f.File] = path
			a.GraphLocations[f.File] = GraphLocation{Path: path, Length: int64(len(data)), SHA256: f.SHA256}
		}
	}
	if err := a.admitWeights(dir); err != nil {
		return nil, err
	}
	if err := a.Recheck(); err != nil {
		return nil, err
	}
	return a, nil
}

func (a *Admission) remember(path string) (string, error) {
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", err
	}
	resolved, err = filepath.Abs(resolved)
	if err != nil {
		return "", err
	}
	for _, p := range []string{path, resolved} {
		info, err := os.Stat(p)
		if err != nil {
			return "", err
		}
		if !info.Mode().IsRegular() {
			return "", fmt.Errorf("member must be regular: %s", p)
		}
		a.identities[p] = info
	}
	return resolved, nil
}

func (a *Admission) Recheck() error {
	for path, before := range a.identities {
		after, err := os.Stat(path)
		if err != nil {
			return err
		}
		if !os.SameFile(before, after) || before.Size() != after.Size() || !before.ModTime().Equal(after.ModTime()) {
			return fmt.Errorf("file changed after admission: %s", path)
		}
	}
	return nil
}

func readBounded(path string, limit int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > limit {
		return nil, fmt.Errorf("invalid file/size limit: %s", path)
	}
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > limit {
		return nil, fmt.Errorf("file size limit: %s", path)
	}
	return b, nil
}

func (a *Admission) admitWeights(dir string) error {
	data, err := readBounded(filepath.Join(dir, "model.safetensors.index.json"), 16<<20)
	if err != nil {
		return err
	}
	var index struct {
		Metadata  map[string]json.RawMessage `json:"metadata,omitempty"`
		WeightMap map[string]string          `json:"weight_map"`
	}
	if err := strictJSON(data, &index); err != nil {
		return fmt.Errorf("weight index: %w", err)
	}
	for name, shard := range index.WeightMap {
		if !validName(name) || !validMember(shard) {
			return fmt.Errorf("invalid weight name/shard %q", shard)
		}
	}
	headers := map[string]map[string]json.RawMessage{}
	payloads := map[string]int64{}
	for _, w := range a.Descriptor.Weights {
		shard := index.WeightMap[w.Tensor]
		if shard == "" {
			return fmt.Errorf("weight absent from index: %s", w.Tensor)
		}
		path, err := a.remember(filepath.Join(dir, shard))
		if err != nil {
			return err
		}
		if headers[shard] == nil {
			headers[shard], payloads[shard], err = readHeader(path)
			if err != nil {
				return err
			}
		}
		var h struct {
			DType   string  `json:"dtype"`
			Shape   []int   `json:"shape"`
			Offsets []int64 `json:"data_offsets"`
		}
		if err := strictJSON(headers[shard][w.Tensor], &h); err != nil {
			return fmt.Errorf("physical tensor %s: %w", w.Tensor, err)
		}
		size, err := a.Descriptor.weightSize(h.Shape, h.DType)
		if err != nil || h.DType != w.DType || !slices.Equal(h.Shape, w.Shape) || len(h.Offsets) != 2 || h.Offsets[0] < 0 || h.Offsets[1] < h.Offsets[0] || h.Offsets[1] > payloads[shard] || h.Offsets[1]-h.Offsets[0] != size {
			return fmt.Errorf("physical tensor mismatch: %s", w.Tensor)
		}
		a.WeightPaths[w.Name] = path
	}
	return nil
}

func readHeader(path string) (map[string]json.RawMessage, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, 0, err
	}
	var length uint64
	if err := binary.Read(f, binary.LittleEndian, &length); err != nil {
		return nil, 0, fmt.Errorf("header: %w", err)
	}
	if length == 0 || length > 16<<20 || int64(length)+8 > info.Size() {
		return nil, 0, fmt.Errorf("invalid safetensors header length")
	}
	data := make([]byte, int(length))
	if _, err := io.ReadFull(f, data); err != nil {
		return nil, 0, err
	}
	var header map[string]json.RawMessage
	if err := strictJSON(data, &header); err != nil {
		return nil, 0, fmt.Errorf("header: %w", err)
	}
	return header, info.Size() - 8 - int64(length), nil
}
