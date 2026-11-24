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
	"strings"
	"testing"
)

// Build independent wire bytes so malformed-reader tests do not rely on the writer.
func containerBytes(t *testing.T, payload []byte, entries []ContainerEntry) []byte {
	t.Helper()
	index, err := json.Marshal(entries)
	if err != nil {
		t.Fatal(err)
	}
	return containerIndexBytes(payload, index)
}

func containerIndexBytes(payload, index []byte) []byte {
	data := []byte("MLXPACK1")
	data = binary.LittleEndian.AppendUint64(data, uint64(24+len(payload)))
	data = binary.LittleEndian.AppendUint64(data, uint64(len(index)))
	data = append(data, payload...)
	return append(data, index...)
}

func TestReadContainerRejectsMalformed(t *testing.T) {
	base := []ContainerEntry{{Name: "a.mlxfn", Offset: 24, Length: 1, SHA256: testHash}, {Name: "b.mlxfn", Offset: 25, Length: 1, SHA256: testHash}}
	valid := containerBytes(t, []byte("ab"), base)
	if _, err := ReadContainer(bytes.NewReader(valid), int64(len(valid))); err != nil {
		t.Fatalf("positive control: %v", err)
	}
	for _, tc := range []struct {
		name   string
		mutate func([]ContainerEntry)
	}{
		{"duplicate member", func(e []ContainerEntry) { e[1].Name = e[0].Name }},
		{"unsorted", func(e []ContainerEntry) { e[0].Name, e[1].Name = e[1].Name, e[0].Name }},
		{"traversal", func(e []ContainerEntry) { e[0].Name = "../a.mlxfn" }},
		{"absolute", func(e []ContainerEntry) { e[0].Name = "/a.mlxfn" }},
		{"nested", func(e []ContainerEntry) { e[0].Name = "a/b.mlxfn" }},
		{"suffix", func(e []ContainerEntry) { e[0].Name = "a.json" }},
		{"missing name", func(e []ContainerEntry) { e[0].Name = "" }},
		{"bad hash", func(e []ContainerEntry) { e[0].SHA256 = "bad" }},
		{"uppercase hash", func(e []ContainerEntry) { e[0].SHA256 = strings.ToUpper(testHash) }},
		{"negative offset", func(e []ContainerEntry) { e[0].Offset = -1 }},
		{"header overlap", func(e []ContainerEntry) { e[0].Offset = 23 }},
		{"gap", func(e []ContainerEntry) { e[1].Offset++ }},
		{"overlap", func(e []ContainerEntry) { e[1].Offset-- }},
		{"zero length", func(e []ContainerEntry) { e[0].Length = 0 }},
		{"negative length", func(e []ContainerEntry) { e[0].Length = -1 }},
		{"member limit", func(e []ContainerEntry) { e[0].Length = 128<<20 + 1 }},
		{"index overlap", func(e []ContainerEntry) { e[1].Length++ }},
		{"offset overflow", func(e []ContainerEntry) { e[1].Offset = 1<<63 - 1 }},
		{"length overflow", func(e []ContainerEntry) { e[1].Length = 1<<63 - 1 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			entries := slices.Clone(base)
			tc.mutate(entries)
			data := containerBytes(t, []byte("ab"), entries)
			if _, err := ReadContainer(bytes.NewReader(data), int64(len(data))); err == nil {
				t.Fatal("accepted malformed member index")
			}
		})
	}
	for _, tc := range []struct {
		name string
		data []byte
	}{
		{"unindexed payload", containerBytes(t, []byte("abc"), base)},
		{"empty index", containerBytes(t, nil, []ContainerEntry{})},
		{"null index", containerIndexBytes(nil, []byte("null"))},
		{"unknown key", containerIndexBytes([]byte("a"), []byte(fmt.Sprintf(`[{"name":"a.mlxfn","offset":24,"length":1,"sha256":%q,"extra":true}]`, testHash)))},
		{"duplicate key", containerIndexBytes([]byte("a"), []byte(fmt.Sprintf(`[{"name":"a.mlxfn","name":"b.mlxfn","offset":24,"length":1,"sha256":%q}]`, testHash)))},
		{"trailing JSON", containerIndexBytes([]byte("ab"), []byte(`[] {}`))},
		{"truncated header", valid[:23]},
		{"truncated index", valid[:len(valid)-1]},
		{"trailing bytes", append(slices.Clone(valid), 'x')},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ReadContainer(bytes.NewReader(tc.data), int64(len(tc.data))); err == nil {
				t.Fatal("accepted malformed container")
			}
		})
	}
	for _, tc := range []struct {
		name   string
		mutate func([]byte)
	}{
		{"magic", func(b []byte) { b[0] = 'X' }},
		{"version", func(b []byte) { b[7] = '2' }},
		{"index inside header", func(b []byte) {
			binary.LittleEndian.PutUint64(b[8:16], 8)
			binary.LittleEndian.PutUint64(b[16:24], uint64(len(b)-8))
		}},
		{"offset wrap", func(b []byte) { binary.LittleEndian.PutUint64(b[8:16], ^uint64(0)) }},
		{"length wrap", func(b []byte) { binary.LittleEndian.PutUint64(b[16:24], ^uint64(0)) }},
		{"index limit", func(b []byte) { binary.LittleEndian.PutUint64(b[16:24], 8<<20+1) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := slices.Clone(valid)
			tc.mutate(data)
			if _, err := ReadContainer(bytes.NewReader(data), int64(len(data))); err == nil {
				t.Fatal("accepted malformed header")
			}
		})
	}
}

// Reject any attempt to read payloads, including across a requested range edge.
type containerIndexReader struct {
	header, index []byte
	offset        int64
}

func (r containerIndexReader) ReadAt(p []byte, off int64) (int, error) {
	if off >= 0 && off <= int64(len(r.header)) && int64(len(p)) <= int64(len(r.header))-off {
		return bytes.NewReader(r.header).ReadAt(p, off)
	}
	if off >= r.offset && off-r.offset <= int64(len(r.index)) && int64(len(p)) <= int64(len(r.index))-(off-r.offset) {
		return bytes.NewReader(r.index).ReadAt(p, off-r.offset)
	}
	return 0, fmt.Errorf("unexpected payload read at %d: %w", off, io.ErrUnexpectedEOF)
}

func TestReadContainerIndexOnlyWithoutWholePackCap(t *testing.T) {
	// A logical pack larger than 4 GiB costs only its tiny index to inspect.
	entries := make([]ContainerEntry, 40)
	offset := int64(24)
	for i := range entries {
		entries[i] = ContainerEntry{Name: fmt.Sprintf("member-%02d.mlxfn", i), Offset: offset, Length: 128 << 20, SHA256: testHash}
		offset += entries[i].Length
	}
	index, err := json.Marshal(entries)
	if err != nil {
		t.Fatal(err)
	}
	header := []byte("MLXPACK1")
	header = binary.LittleEndian.AppendUint64(header, uint64(offset))
	header = binary.LittleEndian.AppendUint64(header, uint64(len(index)))
	got, err := ReadContainer(containerIndexReader{header: header, index: index, offset: offset}, offset+int64(len(index)))
	if err != nil || !slices.Equal(got, entries) {
		t.Fatalf("bounded index-only read: entries=%v err=%v", got, err)
	}
}

func TestWriteContainerRejectsInvalidSources(t *testing.T) {
	for _, mode := range []string{"empty", "hash", "invalid digest", "duplicate", "traversal", "suffix", "missing", "directory", "oversize", "empty catalog", "destination suffix"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			source := filepath.Join(dir, "source.mlxfn")
			data := []byte("unaltered source")
			if mode == "empty" {
				data = nil
			}
			if err := os.WriteFile(source, data, 0o600); err != nil {
				t.Fatal(err)
			}
			files := []File{{File: "source.mlxfn", SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}}
			paths := map[string]string{files[0].File: source}
			dest := filepath.Join(dir, "graphs.mlxpack")
			switch mode {
			case "hash":
				files[0].SHA256 = testHash
			case "invalid digest":
				files[0].SHA256 = "invalid"
			case "duplicate":
				files = append(files, files[0])
			case "traversal", "suffix":
				files[0].File = "../source.mlxfn"
				if mode == "suffix" {
					files[0].File = "source.json"
				}
				paths = map[string]string{files[0].File: source}
			case "missing":
				paths = nil
			case "directory":
				paths[files[0].File] = dir
			case "oversize":
				if err := os.Truncate(source, 128<<20+1); err != nil {
					t.Fatal(err)
				}
			case "empty catalog":
				files = nil
			case "destination suffix":
				dest = filepath.Join(dir, "graphs.json")
			}
			before, err := os.Stat(source)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := WriteContainer(dest, files, paths); err == nil {
				t.Fatal("accepted invalid container source")
			}
			if _, err := os.Lstat(dest); !os.IsNotExist(err) {
				t.Fatalf("left incomplete destination: %v", err)
			}
			after, err := os.Stat(source)
			if err != nil || !os.SameFile(before, after) || before.Size() != after.Size() || !before.ModTime().Equal(after.ModTime()) {
				t.Fatalf("changed source identity: %v", err)
			}
		})
	}
}

func TestWriteContainerNeverClobbers(t *testing.T) {
	for _, alias := range []bool{false, true} {
		t.Run(fmt.Sprint(alias), func(t *testing.T) {
			dir := t.TempDir()
			source := filepath.Join(dir, "source.mlxfn")
			data := []byte("preserve me")
			if err := os.WriteFile(source, data, 0o600); err != nil {
				t.Fatal(err)
			}
			dest := filepath.Join(dir, "graphs.mlxpack")
			if alias {
				if err := os.Symlink(source, dest); err != nil {
					t.Fatal(err)
				}
			} else if err := os.WriteFile(dest, data, 0o600); err != nil {
				t.Fatal(err)
			}
			files := []File{{File: "source.mlxfn", SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}}
			if _, err := WriteContainer(dest, files, map[string]string{files[0].File: source}); err == nil {
				t.Fatal("clobbered existing destination")
			}
			for _, path := range []string{source, dest} {
				got, err := os.ReadFile(path)
				if err != nil || !bytes.Equal(got, data) {
					t.Fatalf("changed %s: %v", path, err)
				}
			}
		})
	}
}

func TestVerifyContainerIntegrity(t *testing.T) {
	for _, mode := range []string{"valid blob path", "whole digest", "member digest", "index digest", "missing member", "extra member", "wrong name", "duplicate declaration", "bad declaration hash", "bad physical identity", "structure"} {
		t.Run(mode, func(t *testing.T) {
			entries := []ContainerEntry{
				{Name: "a.mlxfn", Offset: 24, Length: 1, SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("a")))},
				{Name: "b.mlxfn", Offset: 25, Length: 1, SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("b")))},
			}
			files := []File{{File: entries[1].Name, SHA256: entries[1].SHA256}, {File: entries[0].Name, SHA256: entries[0].SHA256}}
			payload := []byte("ab")
			want := ""
			switch mode {
			case "whole digest":
				want = "digest mismatch for graphs.mlxpack"
			case "member digest":
				payload[0] = 'x'
				want = "digest mismatch for a.mlxfn"
			case "index digest":
				entries[0].SHA256 = testHash
				want = "member mismatch"
			case "missing member":
				entries = entries[:1]
				payload = payload[:1]
				want = "member closure"
			case "extra member":
				files = files[:1]
				want = "member closure"
			case "wrong name":
				files[1].File = "c.mlxfn"
				want = "member mismatch"
			case "duplicate declaration":
				files[1] = files[0]
				want = "duplicate"
			case "bad declaration hash":
				files[1].SHA256 = "invalid"
				want = "invalid digest"
			case "bad physical identity":
				want = "invalid graph container"
			case "structure":
				entries[0].Offset++
				want = "bounds"
			}
			data := containerBytes(t, payload, entries)
			expected := File{File: "graphs.mlxpack", SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
			if mode == "whole digest" {
				expected.SHA256 = testHash
			}
			if mode == "bad physical identity" {
				expected.File = "../graphs.mlxpack"
			}
			// Physical storage may be a content-addressed blob, not the package name.
			path := filepath.Join(t.TempDir(), "sha256-blob")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			got, err := VerifyContainer(path, expected, files)
			if want != "" {
				if err == nil || !strings.Contains(err.Error(), want) || got != nil {
					t.Fatalf("want %q with no locations, got %v %v", want, got, err)
				}
				return
			}
			if err != nil || len(got) != len(files) || got["a.mlxfn"].Path != path {
				t.Fatalf("valid blob verification: %v %v", got, err)
			}
		})
	}
}

func TestContainerRoundTrip(t *testing.T) {
	dir := t.TempDir()
	contents := map[string][]byte{"z.mlxfn": []byte("last graph\x00"), "a.mlxfn": []byte("first graph\xff")}
	files := []File{}
	paths := map[string]string{}
	for _, name := range []string{"z.mlxfn", "a.mlxfn"} {
		paths[name] = filepath.Join(dir, name)
		if err := os.WriteFile(paths[name], contents[name], 0o600); err != nil {
			t.Fatal(err)
		}
		files = append(files, File{File: name, SHA256: fmt.Sprintf("%x", sha256.Sum256(contents[name]))})
	}
	original := slices.Clone(files)
	path := filepath.Join(dir, "graphs.mlxpack")
	packed, err := WriteContainer(path, files, paths)
	if err != nil {
		t.Fatalf("WriteContainer: %v", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if packed != (File{File: "graphs.mlxpack", SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}) {
		t.Fatalf("wrong physical identity: %+v", packed)
	}
	payload := append(slices.Clone(contents["a.mlxfn"]), contents["z.mlxfn"]...)
	if len(data) < 24 || string(data[:8]) != "MLXPACK1" || binary.LittleEndian.Uint64(data[8:16]) != uint64(24+len(payload)) || binary.LittleEndian.Uint64(data[16:24]) != uint64(len(data)-24-len(payload)) || !bytes.Equal(data[24:24+len(payload)], payload) {
		t.Fatal("header/payload layout does not preserve sorted verbatim members")
	}
	entries, err := ReadContainer(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	want := []ContainerEntry{
		{Name: "a.mlxfn", Offset: 24, Length: int64(len(contents["a.mlxfn"])), SHA256: files[1].SHA256},
		{Name: "z.mlxfn", Offset: 24 + int64(len(contents["a.mlxfn"])), Length: int64(len(contents["z.mlxfn"])), SHA256: files[0].SHA256},
	}
	if !slices.Equal(entries, want) {
		t.Fatalf("index = %+v, want %+v", entries, want)
	}
	locations, err := VerifyContainer(path, packed, files)
	if err != nil {
		t.Fatal(err)
	}
	if len(locations) != len(want) {
		t.Fatalf("locations = %+v", locations)
	}
	for _, entry := range want {
		if locations[entry.Name] != (GraphLocation{Path: path, Offset: entry.Offset, Length: entry.Length, SHA256: entry.SHA256}) {
			t.Fatalf("wrong location for %s: %+v", entry.Name, locations[entry.Name])
		}
		got, err := os.ReadFile(paths[entry.Name])
		if err != nil || !bytes.Equal(got, contents[entry.Name]) {
			t.Fatalf("source changed: %s: %v", entry.Name, err)
		}
	}
	if !slices.Equal(files, original) {
		t.Fatal("writer mutated input catalog")
	}
	// Input ordering and physical destination name do not affect packed bytes.
	slices.Reverse(files)
	second := filepath.Join(dir, "second.mlxpack")
	if _, err := WriteContainer(second, files, paths); err != nil {
		t.Fatal(err)
	}
	other, err := os.ReadFile(second)
	if err != nil || !bytes.Equal(data, other) {
		t.Fatalf("nondeterministic container: %v", err)
	}
}
