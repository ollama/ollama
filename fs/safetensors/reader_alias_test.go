package safetensors

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func TestPackedSafetensorsReaderAliasedSource(t *testing.T) {
	raw := []byte{1, 2, 3, 4}
	tensor := NewTensorDataFromBytes("original", "U8", []int32{4}, raw)
	alias := tensor.WithName("alias")
	packed, err := io.ReadAll(BuildPackedSafetensorsReader([]*TensorData{tensor, alias}))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "packed.safetensors")
	if err := os.WriteFile(path, packed, 0o600); err != nil {
		t.Fatal(err)
	}
	extractor, err := OpenForExtraction(path)
	if err != nil {
		t.Fatalf("packed aliased tensors should form a valid file: %v", err)
	}
	defer extractor.Close()
	for _, name := range []string{"original", "alias"} {
		got, err := extractor.GetTensor(name)
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(got.Reader())
		if err != nil || !bytes.Equal(data, raw) {
			t.Errorf("tensor %q = %v, %v; want %v", name, data, err, raw)
		}
	}
}

func TestSafetensorsReaderIndependentStreams(t *testing.T) {
	raw := []byte{11, 22, 33, 44}
	path := filepath.Join(t.TempDir(), "source.safetensors")
	createTestSafetensors(t, path, map[string]struct {
		dtype string
		shape []int32
		data  []byte
	}{"source": {dtype: "U8", shape: []int32{4}, data: raw}})
	extractor, err := OpenForExtraction(path)
	if err != nil {
		t.Fatal(err)
	}
	defer extractor.Close()
	for _, interleave := range []bool{false, true} {
		name := "sequential"
		if interleave {
			name = "interleaved"
		}
		t.Run(name, func(t *testing.T) {
			tensor, err := extractor.GetTensor("source")
			if err != nil {
				t.Fatal(err)
			}
			alias := tensor.WithName("alias")
			first, second := tensor.SafetensorsReader(), alias.SafetensorsReader()
			var prefix []byte
			if interleave {
				// Read the header and one byte of the first stream, then consume
				// the alias before finishing the first stream.
				prefix = make([]byte, tensor.SafetensorsSize()-tensor.Size+1)
				if _, err := io.ReadFull(first, prefix); err != nil {
					t.Fatal(err)
				}
			}
			var firstBytes, secondBytes []byte
			if interleave {
				secondBytes, err = io.ReadAll(second)
				if err == nil {
					firstBytes, err = io.ReadAll(first)
				}
			} else {
				firstBytes, err = io.ReadAll(first)
				if err == nil {
					secondBytes, err = io.ReadAll(second)
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			firstBytes = append(prefix, firstBytes...)
			for _, got := range [][]byte{firstBytes, secondBytes} {
				data, err := ExtractRawFromSafetensors(bytes.NewReader(got))
				if err != nil || !bytes.Equal(data, raw) {
					t.Errorf("wrapped stream payload = %v, %v; want %v", data, err, raw)
				}
			}
		})
	}
}

func TestSafetensorsReaderLeavesRawCursor(t *testing.T) {
	raw := []byte{1, 2, 3, 4}
	first := NewTensorDataFromBytes("first", "U8", []int32{2}, raw[:2])
	second := NewTensorDataFromBytes("second", "U8", []int32{2}, raw[2:])
	// The same behavior should hold for concatenated tensors backed by
	// multiple source sections, not just individual files or byte slices.
	tensor, err := ConcatTensorData("concat", "U8", []int32{4}, []*TensorData{first, second})
	if err != nil {
		t.Fatal(err)
	}
	reader := tensor.Reader()
	prefix := make([]byte, 1)
	if _, err := io.ReadFull(reader, prefix); err != nil || !bytes.Equal(prefix, raw[:1]) {
		t.Fatalf("reading first raw byte: %v, %v", prefix, err)
	}
	wrapped, err := ExtractRawFromSafetensors(tensor.SafetensorsReader())
	if err != nil || !bytes.Equal(wrapped, raw) {
		t.Fatalf("wrapped tensor = %v, %v; want %v", wrapped, err, raw)
	}
	remaining, err := io.ReadAll(reader)
	if err != nil || !bytes.Equal(remaining, raw[1:]) {
		t.Errorf("remaining raw payload = %v, %v; want %v", remaining, err, raw[1:])
	}
}
