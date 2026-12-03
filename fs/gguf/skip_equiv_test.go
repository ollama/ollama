package gguf

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// This file pins the observable behavior of reading key-values, skipped
// arrays, tensor infos and tensor data offsets, so that changes to the
// array-skipping fast path (readArrayString/skipString, bufferedReader offset
// accounting) can be checked against it. Files are hand-encoded so that
// versions 1, 2 and 3 and both byte orders are covered.

type skipKV struct {
	key  string
	kind uint32 // typeString, typeUint32, ..., typeArray
	elem uint32 // element kind when kind == typeArray
	val  any    // scalar, or a slice for arrays
}

type skipTensor struct {
	name  string
	shape []uint64
	fill  byte
}

type skipFile struct {
	version uint32
	order   binary.ByteOrder
	kvs     []skipKV
	tensors []skipTensor
}

type skipEncoded struct {
	path       string
	dataOffset int64
	// payloads maps tensor name to the exact bytes stored for it.
	payloads map[string][]byte
	// offsets maps tensor name to its offset relative to the data section.
	offsets map[string]uint64
}

type skipEncoder struct {
	b *bytes.Buffer
	f skipFile
}

func (e *skipEncoder) raw(v any) {
	if err := binary.Write(e.b, e.f.order, v); err != nil {
		panic(err)
	}
}

func (e *skipEncoder) str(s string) {
	if e.f.version == 1 {
		e.raw(uint64(len(s) + 1))
		e.b.WriteString(s)
		e.b.WriteByte(0)
		return
	}
	e.raw(uint64(len(s)))
	e.b.WriteString(s)
}

func (e *skipEncoder) scalar(kind uint32, v any) {
	switch kind {
	case typeString:
		e.str(v.(string))
	case typeBool:
		e.raw(v.(bool))
	default:
		e.raw(v)
	}
}

func (e *skipEncoder) kv(kv skipKV) {
	e.str(kv.key)
	e.raw(kv.kind)
	if kv.kind != typeArray {
		e.scalar(kv.kind, kv.val)
		return
	}
	e.raw(kv.elem)
	switch s := kv.val.(type) {
	case []string:
		e.raw(uint64(len(s)))
		for _, v := range s {
			e.str(v)
		}
	case []uint32:
		e.raw(uint64(len(s)))
		for _, v := range s {
			e.raw(v)
		}
	case []int64:
		e.raw(uint64(len(s)))
		for _, v := range s {
			e.raw(v)
		}
	case []float32:
		e.raw(uint64(len(s)))
		for _, v := range s {
			e.raw(v)
		}
	case []bool:
		e.raw(uint64(len(s)))
		for _, v := range s {
			e.raw(v)
		}
	default:
		panic(fmt.Sprintf("unsupported array %T", kv.val))
	}
}

func writeSkipFile(t testing.TB, dir, name string, f skipFile) skipEncoded {
	t.Helper()
	e := &skipEncoder{b: &bytes.Buffer{}, f: f}
	if f.order == binary.BigEndian {
		e.b.WriteString("FUGG")
	} else {
		e.b.WriteString("GGUF")
	}
	e.raw(f.version)
	if f.version == 1 {
		e.raw(uint32(len(f.tensors)))
		e.raw(uint32(len(f.kvs)))
	} else {
		e.raw(uint64(len(f.tensors)))
		e.raw(uint64(len(f.kvs)))
	}
	for _, kv := range f.kvs {
		e.kv(kv)
	}

	enc := skipEncoded{payloads: map[string][]byte{}, offsets: map[string]uint64{}}
	var data bytes.Buffer
	for _, ti := range f.tensors {
		n := uint64(4)
		for _, d := range ti.shape {
			n *= d
		}
		e.str(ti.name)
		e.raw(uint32(len(ti.shape)))
		for _, d := range ti.shape {
			e.raw(d)
		}
		e.raw(uint32(TensorTypeF32))
		e.raw(uint64(data.Len()))
		enc.offsets[ti.name] = uint64(data.Len())

		payload := bytes.Repeat([]byte{ti.fill}, int(n))
		enc.payloads[ti.name] = payload
		data.Write(payload)
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
	}
	for e.b.Len()%32 != 0 {
		e.b.WriteByte(0)
	}
	enc.dataOffset = int64(e.b.Len())
	e.b.Write(data.Bytes())

	enc.path = filepath.Join(dir, name)
	if err := os.WriteFile(enc.path, e.b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return enc
}

func skipStrings(prefix string, n int) []string {
	s := make([]string, n)
	for i := range s {
		s[i] = fmt.Sprintf("%s%d", prefix, i)
	}
	return s
}

// skipFixture builds a file where every kind of array that the skip path
// touches is followed by more key-values and then tensors, so that any
// misaccounted byte shows up as a wrong later value or a wrong data offset.
func skipFixture(version uint32, order binary.ByteOrder) skipFile {
	long := strings.Repeat("L", 5000) // longer than the initial 4096 byte string buffer
	return skipFile{
		version: version,
		order:   order,
		kvs: []skipKV{
			{key: "general.architecture", kind: typeString, val: "llama"},
			{key: "llama.block_count", kind: typeUint32, val: uint32(2)},
			{key: "tokenizer.small", kind: typeArray, elem: typeString, val: skipStrings("s", 3)},
			{key: "after.small", kind: typeUint32, val: uint32(11)},
			{key: "tokenizer.at_limit", kind: typeArray, elem: typeString, val: skipStrings("l", 4)},
			{key: "after.at_limit", kind: typeUint32, val: uint32(12)},
			{key: "tokenizer.big", kind: typeArray, elem: typeString, val: append(skipStrings("b", 6), long, "é世界", "x")},
			{key: "after.big", kind: typeString, val: "marker-after-big"},
			{key: "tokenizer.empty", kind: typeArray, elem: typeString, val: []string{}},
			{key: "after.empty", kind: typeUint32, val: uint32(13)},
			{key: "tokenizer.big_with_empty_strings", kind: typeArray, elem: typeString, val: []string{"a", "", "b", "", "c", "", "d", "", "e"}},
			{key: "after.empty_strings", kind: typeUint32, val: uint32(14)},
			{key: "tokenizer.big_ints", kind: typeArray, elem: typeUint32, val: []uint32{1, 2, 3, 4, 5, 6, 7, 8}},
			{key: "tokenizer.big_floats", kind: typeArray, elem: typeFloat32, val: []float32{.5, 1.5, 2.5, 3.5, 4.5, 5.5}},
			{key: "tokenizer.big_bools", kind: typeArray, elem: typeBool, val: []bool{true, false, true, false, true, false}},
			{key: "after.numeric", kind: typeString, val: "marker-after-numeric"},
			{key: "tokenizer.small_ints", kind: typeArray, elem: typeInt64, val: []int64{-1, -2}},
			{key: "general.name", kind: typeString, val: "skip-fixture"},
		},
		tensors: []skipTensor{
			{name: "blk.0.a", shape: []uint64{2, 3}, fill: 0xA1},
			{name: "blk.0.b", shape: []uint64{5}, fill: 0xB2},
			{name: "blk.1.c", shape: []uint64{4, 4}, fill: 0xC3},
			{name: "output.weight", shape: []uint64{1}, fill: 0xD4},
		},
	}
}

// skipExpectedKV is the value every key must have when maxArraySize is large
// enough that nothing is skipped.
func skipExpectedKV(f skipFile) map[string]any {
	want := map[string]any{}
	for _, kv := range f.kvs {
		want[kv.key] = kv.val
	}
	return want
}

func skipOpen(t *testing.T, path string, max int) *File {
	t.Helper()
	f, err := open(path, max)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	return f
}

type skipResult struct {
	kvs     map[string]any // skipped arrays are reported as skippedArray
	keys    []string       // key order
	tensors []TensorInfo
	offset  int64
}

func skipRead(t *testing.T, path string, max int) skipResult {
	t.Helper()
	f := skipOpen(t, path, max)
	res := skipResult{kvs: map[string]any{}}
	for _, kv := range f.KeyValues() {
		res.kvs[kv.Key] = kv.Value.value
		res.keys = append(res.keys, kv.Key)
	}
	for _, ti := range f.TensorInfos() {
		res.tensors = append(res.tensors, ti)
	}
	if err := f.Err(); err != nil {
		t.Fatal(err)
	}
	res.offset = f.TensorDataOffset()
	return res
}

func arrayLen(v any) (int, bool) {
	switch s := v.(type) {
	case []string:
		return len(s), true
	case []uint32:
		return len(s), true
	case []int64:
		return len(s), true
	case []float32:
		return len(s), true
	case []bool:
		return len(s), true
	}
	return 0, false
}

func TestSkippedArraysEquivalence(t *testing.T) {
	for _, tt := range []struct {
		name    string
		version uint32
		order   binary.ByteOrder
	}{
		{"v1", 1, binary.LittleEndian},
		{"v2", 2, binary.LittleEndian},
		{"v3", 3, binary.LittleEndian},
		{"v3 big endian", 3, binary.BigEndian},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fx := skipFixture(tt.version, tt.order)
			enc := writeSkipFile(t, t.TempDir(), "m.gguf", fx)
			want := skipExpectedKV(fx)

			full := skipRead(t, enc.path, -1)
			if full.offset != enc.dataOffset {
				t.Fatalf("full read data offset = %d, want %d", full.offset, enc.dataOffset)
			}
			for k, v := range want {
				if diff := cmp.Diff(v, full.kvs[k], cmp.AllowUnexported(skippedArray{})); diff != "" {
					t.Errorf("full read %s (-want +got):\n%s", k, diff)
				}
			}

			for _, max := range []int{0, 1, 3, 4, 5, 8, defaultMetadataArraySize, 1 << 20} {
				t.Run(fmt.Sprintf("max=%d", max), func(t *testing.T) {
					// open takes the raw limit: 0 skips every non-empty array
					// (ReadFileMetadata is what maps 0 to the default).
					effective := max
					got := skipRead(t, enc.path, max)

					if got.offset != enc.dataOffset {
						t.Errorf("tensor data offset = %d, want %d", got.offset, enc.dataOffset)
					}
					if diff := cmp.Diff(full.keys, got.keys); diff != "" {
						t.Errorf("key order (-want +got):\n%s", diff)
					}
					if diff := cmp.Diff(full.tensors, got.tensors); diff != "" {
						t.Errorf("tensor infos differ from full read (-full +got):\n%s", diff)
					}
					for i, ti := range got.tensors {
						if ti.Offset != enc.offsets[ti.Name] {
							t.Errorf("tensor %d %s offset = %d, want %d", i, ti.Name, ti.Offset, enc.offsets[ti.Name])
						}
					}

					for _, kv := range fx.kvs {
						gotV := got.kvs[kv.key]
						n, isArray := arrayLen(kv.val)
						// readArrayData/readArrayString skip when size > maxArraySize.
						if isArray && n > effective {
							if diff := cmp.Diff(skippedArray{size: n}, gotV, cmp.AllowUnexported(skippedArray{})); diff != "" {
								t.Errorf("%s: want skipped array of %d (-want +got):\n%s", kv.key, n, diff)
							}
							continue
						}
						if diff := cmp.Diff(kv.val, gotV, cmp.AllowUnexported(skippedArray{})); diff != "" {
							t.Errorf("%s (-want +got):\n%s", kv.key, diff)
						}
					}
				})
			}

			// Tensor payloads read through the public API are byte-exact under skipping.
			t.Run("tensor payloads", func(t *testing.T) {
				f := skipOpen(t, enc.path, 3)
				for name, wantBytes := range enc.payloads {
					ti, r, err := f.TensorReader(name)
					if err != nil {
						t.Fatalf("TensorReader(%s): %v", name, err)
					}
					got, err := io.ReadAll(r)
					if err != nil {
						t.Fatal(err)
					}
					if !bytes.Equal(got, wantBytes) {
						t.Errorf("tensor %s payload mismatch (len %d vs %d, offset %d)", name, len(got), len(wantBytes), ti.Offset)
					}
				}
			})
		})
	}
}

func TestReadFileMetadataSkippedArraysEquivalence(t *testing.T) {
	fx := skipFixture(3, binary.LittleEndian)
	enc := writeSkipFile(t, t.TempDir(), "m.gguf", fx)

	m, err := ReadFileMetadata(enc.path, 4)
	if err != nil {
		t.Fatal(err)
	}

	wantOmitted := []string{"tokenizer.big", "tokenizer.big_with_empty_strings", "tokenizer.big_ints", "tokenizer.big_floats", "tokenizer.big_bools"}
	got := m.OmittedKeys()
	slices.Sort(got)
	slices.Sort(wantOmitted)
	if diff := cmp.Diff(wantOmitted, got); diff != "" {
		t.Errorf("OmittedKeys (-want +got):\n%s", diff)
	}

	values := m.Values()
	for _, k := range wantOmitted {
		if diff := cmp.Diff([]any{}, values[k]); diff != "" {
			t.Errorf("Values()[%s] (-want +got):\n%s", k, diff)
		}
	}
	for k, want := range map[string]any{
		"tokenizer.small":    []string{"s0", "s1", "s2"},
		"tokenizer.at_limit": []string{"l0", "l1", "l2", "l3"},
		"after.big":          "marker-after-big",
		"after.numeric":      "marker-after-numeric",
		"general.name":       "skip-fixture",
		"llama.block_count":  uint32(2),
	} {
		if diff := cmp.Diff(want, values[k]); diff != "" {
			t.Errorf("Values()[%s] (-want +got):\n%s", k, diff)
		}
	}

	if got := m.NumTensors(); got != 4 {
		t.Errorf("NumTensors = %d, want 4", got)
	}
	// 6 + 5 + 16 + 1 values
	if got := m.ParameterCount(); got != 28 {
		t.Errorf("ParameterCount = %d, want 28", got)
	}
	var names []string
	for _, ti := range m.TensorInfos() {
		names = append(names, fmt.Sprintf("%s@%d%v", ti.Name, ti.Offset, ti.Shape))
	}
	wantTensors := []string{"blk.0.a@0[2 3]", "blk.0.b@32[5]", "blk.1.c@64[4 4]", "output.weight@128[1]"}
	if diff := cmp.Diff(wantTensors, names); diff != "" {
		t.Errorf("tensor infos (-want +got):\n%s", diff)
	}

	// Negative max retains every array.
	all, err := ReadFileMetadata(enc.path, -1)
	if err != nil {
		t.Fatal(err)
	}
	if len(all.OmittedKeys()) != 0 {
		t.Errorf("OmittedKeys with max=-1 = %v, want none", all.OmittedKeys())
	}
	if diff := cmp.Diff(append(skipStrings("b", 6), strings.Repeat("L", 5000), "é世界", "x"), all.KeyValue("tokenizer.big").Strings()); diff != "" {
		t.Errorf("tokenizer.big with max=-1 (-want +got):\n%s", diff)
	}
}

func TestReadModelSkippedArraysWithShards(t *testing.T) {
	dir := t.TempDir()

	first := skipFixture(3, binary.LittleEndian)
	second := skipFile{
		version: 3,
		order:   binary.LittleEndian,
		kvs: []skipKV{
			{key: "general.architecture", kind: typeString, val: "llama"},
			{key: "tokenizer.shard_only", kind: typeArray, elem: typeString, val: skipStrings("z", 10)},
			{key: "shard.after", kind: typeUint32, val: uint32(99)},
		},
		tensors: []skipTensor{
			{name: "blk.2.d", shape: []uint64{3}, fill: 0xE5},
			{name: "blk.2.e", shape: []uint64{2, 2}, fill: 0xF6},
		},
	}
	e1 := writeSkipFile(t, dir, "m-00001.gguf", first)
	e2 := writeSkipFile(t, dir, "m-00002.gguf", second)

	for _, max := range []int{4, -1} {
		t.Run(fmt.Sprintf("max=%d", max), func(t *testing.T) {
			m, err := ReadModel(e1.path, max, e2.path)
			if err != nil {
				t.Fatal(err)
			}
			if got := m.Files(); !slices.Equal(got, []string{e1.path, e2.path}) {
				t.Errorf("Files = %v", got)
			}
			s1, _ := os.Stat(e1.path)
			s2, _ := os.Stat(e2.path)
			if m.FileSize() != uint64(s1.Size()+s2.Size()) {
				t.Errorf("FileSize = %d, want %d", m.FileSize(), s1.Size()+s2.Size())
			}

			var got []string
			for _, ti := range m.Tensors().Items() {
				got = append(got, fmt.Sprintf("%s@%d%v", ti.Name, ti.Offset, ti.Shape))
			}
			want := []string{"blk.0.a@0[2 3]", "blk.0.b@32[5]", "blk.1.c@64[4 4]", "output.weight@128[1]", "blk.2.d@0[3]", "blk.2.e@32[2 2]"}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("tensors (-want +got):\n%s", diff)
			}
			// 6+5+16+1 + 3+4 values, 4 bytes each
			if got := m.Tensors().Size(); got != 4*(6+5+16+1+3+4) {
				t.Errorf("Tensors().Size = %d", got)
			}
			if got := m.KV().ParameterCount(); got != 6+5+16+1+3+4 {
				t.Errorf("ParameterCount = %d", got)
			}
			if got := m.KV().Architecture(); got != "llama" {
				t.Errorf("Architecture = %q", got)
			}
			// Key-values come from the first file only.
			if m.KV().Has("shard.after") {
				t.Errorf("shard-only key leaked into model KV")
			}
			if got := m.KV().KeyValue("general.name").String(); got != "skip-fixture" {
				t.Errorf("general.name = %q", got)
			}
			if got := m.KV().ExactKeyValue("after.big").String(); got != "marker-after-big" {
				t.Errorf("after.big = %q", got)
			}
			omitted := m.KV().OmittedKeys()
			slices.Sort(omitted)
			wantOmitted := []string{"tokenizer.big", "tokenizer.big_bools", "tokenizer.big_floats", "tokenizer.big_ints", "tokenizer.big_with_empty_strings"}
			if max < 0 {
				wantOmitted = nil
			}
			if diff := cmp.Diff(wantOmitted, omitted, cmp.Comparer(func(a, b []string) bool { return slices.Equal(a, b) })); diff != "" {
				t.Errorf("OmittedKeys (-want +got):\n%s", diff)
			}
		})
	}

	// Each shard's tensor data is still addressable after skipping.
	for _, e := range []struct {
		enc skipEncoded
	}{{e1}, {e2}} {
		f := skipOpen(t, e.enc.path, 4)
		for name, want := range e.enc.payloads {
			_, r, err := f.TensorReader(name)
			if err != nil {
				t.Fatal(err)
			}
			got, _ := io.ReadAll(r)
			if !bytes.Equal(got, want) {
				t.Errorf("%s: payload mismatch", name)
			}
		}
	}
}

func TestSkippedStringArrayErrorsEquivalence(t *testing.T) {
	build := func(version uint32, mutate func(b *bytes.Buffer)) string {
		fx := skipFile{
			version: version, order: binary.LittleEndian,
			kvs: []skipKV{
				{key: "general.architecture", kind: typeString, val: "llama"},
				{key: "tokenizer.big", kind: typeArray, elem: typeString, val: skipStrings("b", 6)},
			},
			tensors: []skipTensor{{name: "w", shape: []uint64{1}, fill: 1}},
		}
		enc := writeSkipFile(t, t.TempDir(), "m.gguf", fx)
		data, err := os.ReadFile(enc.path)
		if err != nil {
			t.Fatal(err)
		}
		b := bytes.NewBuffer(data)
		mutate(b)
		if err := os.WriteFile(enc.path, b.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		return enc.path
	}

	t.Run("truncated inside skipped array", func(t *testing.T) {
		path := build(3, func(b *bytes.Buffer) { b.Truncate(b.Len() - 100) })
		if _, err := ReadFileMetadata(path, 2); err == nil {
			t.Fatal("expected error")
		}
		if _, err := ReadFileMetadata(path, -1); err == nil {
			t.Fatal("expected error with full read too")
		}
	})

	t.Run("string length over MaxStringLength inside skipped array", func(t *testing.T) {
		path := build(3, func(b *bytes.Buffer) {
			data := b.Bytes()
			// first string element: "b0" (len 2) -> corrupt the length to exceed the maximum
			i := bytes.Index(data, append(binary.LittleEndian.AppendUint64(nil, 2), 'b', '0'))
			if i < 0 {
				t.Fatal("marker not found")
			}
			binary.LittleEndian.PutUint64(data[i:], MaxStringLength+1)
		})
		_, err := ReadFileMetadata(path, 2)
		if err == nil || !strings.Contains(err.Error(), "string length") {
			t.Fatalf("skip path error = %v, want string length error", err)
		}
		_, err = ReadFileMetadata(path, -1)
		if err == nil || !strings.Contains(err.Error(), "string") {
			t.Fatalf("full path error = %v", err)
		}
	})

	t.Run("v1 skipped string without terminator", func(t *testing.T) {
		path := build(1, func(b *bytes.Buffer) {
			data := b.Bytes()
			i := bytes.Index(data, []byte("b0\x00"))
			if i < 0 {
				t.Fatal("marker not found")
			}
			data[i+2] = 'X'
		})
		_, err := ReadFileMetadata(path, 2)
		if err == nil || !strings.Contains(err.Error(), "not null terminated") {
			t.Fatalf("skip path error = %v, want not null terminated", err)
		}
		_, err = ReadFileMetadata(path, -1)
		if err == nil || !strings.Contains(err.Error(), "not null terminated") {
			t.Fatalf("full path error = %v, want not null terminated", err)
		}
	})
}
