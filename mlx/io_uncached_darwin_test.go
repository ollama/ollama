package mlx

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestLoadUncachedSafetensors(t *testing.T) {
	const size = 32 << 20
	header := []byte(`{"payload":{"dtype":"U8","shape":[33554432],"data_offsets":[0,33554432]}}`)
	path := filepath.Join(t.TempDir(), "weights.safetensors")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	prefix := append(binary.LittleEndian.AppendUint64(nil, uint64(len(header))), header...)
	if _, err := file.Write(prefix); err != nil {
		t.Fatal(err)
	}
	if err := file.Truncate(int64(len(prefix)) + size); err != nil {
		t.Fatal(err)
	}
	positions := []int{0, (8 << 20) - len(prefix), size / 2, size - 1}
	for i, pos := range positions {
		if _, err := file.WriteAt([]byte{byte(i + 1)}, int64(len(prefix)+pos)); err != nil {
			t.Fatal(err)
		}
	}

	withMLXThread(t, func(t *mlxthreadtest.T) {
		Scoped(func() {
			var payload *Array
			for name, array := range LoadUncached(path) {
				if payload != nil || name != "payload" || array.NumBytes() != size {
					t.Fatalf("unexpected tensor %q (%d bytes)", name, array.NumBytes())
				}
				payload = array
			}
			if payload == nil {
				t.Fatal("no payload loaded")
			}

			// Layer reuse refreshes a blob's timestamps before lazy evaluation.
			touched := time.Unix(0, 0)
			if err := os.Chtimes(path, touched, touched); err != nil {
				t.Fatal(err)
			}

			Eval(payload)
			for i, pos := range positions {
				got := payload.Slice(Slice(pos, pos+1)).AsType(DTypeInt32).Ints()
				if len(got) != 1 || got[0] != int32(i+1) {
					t.Errorf("byte at %d = %v, want %d", pos, got, i+1)
				}
			}
		})
	})
}
