package qwen4_exp

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestModelCloseReleasesPLEShards(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ple")
	if err := os.WriteFile(path, []byte{1}, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{hostPLE: map[string]*hostPLETable{"ple": {shards: []*hostPLEShard{{file: file}}}}}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := file.ReadAt(make([]byte, 1), 0); err == nil {
		t.Fatal("PLE shard remains readable after model close")
	}
	if err := m.Close(); err != nil {
		t.Fatalf("second model close: %v", err)
	}
}

func TestHostPLELookupMatchesResidentEmbedding(t *testing.T) {
	const (
		prefix       = "model.language_model.layers.1.ple"
		shardCount   = 2
		rowsPerShard = 3
		rowWidth     = 16
	)
	weights := []uint32{
		0x01234567, 0x89abcdef,
		0x11111111, 0x22222222,
		0x33333333, 0x44444444,
		0x55555555, 0x66666666,
		0x77777777, 0x88888888,
		0x99999999, 0xaaaaaaaa,
	}
	scales := []uint8{0x38, 0x40, 0x48, 0x38, 0x40, 0x48}

	for _, tc := range []struct {
		name      string
		globals   [2]float32
		shape     []int32
		groupSize string
	}{
		{"unscaled", [2]float32{}, nil, "16"},
		{"different shard scales", [2]float32{0.5, 2}, []int32{1, 1}, "16"},
		{"mixed scaled and unscaled", [2]float32{0, 2}, []int32{1}, "16"},
		{"implicit NVFP4 group size", [2]float32{0.5, 2}, nil, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			layers := make([]manifest.Layer, 0, shardCount)
			for shard := range shardCount {
				name := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d.weight", prefix, shard)
				start := shard * rowsPerShard
				end := start + rowsPerShard
				weightData := safetensors.NewTensorDataFromBytes(name, "U32", []int32{rowsPerShard, rowWidth / 8}, uint32Bytes(weights[start*2:end*2]))
				scaleData := safetensors.NewTensorDataFromBytes(name+".scale", "U8", []int32{rowsPerShard, rowWidth / 16}, scales[start:end])
				data := []*safetensors.TensorData{weightData, scaleData}
				if tc.globals[shard] != 0 {
					data = append(data, safetensors.NewTensorDataFromBytes(name+".global_scale", "F32", tc.shape, uint32Bytes([]uint32{math.Float32bits(tc.globals[shard])})))
				}
				metadata := map[string]string{"quant_type": "nvfp4"}
				if tc.groupSize != "" {
					metadata["group_size"] = tc.groupSize
				}
				layers = append(layers, testPLEShardLayer(t, name, data, metadata))
			}
			layerByName := make(map[string]manifest.Layer, len(layers))
			quant := make(map[string]*model.TensorQuantInfo, len(layers))
			for _, layer := range layers {
				layerByName[layer.Name] = layer
				group, _ := strconv.Atoi(tc.groupSize)
				quant[layer.Name] = &model.TensorQuantInfo{QuantType: "nvfp4", GroupSize: group}
			}
			table, err := openHostPLETable(layerByName, quant, prefix, shardCount, rowWidth, testPLECacheRows)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = table.close() })
			m := &Model{hostPLE: map[string]*hostPLETable{prefix: table}}
			var wantNames []string
			for _, layer := range layers {
				wantNames = append(wantNames, layer.Name, layer.Name+".scale", layer.Name+".global_scale")
			}
			gotNames := m.SkippedTensorNames()
			slices.Sort(gotNames)
			slices.Sort(wantNames)
			if !slices.Equal(gotNames, wantNames) {
				t.Fatalf("skipped tensor names = %v, want %v", gotNames, wantNames)
			}

			mlxtest.Run(t, func(t *mlxtest.T) {
				// Repeated ids (3 appears twice) prove the staged gather
				// reuses one staged row where the old gather copied both.
				rows := []int32{5, 0, 3, 3, 2, 4}
				ids := mlx.FromValues(int64s(rows), 2, 3)
				got := table.lookupStaged(table.startStage(rows, []int{2, 3})).AsType(mlx.DTypeFloat32)

				// The reference is the old gather's exact op sequence: take
				// the whole table's packed rows, dequantize with the per-row
				// shard scale.
				gatheredWeight := mlx.Take(mlx.FromValues(weights, shardCount*rowsPerShard, rowWidth/8), ids, 0)
				gatheredScale := mlx.Take(mlx.FromValues(scales, shardCount*rowsPerShard, rowWidth/16), ids, 0)
				var global *mlx.Array
				if tc.globals != [2]float32{} {
					values := make([]float32, len(rows))
					for i, id := range rows {
						values[i] = table.shards[int(id)/table.rows].globalScale
						if values[i] == 0 {
							values[i] = mlx.Nvfp4MaxProduct
						}
					}
					global = mlx.FromValues(values, 2, 3)
				}
				want := mlx.Dequantize(gatheredWeight, gatheredScale, nil, 16, 4, "nvfp4", global).AsType(mlx.DTypeFloat32)
				mlx.Eval(got, want)
				if !slices.Equal(got.Floats(), want.Floats()) {
					t.Fatalf("staged lookup = %v, want %v", got.Floats(), want.Floats())
				}
			})
		})
	}
}

func TestResidentPLEDoesNotSkipTensors(t *testing.T) {
	if got := (&Model{}).SkippedTensorNames(); len(got) != 0 {
		t.Fatalf("skipped tensor names = %v, want none", got)
	}
}

// testPLEShardLayer writes one shard's tensors as a blob under OLLAMA_MODELS.
func testPLEShardLayer(t *testing.T, name string, data []*safetensors.TensorData, metadata map[string]string) manifest.Layer {
	t.Helper()
	blob, err := io.ReadAll(safetensors.BuildPackedSafetensorsReaderWithMetadata(data, metadata))
	if err != nil {
		t.Fatal(err)
	}
	layer, err := manifest.NewLayer(bytes.NewReader(blob), manifest.MediaTypeImageTensor)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = name
	return layer
}

func uint32Bytes(values []uint32) []byte {
	data := make([]byte, len(values)*4)
	for i, value := range values {
		binary.LittleEndian.PutUint32(data[i*4:], value)
	}
	return data
}

func int64s(values []int32) []int64 {
	out := make([]int64, len(values))
	for i, v := range values {
		out[i] = int64(v)
	}
	return out
}
