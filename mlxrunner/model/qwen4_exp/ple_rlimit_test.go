//go:build darwin || linux

package qwen4_exp

import (
	"fmt"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlxrunner/model"
)

// A soft open-file limit below the shard count does not fail the table's
// open: every shard holds a descriptor for the model's life.
func TestHostPLETableRaisesOpenFileLimit(t *testing.T) {
	const (
		prefix     = "model.language_model.layers.1.ple"
		shardCount = 64
		rowWidth   = 16
	)
	var original unix.Rlimit
	if err := unix.Getrlimit(unix.RLIMIT_NOFILE, &original); err != nil {
		t.Fatal(err)
	}
	if openFileCeiling(original.Max) < 2*shardCount {
		t.Skipf("hard open-file limit %d leaves no room for %d shards", original.Max, shardCount)
	}

	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layers := make(map[string]manifest.Layer, shardCount)
	quant := make(map[string]*model.TensorQuantInfo, shardCount)
	for shard := range shardCount {
		name := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d.weight", prefix, shard)
		layers[name] = testPLEShardLayer(t, name, []*safetensors.TensorData{
			safetensors.NewTensorDataFromBytes(name, "U32", []int32{1, rowWidth / 8}, uint32Bytes([]uint32{0, 0})),
			safetensors.NewTensorDataFromBytes(name+".scale", "U8", []int32{1, rowWidth / 16}, []uint8{0x38}),
		}, map[string]string{"quant_type": "nvfp4"})
		quant[name] = &model.TensorQuantInfo{QuantType: "nvfp4", GroupSize: 16}
	}

	lowered := unix.Rlimit{Cur: 16, Max: original.Max}
	if err := unix.Setrlimit(unix.RLIMIT_NOFILE, &lowered); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = unix.Setrlimit(unix.RLIMIT_NOFILE, &original) })

	table, err := openHostPLETable(layers, quant, prefix, shardCount, rowWidth, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := table.close(); err != nil {
		t.Fatal(err)
	}
}
