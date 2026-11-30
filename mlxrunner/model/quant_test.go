package model

import (
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/fs/safetensors"
)

func TestReadBlobTensorQuantInfoActivationMarker(t *testing.T) {
	blob, err := io.ReadAll(safetensors.BuildPackedSafetensorsReaderWithMetadata([]*safetensors.TensorData{
		safetensors.NewTensorDataFromBytes("w", "U32", []int32{128, 1}, make([]byte, 512)),
		safetensors.NewTensorDataFromBytes("w.scale", "U8", []int32{128, 1}, make([]byte, 128)),
	}, map[string]string{"quant_type": "NVFP4", "group_size": "16", "activation_quant": "nvfp4"}))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "quant.safetensors")
	if err := os.WriteFile(path, blob, 0o644); err != nil {
		t.Fatal(err)
	}
	infos, _, _, err := readBlobTensorQuantInfo(path)
	if err != nil {
		t.Fatal(err)
	}
	info := infos["w"]
	if info == nil || info.ActivationQuant != "nvfp4" || info.QuantType != "NVFP4" || info.GroupSize != 16 {
		t.Fatalf("quant info = %+v", info)
	}
}
