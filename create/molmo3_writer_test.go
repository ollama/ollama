package create

import (
	"bytes"
	"context"
	"path/filepath"
	"slices"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestWriteBlobsMolmo3KeepsVisionDense(t *testing.T) {
	mlxtest.SkipIfUnavailable(t)
	const (
		vit       = "model.vit.transformer.resblocks.0.attention.wq.weight"
		connector = "model.connector.image_pooling_2d.wq.weight"
		text      = "model.transformer.blocks.0.att_proj.weight"
	)
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["Molmo3ForConditionalGeneration"]}`)
	vitBytes := bytes.Repeat([]byte{0x42, 0x3f}, 32*32)
	connectorBytes := bytes.Repeat([]byte{0x77, 0x3f}, 32*64)
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes(vit, "BF16", []int32{32, 32}, vitBytes),
		st.NewTensorDataFromBytes(connector, "BF16", []int32{32, 64}, connectorBytes),
		st.NewTensorDataFromBytes(text, "BF16", []int32{128, 128}, make([]byte, 128*128*2)),
	})
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	policy, err := newTensorImportTransform(inv)
	if err != nil {
		t.Fatal(err)
	}
	specs, err := Plan(inv, Classification{Kind: SourceFloat, Quantize: "nvfp4"}, policy)
	if err != nil {
		t.Fatal(err)
	}
	store := newCaptureStore()
	if _, err := WriteBlobs(context.Background(), specs, dir, store); err != nil {
		t.Fatal(err)
	}
	for name, want := range map[string][]byte{vit: vitBytes, connector: connectorBytes} {
		blob, ok := store.blobs[name]
		if !ok {
			t.Fatalf("missing dense blob %s", name)
		}
		header := blobHeader(t, blob)
		if got := header[name]; got.Dtype != "BF16" || !slices.Equal(got.Shape, inv.Tensors[name].Shape) {
			t.Errorf("%s header = %+v, want source BF16 shape", name, got)
		}
		if _, ok := header[name+".scale"]; ok {
			t.Errorf("%s has a quantization scale", name)
		}
		if got := readPackedTensorRaw(t, blob, name); !bytes.Equal(got, want) {
			t.Errorf("%s payload differs from source", name)
		}
	}
	blob, ok := store.blobs[text]
	if !ok {
		t.Fatal("missing text projection blob")
	}
	header := blobHeader(t, blob)
	if header[text].Dtype != "U32" {
		t.Errorf("text projection dtype = %q, want U32", header[text].Dtype)
	}
	if _, ok := header[text+".scale"]; !ok {
		t.Error("text projection missing scale")
	}
}
