package create

import "testing"

func TestMolmo3PlanKeepsVisionDense(t *testing.T) {
	const (
		vit       = "model.vit.transformer.resblocks.0.attention.wq.weight"
		connector = "model.connector.image_pooling_2d.wq.weight"
		text      = "model.transformer.blocks.0.att_proj.weight"
	)
	inv := Inventory{
		Config: sourceModelConfig{Architectures: []string{"Molmo3ForConditionalGeneration"}},
		Tensors: map[string]SourceTensor{
			vit:       {Name: vit, Dtype: "BF16", Shape: []int32{1152, 1152}},
			connector: {Name: connector, Dtype: "BF16", Shape: []int32{1152, 2304}},
			text:      {Name: text, Dtype: "BF16", Shape: []int32{6144, 2560}},
		},
	}
	policy, err := newTensorImportTransform(inv)
	if err != nil {
		t.Fatal(err)
	}
	for _, requested := range []string{"nvfp4", "mxfp8", "int4"} {
		t.Run(requested, func(t *testing.T) {
			specs, err := Plan(inv, Classification{Kind: SourceFloat, Quantize: requested}, policy)
			if err != nil {
				t.Fatal(err)
			}
			got := make(map[string]string)
			for _, spec := range specs {
				got[spec.Name] = spec.Tensors[0].Quantize
			}
			for _, name := range []string{vit, connector} {
				if got[name] != "" {
					t.Errorf("%s quantize = %q, want source precision", name, got[name])
				}
			}
			if want := GetTensorQuantization(text, inv.Tensors[text].Shape, requested); got[text] != want || want == "" {
				t.Errorf("text quantize = %q, want generic policy %q", got[text], want)
			}
		})
	}
}
