package manifest

import "testing"

func TestPublisherAdapterConfigBelongsToMLXBase(t *testing.T) {
	// AutoTrust stores its own adapter_config.json alongside native model tensors.
	base := Manifest{Layers: []Layer{{MediaType: MediaTypeImageJSON, Name: AdapterConfigName, Digest: "publisher"}}}
	ref, err := base.Adapter()
	if err != nil || ref != (AdapterRef{}) {
		t.Fatalf("publisher metadata selected PEFT adapter %+v, err %v", ref, err)
	}
	originalKey := base.MLXBaseKey(nil)
	base.Layers[0].Digest = "different-publisher-config"
	if base.MLXBaseKey(nil) == originalKey {
		t.Fatal("models with different publisher adapter configs share a runner")
	}
}

func TestLegacyPEFTTagSharesItsBase(t *testing.T) {
	modelConfig := Layer{MediaType: MediaTypeImageJSON, Name: "config.json", Digest: "model"}
	base := Manifest{Layers: []Layer{modelConfig}}
	adapted := Manifest{Layers: []Layer{
		modelConfig,
		{MediaType: MediaTypeImageJSON, Name: AdapterConfigName, Digest: "config"},
		{MediaType: MediaTypePEFTAdapter, Digest: "weights"},
	}}
	ref, err := adapted.Adapter()
	if err != nil || ref != (AdapterRef{Config: "config", Weights: "weights"}) {
		t.Fatalf("draft tag selected PEFT adapter %+v, err %v", ref, err)
	}
	if adapted.MLXBaseKey(nil) != base.MLXBaseKey(nil) {
		t.Fatal("draft tag loaded a second copy of its base model")
	}
}
