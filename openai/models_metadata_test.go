package openai

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGrammarDescriptorIsInsideTheGrammar(t *testing.T) {
	if warnings := CheckDescribedby(GrammarDescriptor()); len(warnings) != 0 {
		t.Fatalf("descriptor warned: %v", warnings)
	}
}

func TestOutsideTheGrammarIsAWarningNotAnError(t *testing.T) {
	document := map[string]any{
		"describedby": []any{map[string]any{"mediaType": "x", "bogus": 1}},
		"rate_limits": map[string]any{"concurrency": map[string]any{"scope": "galaxy"}},
	}
	warnings := CheckGrammar(document, "")
	paths := make([]string, 0, len(warnings))
	for _, warning := range warnings {
		paths = append(paths, warning.Path)
	}
	if len(paths) != 2 || paths[0] != "describedby.bogus" || paths[1] != "rate_limits.concurrency.scope" {
		t.Fatalf("want describedby.bogus and rate_limits.concurrency.scope, got %v", paths)
	}
}

func TestToListCompletionDescribesEveryModel(t *testing.T) {
	out := ToListCompletion(api.ListResponse{Models: []api.ListModelResponse{{Name: "a", Model: "a"}}})
	if len(out.Data[0].Describedby) != 1 || out.Data[0].Describedby[0].Digest != grammarDigest {
		t.Fatalf("model carries no descriptor: %+v", out.Data[0])
	}
}
