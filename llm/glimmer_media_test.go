package llm

import (
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

// Tool results can move during prompt rendering. The byte offsets refer to
// the original rendered prompt, even if the tokenizer inserts its own BOS.
func TestGlimmerPositionedMedia(t *testing.T) {
	const bos = "<bos>"
	const prefix = "literal [img-0] [img-1] [img-00] 東京 "
	const prompt = bos + prefix + "[img-1] then [img-0]"
	f := new(segmentTestServer)
	runner := f.start(t)
	runner.metadata = loadTestGGUF(t, gguftest.KV{"general.architecture": "llama", "tokenizer.ggml.add_bos_token": true})
	opts := api.DefaultOptions()
	req := CompletionRequest{Prompt: prompt, LeadingBOS: bos, Options: &opts, Media: []MediaData{
		{ID: 0, Data: []byte{1}, TagOffsets: []int{strings.LastIndex(prompt, "[img-0]")}},
		{ID: 1, Data: []byte{2}, TagOffsets: []int{strings.LastIndex(prompt, "[img-1]")}},
	}}
	if err := runner.Completion(t.Context(), req, func(CompletionResponse) {}); err != nil {
		t.Fatal(err)
	}
	marker := runner.llamaServerMediaMarker()
	want := map[string]any{"prompt_string": prefix + marker + " then " + marker, "multimodal_data": []any{"Ag==", "AQ=="}}
	if !reflect.DeepEqual(f.prompt, want) {
		t.Errorf("got %#v; want %#v", f.prompt, want)
	}
	for _, offset := range [][]int{nil, {-1}, {len(prompt)}, {strings.LastIndex(prompt, "[img-1]")}} {
		req.Media[0].TagOffsets = offset
		if err := runner.Completion(t.Context(), req, func(CompletionResponse) {}); err == nil {
			t.Errorf("accepted missing or mismatched position %v", offset)
		}
	}
}
