package server

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/llm"
)

func TestToAPILogprobsUsesRunnerBytes(t *testing.T) {
	// llama-server can't show part of a character in a token's text, so these
	// texts don't match their bytes.
	in := []llm.Logprob{
		{TokenLogprob: llm.TokenLogprob{Token: " ", Bytes: []int{32, 0xe6}, Logprob: -0.1}},
		{TokenLogprob: llm.TokenLogprob{Token: "\ufffd", Bytes: []int{0xa1}, Logprob: -0.2}},
		{
			TokenLogprob: llm.TokenLogprob{Token: "a", Logprob: -0.3},
			TopLogprobs: []llm.TokenLogprob{
				{Token: "a", Logprob: -0.3},
				{Token: "", Bytes: []int{0xe4, 0xb8}, Logprob: -4},
			},
		},
	}

	got := toAPILogprobs(in)

	if !slices.Equal(got[0].Bytes, []int{32, 0xe6}) {
		t.Errorf("first bytes = %v, want [32 230]", got[0].Bytes)
	}
	if !slices.Equal(got[1].Bytes, []int{0xa1}) {
		t.Errorf("second bytes = %v, want [161]", got[1].Bytes)
	}
	if !slices.Equal(got[2].Bytes, []int{97}) {
		t.Errorf("without runner bytes = %v, want the token text bytes", got[2].Bytes)
	}
	if !slices.Equal(got[2].TopLogprobs[1].Bytes, []int{0xe4, 0xb8}) {
		t.Errorf("top bytes = %v, want [228 184]", got[2].TopLogprobs[1].Bytes)
	}
}
