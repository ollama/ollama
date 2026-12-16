package tokenizer

import (
	"encoding/base64"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestTiktokenUsesTokenRanksAndReservedIDs(t *testing.T) {
	var data strings.Builder
	for i := range 256 {
		fmt.Fprintf(&data, "%s %d\n", base64.StdEncoding.EncodeToString([]byte{byte(i)}), i)
	}
	for i, token := range []string{"bc", "ab", "abc"} {
		fmt.Fprintf(&data, "%s %d\n", base64.StdEncoding.EncodeToString([]byte(token)), 256+i)
	}
	tok, err := LoadTiktoken([]byte(data.String()), `[a-z]+|[^a-z]`, 2, &TokenizerConfig{
		TokenizerConfigJSON: []byte(`{"added_tokens_decoder":{"259":{"content":"<|caféĀ|>"}}}`),
	})
	if err != nil {
		t.Fatal(err)
	}
	input := "\x00abcd<|caféĀ|><|reserved_token_260|>"
	want := []int32{0, 258, 'd', 259, 260}
	if got := tok.Encode(input, false); !slices.Equal(got, want) {
		t.Fatalf("Encode() = %v, want %v", got, want)
	}
	if got := tok.Decode(want); got != input {
		t.Fatalf("Decode() = %q, want %q", got, input)
	}
}

func TestTiktokenRequiresMetadataAndValidReserve(t *testing.T) {
	config := &TokenizerConfig{TokenizerConfigJSON: []byte(`{}`)}
	if _, err := LoadTiktoken(nil, "[a-z]+", 0, nil); err == nil || !strings.Contains(err.Error(), "tokenizer_config.json") {
		t.Fatalf("missing metadata error = %v", err)
	}
	if _, err := LoadTiktoken(nil, "[a-z]+", -1, config); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("negative reserve error = %v", err)
	}
}
