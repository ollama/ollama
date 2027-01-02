package tokenizer_test

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/ollama/ollama/tokenizer"
)

func TestNativeTokenizerReference(t *testing.T) {
	if os.Getenv("VERIFY_TOKENIZERS") == "" {
		t.Skip("set VERIFY_TOKENIZERS=1 to compare native tokenizers with Python")
	}
	t.Run("tekken/mistral-5-nano", func(t *testing.T) {
		const digest = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
		data := loadPinnedTokenizerFile(t, "https://registry.ollama.ai/v2/library/mistral-5-nano/blobs/sha256:"+digest, digest)
		tok, err := tokenizer.LoadTekken(data)
		if err != nil {
			t.Fatal(err)
		}
		checkNativeReference(t, tok, data, nil)
	})
	t.Run("tiktoken/qwen4-35b-a3b", func(t *testing.T) {
		// The ranks are already cached by digest. Don't cache each temporary path again.
		t.Setenv("TIKTOKEN_CACHE_DIR", "")
		const base = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/"
		ranks := loadPinnedTokenizerFile(t, base+"tiktoken.model", "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315")
		config := loadPinnedTokenizerFile(t, base+"tokenizer_config.json", "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15")
		var meta struct {
			Pattern string `json:"pretokenize_regex"`
		}
		if err := json.Unmarshal(config, &meta); err != nil {
			t.Fatal(err)
		}
		// Qwen4 reserves 276 slots after the ranks. Only named tokens
		// have a published ID to compare with tiktoken.
		tok, err := tokenizer.LoadTiktoken(ranks, meta.Pattern, 276, &tokenizer.TokenizerConfig{TokenizerConfigJSON: config})
		if err != nil {
			t.Fatal(err)
		}
		checkNativeReference(t, tok, ranks, config)
	})
}

func checkNativeReference(t *testing.T, tok *tokenizer.Tokenizer, data []byte, config json.RawMessage) {
	t.Helper()
	cases := append(referenceCases(""), liveReferenceCases()...)
	var ref struct {
		Encodings []referenceEncoding
		Markers   referenceEncoding
		Literal   referenceEncoding
		Pieces    [][]byte
	}
	runReference(t, data, nativeReferenceScript, map[string]any{"inputs": referenceInputs(cases), "config": config}, &ref)
	if len(ref.Encodings) != len(cases) {
		t.Fatalf("Python returned %d results, want %d", len(ref.Encodings), len(cases))
	}
	if len(ref.Pieces) == 0 || len(ref.Markers.IDs) == 0 || len(ref.Literal.IDs) == 0 {
		t.Fatal("Python returned an empty vocabulary or special-token case")
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ref.Encodings[i].check(t, tok, tok.Encode(tc.input, false))
		})
	}
	t.Run("all special tokens", func(t *testing.T) {
		ref.Markers.check(t, tok, tok.Encode(ref.Markers.Text, false))
	})
	t.Run("literal special tokens", func(t *testing.T) {
		ref.Literal.check(t, tok, tok.EncodeLiteral(ref.Literal.Text))
	})
	t.Run("vocabulary", func(t *testing.T) {
		// Individual tokens can be partial UTF-8 sequences. Compare raw bytes.
		for id, want := range ref.Pieces {
			if got := tok.Decode([]int32{int32(id)}); got != string(want) {
				t.Fatalf("Decode(%d) = %q, reference %q", id, got, want)
			}
		}
		t.Logf("checked %d token IDs", len(ref.Pieces))
	})
}

const nativeReferenceScript = `
import base64, json, sys
request = json.load(sys.stdin)
config = request["config"]
if config is None:
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer, SpecialTokenPolicy
    tok = Tekkenizer.from_file(sys.argv[1])
    size = tok.n_words
    special_ids = tok.special_ids
    def encode(text):
        return tok.encode(text, bos=False, eos=False)
    encode_literal = encode
    def decode(ids):
        return tok.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
    def piece(i):
        return tok.id_to_byte_piece(i, special_token_policy=SpecialTokenPolicy.KEEP)
else:
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    special = {v["content"]: int(k) for k, v in config["added_tokens_decoder"].items()}
    tok = tiktoken.Encoding(name="qwen4", pat_str=config["pretokenize_regex"],
                            mergeable_ranks=load_tiktoken_bpe(sys.argv[1]), special_tokens=special)
    size = tok.n_vocab
    special_ids = special.values()
    def encode(text):
        return tok.encode(text, allowed_special="all")
    encode_literal = tok.encode_ordinary
    decode = tok.decode
    piece = tok.decode_single_token_bytes

def result(ids):
    return {"ids": ids, "text": decode(ids)}

# Tekken encodes text literally. Interleave published control IDs with
# ordinary text to test adjacent markers without reimplementing matching.
markers = []
literal = []
for i in sorted(special_ids):
    markers.extend([*encode("a  "), i, i, *encode("b\n")])
    # EncodeLiteral preserves the boundaries between adjacent markers.
    literal.extend(encode_literal(decode([i])))
print(json.dumps({
    "encodings": [result(encode(text)) for text in request["inputs"]],
    "markers": result(markers),
    "literal": result(literal),
    "pieces": [base64.b64encode(piece(i)).decode("ascii") for i in range(size)],
}))
`
