# Tokenizer

The Go package `github.com/ollama/ollama/tokenizer` supports byte-level and
SentencePiece-style BPE. Pass the contents of `tokenizer.json` to `LoadFromBytes`
once, then call `tok.Encode(text, false)` and `tok.Decode(ids)`. Concurrent
callers can share a tokenizer. Each call to `Encode` returns its own token IDs.

## Reference tests

Install the Python packages pinned in the [CI workflow](../.github/workflows/test-tokenizer.yaml),
then run `VERIFY_TOKENIZERS=1 go test -race -count=1 ./tokenizer` from the repo root.
The tests fetch only tokenizer data and compare IDs and decoded bytes with
Hugging Face Tokenizers, Mistral's Tekkenizer and Python tiktoken.
