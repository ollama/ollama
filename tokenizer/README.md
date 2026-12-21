# Tokenizer

The Go package `github.com/ollama/ollama/tokenizer` supports byte-level and
SentencePiece-style BPE. Pass the contents of `tokenizer.json` to `LoadFromBytes`
once, then call `tok.Encode(text, false)` and `tok.Decode(ids)`. Concurrent
callers can share a tokenizer. Each call to `Encode` returns its own token IDs.
For supported models, the first prompt of at least 4 KiB initializes a 4 MiB
cache. It retains pieces of up to 28 bytes and their IDs for the tokenizer's lifetime.

## Reference tests

Install the Python packages pinned in the [CI workflow](../.github/workflows/test-tokenizer.yaml),
then run `VERIFY_TOKENIZERS=1 go test -race -count=1 ./tokenizer` from the repo root.
The tests fetch only tokenizer data and compare IDs and decoded bytes with
Hugging Face Tokenizers, Mistral's Tekkenizer and Python tiktoken.

## Encoding benchmarks

| Model | Tokens | Ollama (ms) | Fastokens (ms) | Python (ms) | vs Python |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Mistral 5 Nano](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-Lossless/blob/faa3a23d60f163830ad79b92947ae7b60d36304b/tokenizer.json) | 33,400 | 0.060 | 0.127 | 18.16 | 302× |
| Qwen3.8 27B | 33,104 | 0.073 | 0.073 | 20.09 | 275× |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json) | 33,009 | 0.077 | 0.053 | 19.49 | 253× |
| Gemma 4 E2B | 36,466 | 0.113 | 0.338 | 18.31 | 161× |
| Nemotron 3.5 Lightning | 32,335 | 0.058 | 0.041 | 18.62 | 323× |
| Mistral 5 Nano (native Tekken) | 33,400 | 0.063 | — | 6.05 | 97× |

Median of seven warm runs on the same [113 KB Go file](../server/routes.go),
one caller on an Apple M5 Max with default worker counts. IDs matched across
[`Encode`](reference_benchmark_test.go), Rust Fastokens 0.3.7 and Python
(Hugging Face Tokenizers 0.22.2 or `mistral-common` 1.13.1 for native Tekken).
