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

## Encoding benchmarks

| Model | Tokens | Ollama (ms) | Hugging Face (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| [Mistral 5 Nano](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-Lossless/blob/faa3a23d60f163830ad79b92947ae7b60d36304b/tokenizer.json) | 33,400 | 1.06 | 18.94 | 17.81× |
| Qwen3.8 27B | 33,104 | 0.99 | 20.23 | 20.47× |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json) | 33,009 | 1.49 | 21.26 | 14.31× |
| Gemma 4 E2B | 36,466 | 0.82 | 17.83 | 21.81× |
| Nemotron 3.5 Lightning | 32,335 | 1.03 | 18.24 | 17.73× |

Times are medians of seven [runs](reference_benchmark_test.go) encoding
[113 KB of Go source](../server/routes.go) on an Apple M5 Max with tokenizers
preloaded. Ollama `Encode` and Hugging Face Tokenizers 0.22.2 (Python) returned identical IDs.
