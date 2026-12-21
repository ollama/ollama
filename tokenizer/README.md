# Tokenizer

The Go package `github.com/ollama/ollama/tokenizer` supports byte-level and
SentencePiece-style BPE. Pass the contents of `tokenizer.json` to `LoadFromBytes`
once, then call `tok.Encode(text, false)` and `tok.Decode(ids)`. Concurrent
callers can share a tokenizer. Each call to `Encode` returns its own token IDs.
For supported models, the first prompt of at least 4 KiB initializes a 4 MiB
cache. It retains pieces of up to 40 bytes and their IDs for the tokenizer's lifetime.

## Reference tests

Install the Python packages pinned in the [CI workflow](../.github/workflows/test-tokenizer.yaml),
then run `VERIFY_TOKENIZERS=1 go test -race -count=1 ./tokenizer` from the repo root.
The tests fetch only tokenizer data and compare IDs and decoded bytes with
Hugging Face Tokenizers, Mistral's Tekkenizer and Python tiktoken.

## Encoding benchmarks

| Model | Tokens | Ollama (ms) | Fastokens (ms) | 1 worker | 4 workers | 6 workers | Python (ms) | vs Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mistral 5 Nano](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-Lossless/blob/faa3a23d60f163830ad79b92947ae7b60d36304b/tokenizer.json) | 33,400 | 0.052 | 0.126 | 2.58× | 2.43× | 2.66× | 17.03 | 329× |
| Qwen3.8 27B | 33,104 | 0.053 | 0.076 | 1.08× | 1.44× | 1.44× | 19.11 | 363× |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json) | 33,009 | 0.052 | 0.055 | 1.13× | 1.06× | 1.18× | 18.86 | 366× |
| Gemma 4 E2B | 36,466 | 0.119 | 0.337 | 1.54× | 2.83× | 3.05× | 16.76 | 141× |
| Nemotron 3.5 Lightning | 32,335 | 0.051 | 0.047 | 0.96× | 0.92× | 0.91× | 17.62 | 347× |
| Mistral 5 Nano (native Tekken) | 33,400 | 0.051 | — | — | — | — | 5.86 | 115× |

Median time per encode over 15 warm runs on [server/routes.go](../server/routes.go)
(113 KB, one caller, Apple M5 Max). [Ollama](reference_benchmark_test.go) and
Rust Fastokens 0.3.7 used four workers for the timings in milliseconds.
Worker columns show Fastokens time ÷ Ollama time at equal worker counts.
Python used Hugging Face Tokenizers 0.22.2 or `mistral-common` 1.13.1 for native
Tekken. All token IDs matched.
