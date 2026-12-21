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

| Model | Tokens | Ollama (ms) | Fastokens (ms) | 1 worker | 4 workers | 6 workers | 4 callers | Python (ms) | vs Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mistral 5 Nano](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-Lossless/blob/faa3a23d60f163830ad79b92947ae7b60d36304b/tokenizer.json) | 33,400 | 0.047 | 0.130 | 3.05× | 2.76× | 3.11× | 2.94× | 18.76 | 398× |
| Qwen3.8 27B | 33,104 | 0.050 | 0.079 | 1.06× | 1.57× | 1.61× | 1.17× | 20.22 | 403× |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json) | 33,009 | 0.048 | 0.057 | 1.28× | 1.18× | 1.13× | 1.26× | 20.13 | 416× |
| Gemma 4 E2B | 36,466 | 0.128 | 0.349 | 1.43× | 2.74× | 3.30× | 1.48× | 17.58 | 138× |
| Nemotron 3.5 Lightning | 32,335 | 0.047 | 0.049 | 1.12× | 1.05× | 1.02× | 1.15× | 19.05 | 408× |
| Mistral 5 Nano (native Tekken) | 33,400 | 0.046 | — | — | — | — | — | 6.09 | 133× |

Median of 15 warm runs on the same [113 KB Go file](../server/routes.go)
on an Apple M5 Max. The [Ollama](reference_benchmark_test.go) and Rust
Fastokens 0.3.7 timings use one caller and four workers. Worker columns show
Fastokens time ÷ Ollama time. Four callers share four workers and compare
aggregate throughput. Python used Hugging Face Tokenizers 0.22.2 or
`mistral-common` 1.13.1 for native Tekken. All token IDs matched.
