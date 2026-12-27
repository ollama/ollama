# Tokenizer

The Go package `github.com/ollama/ollama/tokenizer` supports byte-level and
SentencePiece-style BPE. Pass the contents of `tokenizer.json` to `LoadFromBytes`
once, then call `tok.Encode(text, false)` and `tok.Decode(ids)`. Concurrent
callers can share a tokenizer. Each call to `Encode` returns its own token IDs.
For supported models, the tokenizer caches pieces of up to 40 bytes and their
IDs. It starts with 512 KiB of entries and grows to 16 MiB once a quarter of
them are in use. When the large cache fills, new requests use a small cache
again. The tokenizer reuses the large arrays once earlier callers finish.

## Reference tests

Install the Python packages pinned in the [CI workflow](../.github/workflows/test-tokenizer.yaml),
then run `VERIFY_TOKENIZERS=1 go test -race -count=1 ./tokenizer` from the repo root.
The tests fetch only tokenizer data and compare IDs and decoded bytes with
Hugging Face Tokenizers, Mistral's Tekkenizer and Python tiktoken.

## Encoding benchmarks

| Model | Tokens | Ollama (ms) | Fastokens (ms) | vs Fastokens | Python (ms) | vs Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Mistral 5 Nano](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-Lossless/blob/faa3a23d60f163830ad79b92947ae7b60d36304b/tokenizer.json) | 34,012 | 0.100 | 0.662 | 6.59× | 17.3 | 173× |
| Qwen3.8 27B | 34,542 | 0.126 | 0.218 | 1.73× | 21.8 | 173× |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json) | 34,321 | 0.105 | 0.166 | 1.58× | 22.7 | 215× |
| Gemma 4 E2B | 37,520 | 0.151 | 0.635 | 4.22× | 17.2 | 114× |
| Nemotron 3.5 Lightning | 33,865 | 0.095 | 0.112 | 1.17× | 17.5 | 183× |

Average time for a 113 KB prompt of Go code on an Apple M5 Max. After warming up
on another file, each of 49 different prompts is encoded once. Ollama and
Fastokens 0.3.7 (Rust) use four workers. Python is Hugging Face Tokenizers
0.22.2. All token IDs matched. The [Go benchmarks](reference_benchmark_test.go)
cover other kinds of input.
