# Inkling 2 Mini

This experimental text runner is a standalone command. It leaves `ollama serve`
and its model selection unchanged. Build it from the repository root with cgo.
No separate CMake build is needed.

On an M5 or newer Mac, use the Metal 4 SDK.

```sh
go build -o build/inkling ./cmd/inkling
```

On Linux, use a CUDA toolkit in `/usr/local/cuda` with NVRTC and cuBLAS.
The packed FP4 and FP8 kernels target the RTX PRO 6000 Blackwell (SM 120).
Other CUDA devices with compute capability 8.0 or newer use a scalar expert path.

```sh
go build -tags cuda -o build/inkling ./cmd/inkling
```

## Run

The command prefers the local DFlash2 package when installed and otherwise
looks for `inkling-2-mini:26b-a5b-nvfp4`. Both use Ollama Safetensors layers.
For GGUF, use the IQ4_NL model with Q8_0 dense weights and final experts,
or pass its file path.

```sh
build/inkling "What is 17 times 23?"
build/inkling -model inkling-2-mini:26b-a5b-iq4_NL "What is 17 times 23?"
build/inkling -model inkling-2-mini:26b-a5b-dflash2-nvfp4 -listen 127.0.0.1:11435 -parallel 4 -ctx 8192
```

The server supports greedy text generation at `POST /api/chat`. Use the loaded
model name. With `think: false` and no tools, decoding starts in the answer
frame. The CLI uses that setting too.

```sh
curl http://127.0.0.1:11435/api/chat -d '{
  "model":"inkling-2-mini:26b-a5b-dflash2-nvfp4", "think":false,
  "messages":[{"role":"user","content":"What is 17 times 23?"}]
}'
```

Each slot has its own context. Use `-ctx 0` to fit all slots after loading
weights. A smaller request-level `num_ctx` applies to that request alone.
Slots can rewind up to 256 tokens. Earlier edits trigger a fresh prefill.
With `-parallel` above one, an idle runner allows 500 microseconds for more
requests to join the first batch. Active streams skip that wait. While a
stream is decoding, each new prompt advances by up to 32 tokens per step.
When all active prompts share a long prefix, the runner evaluates that
prefix once and copies KV and convolution state into each slot. The cache
counter counts reuse from earlier requests, excluding work shared within a batch.

## Execution

Go handles the HTTP API, chat templates, tokenization and streaming. It submits
a request ID, token IDs and a generation limit through [runner.h](runner.h).
One call per step returns all verified tokens by request, finish reasons and
timings. Prompt timing starts at native admission and ends at the first token.

Start with [Scheduler::advance](schedule.h) for batching, cache reuse and
speculative verification. For edits, it can propose a continuation from the
same request. With DFlash2, the five-layer draft can propose seven tokens from
one anchor. Only target predictions are emitted. The next step overwrites
rejected positions in the cache.

[Runner::step](engine.h) executes a fixed sequence of local kernels. See
[weights.h](weights.h) for tensor bindings, [model.h](model.h) for the GPU
layout, [kernels.inc](kernels.inc) for the decoder, [prefill.inc](prefill.inc)
for tiled attention and [dflash.inc](dflash.inc) for the draft. Repeated
visits share weights and have independent KV and convolution history.

Run `go test ./cmd/inkling` for scheduler tests. Set `INKLING_TEST_MODEL` to
a local model name to include device inference and prompt reuse. On Linux,
add `-tags cuda`.
