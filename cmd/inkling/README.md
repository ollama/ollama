# Inkling 2 Mini

A standalone, experimental text runner. Go reads local Ollama weights and handles
tokenization and streaming. C++ batches requests, manages each slot’s cache
and runs a fixed forward pass over local GPU kernels. The command leaves `ollama serve` and its runner selection unchanged.

Build from the repository root with cgo enabled. On Apple Silicon use Metal.

```sh
go build -o build/inkling ./cmd/inkling
```

On Linux use a CUDA toolkit in `/usr/local/cuda` with the driver and NVRTC available.

```sh
go build -tags cuda -o build/inkling ./cmd/inkling
```

Run a local NVFP4/MXFP8 Safetensors model or an IQ4_NL GGUF with Q8_0 dense
weights and final experts. The GGUF argument can also be a file path.

```sh
build/inkling -model inkling-2-mini:26b-a5b-nvfp4 "What is 17 times 23?"
build/inkling -model inkling-2-mini:26b-a5b-iq4_NL "What is 17 times 23?"
build/inkling -listen 127.0.0.1:11435 -parallel 4 -ctx 8192
```

The server supports greedy text generation at `POST /api/chat`. Use the exact
loaded model name. With `think: false` and no tools, decoding starts in the
answer frame. The CLI uses that setting too.

```sh
curl http://127.0.0.1:11435/api/chat -d '{
  "model":"inkling-2-mini:26b-a5b-nvfp4", "think":false,
  "messages":[{"role":"user","content":"What is 17 times 23?"}]
}'
```

Each slot gets its own context. Use `-ctx 0` to fit all slots after loading
weights. A request can set a smaller `num_ctx` without changing the next
request's limit. Slots can rewind up to 256 tokens. Earlier edits cause a
fresh prompt evaluation. Prompt lookup checks proposed tokens against the
target model. There is no separate draft network.

Start with `Scheduler::advance` in [schedule.h](schedule.h) and `Runner::step` in [engine.h](engine.h). Weight names live in
[weights.h](weights.h), GPU data structures in [model.h](model.h), and
shared CUDA and Metal kernels in [kernels.inc](kernels.inc). When adding a
model, keep weight bindings separate from execution and allocate history by
layer visit, including repeated visits to the same weights.

Run the scheduler tests with `go test ./cmd/inkling`. Set `INKLING_TEST_MODEL`
to a local model name to include device inference and context reuse. Use
`-tags cuda` for Linux tests.
