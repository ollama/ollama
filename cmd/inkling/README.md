# Inkling 2 Mini

This standalone runner uses a fixed C++ text decoder on Metal and CUDA.
Build it with Go and cgo from the repository root. It leaves model selection
in `ollama serve` unchanged.

## Build

On an M5 or newer Mac, use the Metal 4 SDK.

```sh
go build -o build/inkling ./cmd/inkling
```

On Linux, install the CUDA toolkit in `/usr/local/cuda` with NVRTC and cuBLAS.

```sh
go build -tags cuda -o build/inkling ./cmd/inkling
```

On Windows, use a Command Prompt with LLVM-MinGW on PATH and `CUDA_PATH` set
by the CUDA toolkit. The wrapper generates the driver import library with
`gendef` and `dlltool`. Use it to run the binary too if the CUDA DLLs are
outside PATH.

```bat
cmd\inkling\cuda.cmd go build -tags cuda -o build\inkling.exe ./cmd/inkling
cmd\inkling\cuda.cmd build\inkling.exe -model inkling-2-mini "What is 17 times 23?"
```

The packed FP4 and FP8 CUDA kernels target SM 120, including the RTX PRO
6000 Blackwell and RTX 5090. Other CUDA devices of compute capability 8.0
or newer use the scalar path for these experts.

## Load a target

`-model` accepts an installed Ollama name, the publisher's Inkling 2 Mini
directory with config, tokenizer and Safetensors shards, or a GGUF path.
A GGUF directory must contain one decoder. Projectors are ignored.

```sh
build/inkling -model ./Inkling-2-Mini "What is 17 times 23?"
build/inkling -model ./Inkling-2-Mini -draft ./Inkling-2-Mini-DFlash2 "What is 17 times 23?"
build/inkling -model inkling-2-mini:26b-a5b-dflash2-nvfp4 "What is 17 times 23?"
build/inkling -model ./gguf/Inkling-2-Mini-UD-Q4_K_M.gguf "What is 17 times 23?"
```

The decoder reads the publisher's NVFP4 and MXFP8 banks and Ollama's MLX
Safetensors layers, including group-64 int8 attention. Both use the same
kernels. For GGUF, [gguf.h](gguf.h) implements IQ4_NL, Q8_0, Q4_0, Q5_0, Q4_K,
Q5_K and Q6_K blocks. Tested files include Ollama IQ4_NL, Q4_K_M with
Q5_0 tensors, and Unsloth UD-Q4_K_M. The latter mixes NVFP4, Q5_K and
Q8_0 experts. The loader
reorders NVFP4 once and keeps the expert weights packed.

The runner uses the DFlash2 or DSpark draft bundled with an installed
model. With no model argument it tries the DFlash2 tag first, then the
NVFP4 tag with DSpark, then `inkling-2-mini`. Use `-draft none` to disable
the neural draft. A separate draft directory needs the draft's own
`config.json` and `model.safetensors` (or `mtp.safetensors` for DSpark).

To compare both drafts on the same target, pass an installed draft by name.
This works with GGUF targets too.

```sh
build/inkling -model ./Inkling-2-Mini -draft inkling-2-mini:26b-a5b-dflash2-nvfp4 "What is 17 times 23?"
build/inkling -model ./Inkling-2-Mini -draft inkling-2-mini:26b-a5b-nvfp4 "What is 17 times 23?"
```

## Create and run by name

Build the CLI from this branch. With a local Ollama server running for
GGUF import, use separate source directories. No Modelfile is required.

```sh
go build -o build/ollama .
build/ollama create proof-native -f ./Inkling-2-Mini
build/ollama create proof-gguf -f ./gguf
build/inkling -model proof-native -listen 127.0.0.1:11435 -parallel 4 -ctx 8192
```

An existing MLX tag runs directly. To reimport an exported target, put
the config and tokenizer files beside the packed `*.safetensors` shards
and use `build/ollama create proof-imported-mlx -f ./packed-mlx`. The
import keeps packed experts and int8 projections grouped with their
scales. A target-only export can use the original tag with `-draft`.

Point the CLI at the dedicated process in another terminal.

```sh
OLLAMA_HOST=127.0.0.1:11435 build/ollama run proof-native --think=false "What is 17 times 23?"
```

The runner serves one model name. It supports greedy text requests at
`POST /api/chat` and the chat-style subset of `POST /api/generate` used by
`ollama run`. With `think` set to false and no tools, the runner starts
in the answer frame and stops when that frame ends.

For distribution, the existing manifest list can contain both an MLX
Safetensors and a GGUF child. When both are installed, this command prefers
the Safetensors child on both platforms. For example, with the MLX tag
installed, create one name on the regular Ollama server.

```sh
build/ollama create proof-list --combine proof-gguf,inkling-2-mini:26b-a5b-dflash2-nvfp4
build/inkling -model proof-list "What is 17 times 23?"
```

## Parallel requests

Each slot has its own context. Use `-ctx 0` to fit all slots after loading
weights. The runner reduces the prompt batch from up to 8,192 tokens on
CUDA or 4,096 on Metal to as few as 128 to fit the requested context.
A smaller request-level `num_ctx` applies to that request alone.

The CUDA and Metal attention kernels read the page tables in
[pages.h](pages.h). Physical storage grows in groups of eight 128-token
pages. The full-attention layers and the sliding windows each have a pool.
The planner budgets for independent contexts. Freed pages stay available
for subsequent prompts until the process exits.

Requests with a common prefix share the same physical KV pages. The first
write to a shared partial page copies it. Each branch keeps three private
convolution inputs and, for DSpark, the last recurrent input. A slot can
rewind up to 384 tokens, bounded by its branch or restore point.

The 48 layer visits share a temporary convolution buffer for prompt
batches larger than 128 tokens. Each visit keeps only 387 rows per slot
between steps. Three rows seed the filter. Every row written by the draft
counts against the remaining 384, even when the target rejects it. This
leaves room to change a question after a 256-token answer. Smaller batches
write directly to the saved history. Attention KV uses separate storage.

With `-parallel` above one, an idle runner allows 500 microseconds for more
requests to join the first batch. When at least 1,024 uncached prompt
tokens remain, the window grows to 4 ms so other requests for the same
document can join. Active streams skip that wait. While a stream is
decoding, each new prompt advances by up to 32 tokens per step.

An idle batch evaluates matching prompt spans of at least 64 tokens once.
A later request can also branch from an active request's evaluated prefix.
When prompts diverge, a match of less than 64 tokens is ignored so that
common chat framing does not displace a longer cached document. Exact
repeats and extensions can reuse shorter spans.
`prompt_eval_cached_count` counts tokens already available at admission,
including any disk restore. Sharing work inside a new batch is excluded.

## Disk cache

Pass a private directory to keep prompt checkpoints across restarts.

```sh
build/inkling -model inkling-2-mini:26b-a5b-dflash2-nvfp4 -parallel 4 -ctx 16384 \
  -cache-dir "$HOME/.cache/inkling" -cache-gb 4 -listen 127.0.0.1:11435
```

Persistence is off by default. Files contain prompt token IDs and model
state in plaintext. Use a directory you control, with a separate cache for
each trust boundary. The default quota is 4 GiB per model and draft
combination. Set `-cache-gb 0` to disable disk access.

The runner saves a completed prompt through the last full page before
the final token, starting at 1,024 cached tokens. It saves the full history
of global layers, only the live suffix of sliding windows, and the inputs
needed to restart the short filters. [disk.h](disk.h) checks the token IDs,
file length and checksum before restoring. The model files, modification
times, platform and kernel layout determine the cache directory.

One background writer publishes snapshots by rename and evicts the oldest
ones first. Busy writes can skip a checkpoint. Disk reads yield to active
decoding. A miss or a damaged snapshot falls back to normal prefill.
Snapshot capture costs device-to-host bandwidth, and recomputing a prompt
can be faster than a disk hit on a fast GPU.

## Execution

Go handles the HTTP API, chat templates, tokenization and streaming. It submits
a request ID, token IDs, a generation limit and an optional stop token
through [runner.h](runner.h).
One call per step returns all verified tokens by request, finish reasons and
timings. Prompt timing starts at native admission and ends at the first token.

Start with [Scheduler::advance](schedule.h) for batching, cache reuse and
speculative verification. For edits, it can propose a continuation from the
same request. Both drafts propose up to seven tokens from one anchor.
DFlash2 uses five sliding windows and rescores 16 candidates. On Metal and
Blackwell it uses a compact 8-bit head for proposals. The target retains
the full BF16 head for verification. DSpark uses
two sliding windows and a full-context layer whose KV history grows with
the prompt. Its recurrent head corrects the entire vocabulary before each
pick. Low-confidence proposals skip expert computation. The target
verifies the remaining proposals and supplies every emitted token. The
next step overwrites rejected positions in the cache.

Verification can reuse the prompt attention kernel for a single stream
or several long contexts. Each workgroup handles part of one stream's
history for all eight queries. The GPU
combines the partial results before the output projection. This uses
the space reserved for logits until the final layer needs it.

[Runner::step](engine.h) executes a fixed sequence of local kernels. See
[weights.h](weights.h) for tensor bindings, [model.h](model.h) for the GPU
layout, [kernels.inc](kernels.inc) for the decoder, [prefill.inc](prefill.inc)
for tiled attention and [dflash.inc](dflash.inc) for the draft. Repeated
visits share weights and have independent KV and convolution history.

Run `go test ./cmd/inkling` for scheduler and block decoding tests. Set
`INKLING_TEST_MODEL` to a local model name to include device inference and
prompt reuse. Add `INKLING_TEST_LONG=1` for two lookups in the same roughly
8,000-token document. On CUDA, add `-tags cuda`.
