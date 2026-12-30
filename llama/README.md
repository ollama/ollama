# Llama

## Updating llama.cpp

`LLAMA_CPP_VERSION` pins Ollama's llama.cpp source. An update can change more
than compilation: it can affect model loading, GPU discovery, scheduler inputs,
runtime logs, streaming, and compatibility patches. Validate the upstream diff,
the patched source Ollama actually builds, and the affected local paths.

### Workflow

Record the old ref from the base branch and choose an explicit new llama.cpp
tag or commit. After updating `LLAMA_CPP_VERSION`, materialize the source
through Ollama's normal build path:

```sh
cmake -S llama/server --preset cpu
```

This configure step fetches the pinned source and applies `llama/compat/`
patches. Confirm the resulting checkout, usually
`build/llama-server-cpu/_deps/llama_cpp-src`, resolves to the intended new ref.
Do not trust an old or dirty `_deps/` checkout as validation.
This is only a source and patch-application check; it is not runtime
validation.

Review the upstream diff using Git refs from the llama.cpp checkout:

```sh
git diff <old-ref> <new-ref> -- <path>
git show <new-ref>:<path>
```

Avoid treating patched working-tree files as pristine upstream source.

For build prerequisites, platform notes, and backend selection, see the
[developer guide](../docs/development.md).

### What to review

- Build option and dependency drift: changed `GGML_*` or `LLAMA_*` options,
  new `find_package` calls, generated assets, shader tools, or backend
  dependencies. Compare against `llama/server/CMakeLists.txt`,
  `llama/server/CMakePresets.json`, `cmake/local.cmake`, Dockerfiles, CI, and
  build scripts as needed.
- Backend discovery contracts: GGML symbols used by `discover/native_probe*.go`,
  `ggml_backend_dev_props`, backend device type enums, backend registry loading,
  device ordering, visible-device filtering, and CUDA/ROCm/Vulkan/Metal runtime
  library behavior.
- llama-server contracts: launch args and defaults, status and error payloads,
  memory/offload log lines, `system_info:`, flash-attention logging,
  `--main-gpu`, split-mode behavior, and scheduler-sensitive flags consumed by
  `llm/llama_server.go` or `server/sched.go`.
- What `--fit` counts (`common/fit.cpp`). See
  [Fitting the context to memory](#fitting-the-context-to-memory).
- Streaming: any new SSE frame shape, heartbeat, keepalive ping, completion
  marker, or response cadence on paths Ollama parses directly.
- Model and conversion surfaces: new architectures, tensor names, GGUF
  metadata, tokenizer behavior, speculative/MTP paths, sampler defaults, and
  server capabilities that may require updates under `model/`,
  `create/`, `llm/`, or `llama/compat/`. A model load alone is not enough;
  affected paths should run a real request and assert the expected result.

### NVIDIA GPU lists

`llama/server/CMakePresets.json` lists the NVIDIA GPUs we build for, by number.
For example, `89` is the RTX 40 series. Write each one with `-real`:

- `89-real` is ready to run. Use this one.
- `89` ships a second copy that never gets used.
- `89-virtual` is compiled on the user's machine, so their first model load is
  slow. Use it only when `-real` doesn't build.

### Compatibility patches

Patches under `llama/compat/` are applied during configure. If a patch
insertion point moved, regenerate the patch against a fresh checkout of the new
ref rather than editing an already-patched `_deps/` tree.

If compatibility sources, model patches, `llama/server/CMakeLists.txt`, or
`cmake/local.cmake` changed, build the CPU target:

```sh
cmake --build build/llama-server-cpu --target llama-server --parallel 12
```

Configure-only validation can miss missing sources, template instantiation
problems, and link errors. Also check whether upstream now supports a locally
patched model natively; if it does, the local patch may need removal or rebase.

### Local checks

Run the Go tests:

```sh
go test ./...
```
Then proceed to build the full Ollama release and verify.

### End-to-end Testing

For runtime validation, build the full applicable native payload for the
platform using the [developer guide](../docs/development.md): Metal on macOS
arm64, and the available CUDA, ROCm, and Vulkan backends on Linux and Windows.

Then run the [integration tests](../integration/README.md) on the platforms
being validated. Use them to exercise real Ollama requests and inspect logs for
device discovery, offload, memory accounting, flash attention, and
request/response behavior. macOS, Windows, and Linux behavior must be validated
on those platforms.

## Fitting the context to memory

Unless a context length is set, llama-server picks it. With `--fit` it loads the
largest context that fits in free GPU memory, and moves layers to the CPU only
if the smallest one doesn't fit. Ollama passes:

- `--fit-ctx`: the smallest context to accept, 4096, or 16384 when a request has
  tools. A context length set by the user is passed as `-c` instead, which fit
  doesn't change.
- `-ub 1024`: how many tokens of a prompt to read at once, unless `num_batch` or
  `LLAMA_ARG_UBATCH` is set. Newer GPUs read prompts up to 30% faster than with
  llama-server's default of 512, and fit counts the extra memory. Embedding and
  decision models have their own sizes.
- `LLAMA_ARG_FIT_TARGET` (`--fit-target`): how much memory to leave free on each
  GPU. The default is 1024 MiB. Ollama adds `OLLAMA_GPU_OVERHEAD` and what fit
  doesn't count:

| Fit doesn't count | Ollama adds |
| --- | --- |
| Other loaded models, on Macs, Windows and WSL | what they use |
| Other apps, on Windows GPUs that share RAM | the RAM in use |
| A container's memory limit, on Linux GPUs that share RAM | the free memory it can't use |
| What else llama-server keeps in RAM | see below |

Setting `LLAMA_ARG_FIT_TARGET` for `ollama serve` replaces all of this. With
`LLAMA_ARG_FIT=off`, nothing measures what fits, so models get the smallest context.

For text generation on one discrete CUDA GPU on Linux, Ollama can keep routed
experts in RAM and cache frequently used ones on the GPU (`--moe-cache-fit`).
Ollama tries this for a single request slot up to 16K tokens when the routed
weights alone are at least twice the GPU's capacity and RAM can hold the
mapped model, past prompts and another 4 GiB. Longer contexts leave less room
for the cache. With more weights already on the GPU, moving experts over PCIe
can slow generation. Explicit placement and load settings take precedence.

llama-server sizes the expert cache before it fits the context. In this case
the weights alone already force the minimum context, so Ollama passes that
minimum as `-c` unless the user selected a length. It keeps the file mapped
for fast reloads and computes 80% of cache misses on the CPU. If startup fails,
Ollama retries once with the usual layer placement.

llama-server counts draft models and the image or audio projector itself. It adds
the projector to the target of the device with the same position in the list of all
devices, so the GPUs have to come before the CPU in that list. That's why Ollama
starts llama-server in the folder of the GPU library, instead of passing the
library in `GGML_BACKEND_PATH`, which is loaded last.

Fit [assumes system memory is unlimited](https://github.com/ggml-org/llama.cpp/blob/b13665/common/fit.h#L29).
That's fine while the context is in GPU memory. Without a GPU, or on Linux GPUs
that share RAM such as DGX Spark and Jetson, running out can hang the whole
machine ([#19927](https://github.com/ollama/ollama/issues/19927)). There, Ollama
makes room for:

- **Past prompts** (`--cache-ram`), so that going back to an earlier conversation
  doesn't read it again. The limit is llama-server's own 8 GiB, or an eighth of the
  RAM on machines with less than 64 GiB. Other GPUs have the same limit, but don't
  need room for it. Conversations larger than the limit aren't kept, so a lower one
  costs time: with 3 GiB instead of 8, going back to a chat of 25,000 tokens took 72
  seconds instead of 2 on a Jetson with 64 GB.
- **CPU buffers and CUDA's own memory**, on GPUs that share RAM: a twentieth of the
  RAM. They took up to 7 GB more than fit left for them on a DGX Spark.
- **Rearranged weights**, without a GPU. The model and its context can use half of
  the RAM, but fit doesn't count the weights it rearranges for the CPU
  (`CPU_REPACK`), about two thirds of a Q4_K_M model. Ollama adds the size of the
  whole model, so the context is a little smaller than it could be.

Macs and Windows kept enough free in testing.
[llama.cpp#34080](https://github.com/ggml-org/llama.cpp/pull/34080) would count
the CPU buffers but not CUDA's memory. If it lands, measure again on a DGX Spark
and lower the reserve.

These numbers only save a failed load. If a model still runs out of memory, the
scheduler unloads another model. With nothing left to unload, it has fit measure again
and leave twice as much memory free: 2 GiB, then 4 GiB, and so on.

The log line `cannot meet free memory target` tells Ollama that the full context
doesn't fit. CI checks that it's still in `common/fit.cpp`. The context comes from
`/props`, which gives it for one request. The logs give the total for all parallel
requests.
