# Experimental serialized graph packages

A package contains `graph.json` and one indexed `graphs.mlxpack` alongside the
original Safetensors shards, index, config, tokenizer and protocol assets. Import that
**directory** with a FROM-only Modelfile. This is not graph attachment to an
existing model tag. The runner owns caches, tokenization, sampling and streaming;
serving does not require the exporter, Python, or model-author code.

The container holds the original `.mlxfn` bytes without compression or graph
fusion. Its index maps logical graph names to byte offsets, lengths and hashes.
The runtime reads each needed graph directly from its range in that file; it
does not extract member files. Imported functions stay cached until model unload.
Weights remain separate, and graph boundaries and compilation policies do not change.

Package import and model construction still check the complete container and
every member's integrity. On-demand loading avoids importing unused graphs, not
this startup hashing. Native import work and errors move to each graph's first
use; preparation graphs are needed during weight loading.

Existing loose-file packages remain supported. Use `--loose-graphs` when exporting
that layout. The optional `graph_container` descriptor field selects packed
storage without changing the V1–V7 numerical schemas; older strict readers reject
the new field. Packed loading requires the matching rebuilt native range-reader
API. It does not silently extract files when that API is unavailable.

## Supported routes

| Route | Format and scope | Evidence boundary |
|---|---|---|
| `--native`, optionally `--mtp` | V6; Qwen3.5-family dense/MoE; model-derived context; inline MTP when requested and available | Requires matching native libraries, fresh exports and separate numerical and serving checks. Declared context capacity is not proof of execution at every length. |
| `--native --dflash2` | V7; paired target and DFlash2 from the existing `qwen3.8:27b-dflash2-nvfp4` weights | Export/import, full-pair numerical, controller and bounded CLI/API acceptance passed. |
| None of `--native`, `--mtp`, `--dflash2` | V4; Qwen/Gemma author paths; exact `--chunks` profiles | Actual CLI default; retained evidence, not a fresh model matrix. |
| `--mtp` without `--native` | V5; Qwen target/draft and verification programs | Retained route; no Gemma MTP claim. |
| Consumer reader/runtime | Descriptor versions 1–7; declared `mlxfn-64le-query-replay-v1` archive layout | V1–V6 readers and target-only/MTP routes remain unchanged; not a promise that old bundles run on a new payload. |
| `graphdump` | Raw archives with an explicit layout; retained prototype bundle schemas | Read-only inspection, not `graph.json` admission or execution. Its bundle version numbers are a separate schema. |

These are trusted local, single-sequence text graphs. V6 supports full KV and
recurrent cache owners, **not rotating KV**; V7 also supports rotating KV for the
packaged DFlash2 draft. No batched sequences or image/audio
inputs are supported. Archives can contain executable custom kernels: hashes do
not make an untrusted package safe. There is no stable cross-version, public
model-distribution, Windows/CUDA acceptance, full-context, or performance claim here.

## Build matching consumer and exporter

Use the matching `ollama` and `ollama-models` source checkouts. The latter owns
Go authors, `bin/export-ollama`, and `bin/graphdump`; Ollama owns admission, native
build inputs and serving. Follow [development prerequisites](development.md).
This example uses sibling checkouts and the macOS Apple Silicon Metal-v4 payload;
other platforms need their own backend configuration and verification.

```sh
set -eu
OLLAMA_DIR=/absolute/path/to/ollama
EXPORTER_DIR=/absolute/path/to/ollama-models
WORK_DIR=/absolute/path/to/fresh/graph-work
RUNTIME="$WORK_DIR/runtime"
mkdir -p "$WORK_DIR"
cd "$OLLAMA_DIR"
cmake -B build .
cmake --build build --parallel 8
cmake --install build --prefix "$RUNTIME"
OLLAMA_BIN="$RUNTIME/bin/ollama"

cd "$EXPORTER_DIR"
# Inspect any existing go.work; it must select the matching consumer checkout.
test -f go.work || make workspace OLLAMA_DIR=../ollama
make build
```

Use the maintained CMake inputs, including carried compatibility patches and the
replay bridge. No private overlay, manual library copying, or custom server is
required. Keep the installed runtime tree intact, including its Metal resources.
A plain Go build alone does not rebuild a missing or stale native payload.

## Compute the expected native identity

For the normal **split** macOS build, hash the installed wrapper and core in that
order. This Python standard-library snippet computes the expected build identity;
it does **not** inspect which modules a process actually resolved.

```sh
WRAPPER="$RUNTIME/lib/ollama/mlx_metal_v4/libmlxc.dylib"
CORE="$RUNTIME/lib/ollama/mlx_metal_v4/libmlx.dylib"
export MLXGRAPH_LIBRARY_PATH="$WRAPPER"
NATIVE_FINGERPRINT=$(python3 - "$WRAPPER" "$CORE" <<'PY'
import hashlib
import sys
from pathlib import Path
wrapper, core = (hashlib.sha256(Path(p).read_bytes()).digest() for p in sys.argv[1:])
print(hashlib.sha256(b"native-library-fingerprint-v1\0" + wrapper + core).hexdigest())
PY
)
```

Real export independently resolves its **actual loaded wrapper/core pair** and
rejects a mismatch. The consumer checks its own loaded pair again at runtime.
`--plan-only` checks metadata, headers and digest syntax; it neither loads native
code nor discovers the fingerprint. There is no fingerprint-print CLI flag.
The [identity function](../model/graph/native_fingerprint.go) is an exact binary
contract, not an MLX version-string check. It does not hash every dependency or
shader. Never relabel an old archive with a new digest to bypass admission.

## Export and materialize the package

Set `MODEL_DIR` to a supported read-only checkpoint directory, not a model tag.
Both output paths must be fresh. Omit `--mtp` in both commands for target-only
export. Do not pass `--chunks` with `--native`.

For DFlash2, use `--native --dflash2` instead of `--native --mtp` in both
commands below. Set `MODEL_DIR` to a **combined view of the exact existing Ollama
`qwen3.8:27b-dflash2-nvfp4` target and draft**, not a publisher checkpoint or a
different quantization. The view needs the combined Safetensors index,
`draft/config.json`, and `combined-source.json` provenance from the exporter's
`CombineView` helper in `internal/checkpoint`. Keep the recorded target view available;
target operands, including the head, must link to its original shards. Detached
copies are not accepted as source-backed export inputs. Materialize the exported
package afterward, not this input view. `--dflash2` requires `--native` and cannot
be combined with `--mtp`.

```sh
MODEL_DIR=/absolute/path/to/checkpoint
EXPORT_DIR="$WORK_DIR/export"
PACKAGE_DIR="$WORK_DIR/package"
"$EXPORTER_DIR/bin/export-ollama" --native --mtp \
  --model-dir "$MODEL_DIR" --out "$EXPORT_DIR" \
  --native-library-sha256 "$NATIVE_FINGERPRINT" --plan-only
"$EXPORTER_DIR/bin/export-ollama" --native --mtp \
  --model-dir "$MODEL_DIR" --out "$EXPORT_DIR" \
  --native-library-sha256 "$NATIVE_FINGERPRINT"
test ! -e "$PACKAGE_DIR"
test ! -L "$PACKAGE_DIR"
cp -RL "$EXPORT_DIR" "$PACKAGE_DIR"
```

Export copies companion assets but **links** weight shards. The copy dereferences
those links into a self-contained package at a fresh path; budget disk space for
all indexed shards. Portability of files does not relax the native-build check.
Keep package bytes immutable during admission and import.

The source package must be independent of the destination model store. Do not
link or hardlink source shards into that store: reuse touches existing blob
mtimes, which causes the graph admission identity recheck to fail. A fresh tag
alone does not avoid this. Import preserves graph bytes and whole selected shards,
not every descriptor or parameter from an old tag's manifest.

## Create and run on the same host

Use the installed binary on the server host, a fresh tag, an unused loopback port,
and the **same `OLLAMA_MODELS` for server and local create**. Remote create's file
collector omits graph archives and containers; it is not the documented route. Keep
`OLLAMA_CREATE_REMOTE` unset. Graph import rejects quantization and separate
`DRAFT` options; MTP or DFlash2 is already inside the package. DFlash2 exposes one
packaged target plus a `SelfDraft` implementing `BlockSelector`, with no native
model-math fallback. It uses the existing controller and sampler: fixed depth 7,
maximum block size 8 for this checkpoint. No experimental flag is needed.

```sh
HOST=127.0.0.1:11439 # Check that this loopback port is unused.
STORE="$WORK_DIR/models"
TAG=graph-qwen:local-native-mtp # Choose a fresh tag.
MODELFILE="$WORK_DIR/Modelfile"
printf 'FROM %s\n' "$PACKAGE_DIR" > "$MODELFILE"
unset OLLAMA_CREATE_REMOTE
OLLAMA_HOST="$HOST" OLLAMA_MODELS="$STORE" \
  "$OLLAMA_BIN" create "$TAG" -f "$MODELFILE"
```

Start the server in another terminal with the same absolute `OLLAMA_BIN`, `HOST`
and `STORE` values. The context setting is a bounded server default, not a
persisted model parameter or a change to the bundle's context ceiling.

```sh
OLLAMA_HOST="$HOST" OLLAMA_MODELS="$STORE" \
  OLLAMA_LLM_LIBRARY=mlx_metal_v4 OLLAMA_CONTEXT_LENGTH=4096 \
  "$OLLAMA_BIN" serve
```

For isolated verification, optionally add `OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1`
to that server environment. Local directory create writes directly into the store,
so it can run before the server starts. Then use the original terminal:

```sh
OLLAMA_HOST="$HOST" OLLAMA_MODELS="$STORE" \
  "$OLLAMA_BIN" show "$TAG" --modelfile
OLLAMA_HOST="$HOST" OLLAMA_MODELS="$STORE" \
  "$OLLAMA_BIN" show "$TAG" --parameters
OLLAMA_HOST="$HOST" OLLAMA_MODELS="$STORE" \
  "$OLLAMA_BIN" run "$TAG" --think=false --nowordwrap --keepalive=5m \
  'In three short paragraphs, explain how a compiler turns source code into a program. Use plain English and do not include code.' </dev/null
```

Successful create validates package declarations, not the loaded native runtime.
Check serving separately: require `device=gpu` and `Loaded serialized graph` in
the intended server's log, with the expected native fingerprint and a completed
request. A response alone does not prove MTP proposals or adaptive-policy
parity. Preserve original protocol assets exactly; directory import does not
inherit an existing tag's custom parameters. Once imported successfully, serving
uses store blobs rather than the export directory.

The November 23, 2026 DFlash2 CLI/API gate passed generation and prefix reuse with
GPU, serialized-loader and draft-proposal evidence, followed by unload and owned
process/listener cleanup. A dedicated HTTP sink-error test is outside this bounded
acceptance scope; the shared handler is unchanged. See the separate
[DFlash2 test gates](serialized-graph-tests.md#dflash2-full-pair-and-controller-gates).

## Further detail

- [Descriptor, programs and admission](../model/graph/README.md).
- [Test lanes](serialized-graph-tests.md): metadata, numerical and lifecycle gates
  have separate prerequisites and verdicts.
