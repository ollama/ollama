# Serialized graph tests

Metadata, native numerical comparisons and runner lifecycle tests cover different
contracts. Self-contained native tests still execute GPU operations. Run native
and model tests only on an approved GPU host; do not substitute CPU inference.

## Metadata

From the consumer checkout, run the graph contract and fingerprint tests without
loading a native backend:

    CGO_ENABLED=0 go test -count=1 ./model/graph -skip '^TestValidateLegacyNativeLibraryRetained$'

The excluded test checks an optional retained native library selected through
`OLLAMA_TEST_LEGACY_NATIVE_LIBRARY`. A skip does not establish compatibility.

## Native test preparation

Build the matching native payload using [development.md](development.md). These
commands compile test binaries without executing their package initialization:

    mkdir -p build/graph-tests
    go test -c -o build/graph-tests/qwen.test ./mlxrunner/model/qwen3_5
    go test -c -o build/graph-tests/runner.test ./mlxrunner

Keep the matching native runtime and resources together when moving binaries.
Select the GPU backend with `OLLAMA_LLM_LIBRARY`. Run standalone test binaries
from their corresponding package directory when they read relative testdata.

The commands below use `go test` directly from the checkout on the GPU host.
Keep their complete verbose output and exit status. Require every selected test
and subtest to execute and pass. Inspect isolated-child output too: an outer PASS
can otherwise conceal a skipped child. Go's zero exit status alone does not
reject skipped tests or an unmatched test selector.

## Full-checkpoint numerical comparison

Supply a fresh ordinary export and the unchanged native reference model. Use a
bundle exported with `--native --mtp` when checking draft execution, or `--native`
for target-only coverage. Set these variables to the actual inputs:

```sh
: "${OLLAMA_GRAPH_NATIVE_BUNDLE_INPUT:?existing bundle directory required}"
: "${OLLAMA_GRAPH_NATIVE_REFERENCE_MODEL:?native reference tag required}"
: "${OLLAMA_MODELS:?reference model store required}"
: "${OLLAMA_LLM_LIBRARY:?GPU backend required}"
export OLLAMA_GRAPH_NATIVE_BUNDLE_INPUT OLLAMA_GRAPH_NATIVE_REFERENCE_MODEL
export OLLAMA_MODELS OLLAMA_LLM_LIBRARY OLLAMA_GRAPH_NATIVE_FULL_CHECKPOINT=1
go test -count=1 -timeout=10m -v ./mlxrunner/model/qwen3_5 \
  -run '^TestNativeExportedBundle$'
```

The test compares complete hidden and auxiliary outputs, head logits and cache
states against native execution. Check the numerical summary for seven target
calls and restores at offsets 1 and 3. An MTP bundle must report three draft calls;
a target-only bundle reports zero. These bounded trajectories do not prove every
context length, adaptive-policy parity or performance.

## Runner lifecycle

Use existing serialized and native model tags with their explicit stores:

```sh
: "${OLLAMA_GRAPH_NATIVE_MODEL:?serialized model tag required}"
: "${OLLAMA_GRAPH_NATIVE_REFERENCE:?native reference tag required}"
: "${OLLAMA_GRAPH_NATIVE_STORE:?candidate store required}"
: "${OLLAMA_GRAPH_NATIVE_REFERENCE_STORE:?reference store required}"
: "${OLLAMA_LLM_LIBRARY:?GPU backend required}"
export OLLAMA_GRAPH_NATIVE_MODEL OLLAMA_GRAPH_NATIVE_REFERENCE
export OLLAMA_GRAPH_NATIVE_STORE OLLAMA_GRAPH_NATIVE_REFERENCE_STORE
export OLLAMA_LLM_LIBRARY
go test -count=1 -timeout=10m -v ./mlxrunner -run '^TestGraphNativeLifecycle$'
```

Both stores must be existing absolute paths. This gate expects a 40-layer MTP
model with 1045 original tensor descriptors; it is not a generic dense/MoE matrix.
Require all five subtests: `PrefillPrefixReuse`, `CancelledPrefillRetry`,
`CompleteAndPartialAcceptance`, `DeclaredEOSAndBudget` and `SchedulerLifecycle`.
Numerical comparison belongs to the separate full-checkpoint test.

## Exporter smoke tests

From the matching `ollama-models` checkout on the GPU host:

```sh
: "${MLXGRAPH_LIBRARY_PATH:?matching native wrapper required}"
export MLXGRAPH_LIBRARY_PATH
unset OLLAMA_GRAPH_NATIVE_EXPORT_OUTPUT MLXGRAPH_TEST_CASE
go test -count=1 -timeout=10m -v ./cmd/export-ollama \
  -run '^(TestNativeCLIExport|TestNativeCLIMTPExport)$'
```

Require both tests and their isolated cases to execute without skips. These
synthetic tests check export, admission and import, not full-checkpoint parity.

## Component diagnostics

Use anchored test selectors and the matching external fixtures:

- `TestImportedAttentionBoundary`, `TestNativeAttentionPlanBoundary`,
  `TestNativeRecipeMetadata` and `TestNativeRecipeAttention` use
  `OLLAMA_GRAPH_ATTENTION_FIXTURE_INPUT`. Native-recipe tests skip when it is unset
  and fail when it is explicitly empty. Other attention diagnostics can also skip
  for empty input. Recipe archives retain their exact native-library identity;
  do not relabel them to use another payload.
- `TestNativeFeedForwardPlanBoundary` uses
  `OLLAMA_GRAPH_FEEDFORWARD_FIXTURE_INPUT` and skips when it is unset or empty.
- `TestNativeRecurrentPlanBoundary` uses `OLLAMA_GRAPH_RECURRENT_FIXTURE_INPUT`.
  Generate fixtures with the matching author's `TestNativeRecurrentFixtureExport`
  and a fresh `OLLAMA_GRAPH_RECURRENT_FIXTURE_OUTPUT` directory. Matching shapes
  alone do not make old expected arrays valid for a different native payload.
- Older checkpoint tests retain their own model, reference and source prerequisites.
  `TestGraphMTPProfile` is a separate performance diagnostic, not a correctness gate.

Do not count skipped diagnostics as coverage, replace unavailable fixtures with
invented outputs or weaken comparisons. Normal create/run checks are described
in [serialized-graphs.md](serialized-graphs.md).
