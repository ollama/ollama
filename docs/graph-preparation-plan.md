# Serialized model preparation

## Approved scope

Run model-defined weight preparation once in memory at load, then feed its retained outputs to serialized forward graphs. Preserve original Safetensors shards and frozen v1 bundles. Also replace unnecessary default MoE batch-index construction for exact single-query decode. Keep kernels, numerical dtypes, native archive layout, native library, tokenizer/cache/controller ownership, and legacy models unchanged. No MTP, native patches, export-time weight rewriting, commits, or pushes.

## Contract and ownership

- Extend the bundle descriptor to version 2; continue reading version 1. Version 1 rejects preparation metadata. Version 2 may omit preparation for ordinary bundles.
- Add `Preparation *Preparation` (`preparation,omitempty`) to Descriptor. Preparation has `File string`, `SHA256 string`, `Inputs []Port`, `Outputs []Tensor`; JSON names follow existing lowercase conventions. This is a fixed-shape graph, not a query profile.
- Preparation inputs are the descriptor's source weights in canonical order, role `weight`. Its nonempty outputs have unique names, bounded shapes, and supported weight dtypes (BF16/F32/U32/U8). Reject collisions with source-weight names and invalid members/digests/ports.
- Forward input order remains tokens, positions, all source weights; insert preparation outputs with role `prepared` next, then existing state/history ports. Outputs and head contract stay unchanged. Without preparation, existing port order is unchanged.
- Add Descriptor.GraphFiles() []File to enumerate every executable member for admission, creation and runtime validation, including preparation. Do not weaken existing asset, fingerprint, dtype, membership or physical-weight checks.
- Load/import preparation with existing native APIs. After binding source weights, run preparation once, validate returned tensors, fully evaluate them, and retain them under model ownership. Forward only binds their handles; it never executes preparation. Fail load on errors. Release owned preparation arrays/functions on close or failed load. Do not repurpose mutable KV state for prepared weights.
- Authors keep all model-specific operations. Export preparation separately, then export forward with prepared arrays as explicit external inputs, not embedded learned constants. Keep existing author forward entry points usable as numerical controls.
- For Qwen, hoist existing projection-pair weight/scales concatenations. Preserve exact packing order and optional global-scale semantics. Keep unused original source bindings initially; removing them is not required for this bounded fix.
- For exact query length 1, explicitly build the same batch-index tensors as the eager default path. Derive all operand batch dimensions; expert-down inputs differ from gate/up inputs. Preserve non-decode profiles and sorting flags.

## Work split

1. Contract/import: model/graph descriptor, admission, tests and README; create graph packaging/tests.
2. Author/export: author-side preparation and decode index fix; export-ollama plan/export and tests.
3. Host: generic runtime preparation, lifecycle tests, end-to-end export/create/run, compatibility and performance. Parent serializes all native/GPU work; children may run CPU-only or compile-only checks.

## Finite acceptance

- Descriptor/admission/create CPU RED→GREEN: preparation metadata, port validation, version-1 compatibility and missing/corrupt preparation member rejection; ordinary graph/legacy import regressions.
- Real native runtime fixture: one-time eager preparation, prepared binding across repeated forward calls, failure cleanup, model close, and unchanged no-preparation path.
- Author/export CPU metadata coverage and focused native numerical tests: original/direct prepared/imported prepared outputs and complete state on matched inputs. Cover supported BF16, MXFP8 and NVFP4 preparation paths without expanding the historical test matrix.
- Fresh Qwen3.6-35B-A3B NVFP4 prepared bundle at capacity 2048, profiles 1/16/64/256, same physical source weights and native hash. Compare complete hidden/head/state against retained original graphs over a bounded prefill plus decode continuation.
- Inspect saved preparation/forward archives: packing moves out of forward; unnecessary single-query scans disappear. Validate all package hashes through normal admission.
- Build ordinary Ollama, create/run new package, exercise cold/warm prefix reuse plus old graph and legacy controls. Preserve the old tag/manifest before updating the isolated runnable graph model; do not write the normal ~/.ollama/models store.
- Matched warm generation comparison against retained original graph and native without MTP, same prompt/settings/budget, reversed order. Report measured speed, not a promised target.
- Run affected tests, format/vet/lint and a bounded source review. Freeze commands, outputs, source/native/package identities under artifacts/graph-preparation. No exhaustive unrelated gates.

## Operational boundaries

Worktrees: /Users/pdevine/git/ollama-worktrees/mlx-graph-run and /Users/pdevine/git/mlx-graph-poc-worktrees/ollama-export. Preserve all pre-existing uncommitted work. Stop only task-owned diagnostic servers after confirming ownership; never stop the user's 11434/11440/11451 services. Check ports before using a test listener. Leave a verified binary and runnable model, not only diagnostic overlays. Stop task-owned test servers at closeout unless the user requests one left running.
