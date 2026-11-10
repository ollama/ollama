# Experimental serialized graphs (v2, with v1 read support)

Pure-Go admission; no MLX or author imports. The runner supplies the SHA-256
of its actual native library, resolves external weight files, and owns arrays.
This is an exact-binary experimental contract, not a compatibility policy.

`graph.json` declares `version`, `archive_layout`, `native_library_sha256`,
`context_length`, `hidden_size`, `vocab_size`, `weights`, `states`, `forward`,
`head`, and `assets`, with optional v2 `preparation`. Version 1 remains readable
but rejects preparation; version 2 may omit it without changing ordinary bindings.
Weight `name` is a logical slot; `tensor` is the original
physical safetensors key. Both carry the same physical `shape` and `dtype`.
Weights admit BF16/F32 and packed U32/U8 storage without conversion or renaming.
States retain BF16/F16/F32/I32 only. All shapes require rank 1–8; scalar, missing,
and null shapes remain unsupported. The selected Qwen3.6 NVFP4 weights have no
scalar global scales. Packed physical weights do not change the BF16 head contract.
State `history_axis` is optional; absent means opaque zero-initialized state,
present means linear history with backing capacity on that axis. No rotation.

Profiles have portable `file`, `sha256`, exact `query_length`, `shapeless`,
optional `selector` (`state`, inclusive `min_extent`/`max_extent`), and ordered
`inputs`/`outputs`. Ports are `{role,name}`. Weight/state/history ports reference
slots by name; tokens/positions/hidden/logits use those literal names. Forward
returns normalized BF16 `[T,H]` hidden plus every updated state. Head projects
BF16 `[1,H]` to `[1,V]`; both versions admit only this single-row head.

Canonical forward input order: `tokens` I32 `[1,T]`, `positions` I32 `[T]`,
all source `weight` ports, optional `prepared` ports, then `state`,
`history_write` I32 `[1]`, `history_positions` I32 `[position+T]`.
Every linear-history state has both history operands. The state input/output
active axis is `position+T`, not backing capacity. History write is `position`;
history positions enumerate `[0,position+T)`. Output state ports bind by name.
Opaque state shapes never change. The caller merges returned active histories
into its full backing and retains exact full-state snapshots only at reached
boundaries. Shapeless export permits history changes, NOT query-length changes.

## Preparation

`preparation` declares `file`, `sha256`, `inputs`, and `outputs`. It is a
fixed-shape graph, not a query profile: no query length, selector, or shapeless
flag. Inputs must be every source weight in descriptor order, role `weight`.
Outputs are 1–8192 `{name,shape,dtype}` tensors with unique valid names that do
not collide with logical source weights. They use the same bounded rank-1–8
shapes and BF16/F32/U32/U8 dtypes as weights; scalars remain unsupported.

Every forward profile must bind each output by name with role `prepared`.
Forward and head output contracts are unchanged; the head still binds its
original source weight, not a preparation output. Preparation does not replace
the physical source-weight bindings or store its results in mutable state.

The runtime contract is to execute preparation once at model load, validate and
fully evaluate its outputs, then retain them as model-owned arrays for forward
calls. Preparation failures fail load; failed load and model close release owned
preparation resources. This package validates metadata and files only; it never
executes preparation or verifies numerical equivalence.

## Admission and packaging

Assets bind original config/tokenizer/index bytes by portable filename and hash.
The export directory contains copied companions and shard symlinks to the
read-only checkpoint. Graph metadata contains no absolute runtime paths; moving
the directory requires preserving or recreating those external shard references.

Validation gates: bounded strict JSON, contract/version/hash, dimensions/names,
ports/profile coverage, graph/companion hashes, and selected physical tensor
headers/index bindings. `Descriptor.GraphFiles()` enumerates optional preparation,
forward members in descriptor order, then head (not assets). Admission hashes and
resolves every executable member and includes it in identity `Recheck` checks.
Keep the package immutable while admitted: rechecks detect accidental replacement,
not hostile concurrent writes. Tensor payloads are never read during admission.

Create imports every executable member as `application/vnd.ollama.image.graph`
without changing its bytes, and preserves whole physical Safetensors shards.
Missing or corrupt preparation is rejected before any blob write. The original
config is preserved as `graph-source-config.json`; the entry config selects
`SerializedGraphModel` so older runners cannot fall back to a model author.
Native export and inference are separate, unexecuted acceptance gates here.
