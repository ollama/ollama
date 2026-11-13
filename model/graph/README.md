# Experimental serialized graphs

Pure-Go admission; no MLX or author imports. The runner supplies the SHA-256
of its actual native library, resolves external weight files, and owns arrays.
This is an exact-binary experimental contract, not a compatibility policy.

The metadata reader and runner support versions 1–5. The default Go exporter emits
version 4 with model-derived context and cursor-free engine cache bindings.
Versions 1 and 2 retain their generic state-holder path; version 3 retains its
original capacity and cursor contract. Fresh Qwen and Gemma V4 packages pass
normal create/run, bounded 4K checkpoint comparisons, and prefix/lifecycle checks
in a separate store. Existing user-facing
model tags are unchanged. See `docs/mlx-graph-prototype.md` for the exact scope and limits.

`graph.json` declares `version`, `archive_layout`, `native_library_sha256`,
`context_length`, `hidden_size`, `vocab_size`, `weights`, `states`, `forward`,
`head`, and `assets`, with optional v2–v4 `preparation` and v3/v4 `caches`. Version 1
rejects preparation; versions 2–4 may omit it. Versions 1 and 2 reject cache
declarations and state `init`/`cursor` fields, including explicitly empty fields.
Weight `name` is a logical slot; `tensor` is the original
physical safetensors key. Both carry the same physical `shape` and `dtype`.
Weights admit BF16/F32 and packed U32/U8 storage without conversion or renaming.
States retain BF16/F16/F32/I32 only. State and preparation-output shapes require
rank 1–8. Versions 3 and 4 additionally admit source weights with dtype F32 and an
explicit scalar shape `[]`; physical header admission requires exactly four bytes.
Missing/null shapes and scalar weights of other dtypes remain invalid. Versions
1 and 2 still reject all scalar weights.

In versions 1 and 2, absent `history_axis` means opaque zero-initialized state;
present means linear history with backing capacity on that axis. Those versions
retain the existing generic state-holder path, without rotating cache support.

Profiles have portable `file`, `sha256`, exact `query_length`, `shapeless`,
optional `selector` (`state`, inclusive `min_extent`/`max_extent`), and ordered
`inputs`/`outputs`. Ports are `{role,name}`. Weight/state/history ports reference
slots by name; tokens/positions/hidden/logits use those literal names. Forward
returns normalized BF16 `[T,H]` hidden plus every updated state. Head projects
BF16 `[1,H]` to `[1,V]` in versions 1–4. Versions 1 and 2
require one BF16 projection weight. Versions 3 and 4 allow a unique, nonempty subset
of declared source-weight operands, including packed weights, scales, and a scalar
global scale. It still rejects state/prepared head inputs and extra outputs.

Canonical forward input order: `tokens` I32 `[1,T]`, `positions` I32 `[T]`,
all source `weight` ports, optional `prepared` ports, then `state`,
`history_write` I32 `[1]`, `history_positions` I32 `[active_extent]`.
Every attention-history state has both history operands. For versions 1 and 2,
the state input/output
active axis is `position+T`, not backing capacity. History write is `position`;
history positions enumerate `[0,position+T)`. Output state ports bind by name.
Opaque state shapes never change. The caller merges returned active histories
into its full backing and retains exact full-state snapshots only at reached
boundaries. Shapeless export permits history changes, NOT query-length changes.

## Versions 3 and 4 cache attachments

Each `caches` entry declares a unique `name`, `kind`, and component state names:

- `kv`: `key` and `value`.
- `rotating_kv`: `key`, `value`, and a positive `window` within context capacity.
- `recurrent`: `conv` and `recurrent`.

These are logical owner declarations, not Go type names or model architectures.
Each component has one owner. Shared graph consumers reuse the same state ports;
they do not declare another writer. Every V3 state must resolve to a component or
derived cursor; every V4 state must be an owned component. A zero-state graph may
declare no owners.

Component states require `init: "zero"`. Attention K/V use batch size one and
history axis 2, matching batch/head/history dimensions and dtype; their final
dimensions may differ. Convolution state has rank 3; the recurrent accumulator
has rank 4 and dtype F32. Recurrent components have no history axis or cursor.

In V3, each rotating K/V state references a `cursor` state with dtype I32, shape
`[context_length+2]`, and `init: "history_cursor"`. The pair may reference one
shared cursor or separate cursor ports; different owners cannot share cursors.
The representation is `[index, dimension, absolute_position_per_slot...]`, with
unused positions initialized to -1. The bridge derives these controls
from the actual engine owner, including after restore. Existing graph cursor
outputs are pass-throughs, not a second authoritative layout.

V4 removes these pass-through cursors entirely: no cursor references, cursor
states, or extra state ports are allowed. `context_length` is the normalized
model maximum, not an export-time capacity. The ordinary exporter has no
`--capacity` flag. History dimensions in metadata are bounds; active trace and
runtime operands may be much shorter. Full KV owners grow on demand, rotating
owners keep their existing window/query storage, and neither allocates a cursor
vector or full KV buffer at the declared model maximum. This does not claim
that all other runner allocations are independent of model context.

Trace examples use the engine history planner below. Existing standalone/MTP
author constructors keep their prior behavior through a separate binding mode.
V1–V3 artifacts are not widened or relabeled; V4 needs a fresh export once, not
a new export for each serving-context setting. Configured maxima are not evidence
of numerical execution at those lengths.

`HistoryLayout.Plan` describes physical source slots, absolute positions, the
local query write index, and the next layout without advancing a cache. A source
slot of -1 reserves a query/padding row. Full-KV growth and rotating decode/chunk
layouts follow the engine storage rules; a rotating chunk may temporarily exceed
the window. The planner allocates no native arrays and performs no inference.

`SelectForwardExtents` requires the planned extent of every attention history,
checks paired extents, and selects an exact query profile. Selector coverage is
bounded by the referenced cache's reachable extents, not always context capacity.
The caller must also check that owner offsets match the request position.
`SelectForward(query, position)` remains the legacy selector and rejects versions 3 and 4.

The graph model builds an immutable `GraphBindings` description at load and creates
real `KVCache`, `RotatingKVCache`, and `RecurrentCache` instances in `NewCaches`.
Each forward prepares operands from the supplied cache set, selects the profile
using those extents, and executes the imported program. Hidden-output validation
and complete state-output validation precede publication. Attention owners receive
only new query rows; recurrent owners receive endpoint state. Temporary graph views
close after publication, while the engine keeps its normal cache/snapshot ownership.
Prefill clips exact query profiles at the earliest pending snapshot boundary.

## Preparation

`preparation` declares `file`, `sha256`, `inputs`, and `outputs`. It is a
fixed-shape graph, not a query profile: no query length, selector, or shapeless
flag. In V1–V4, inputs must be every source weight in descriptor order, role `weight`.
Outputs are 1–8192 `{name,shape,dtype}` tensors with unique valid names that do
not collide with logical source weights. They require bounded rank-1–8
shapes and BF16/F32/U32/U8 dtypes; scalar preparation outputs remain unsupported.

Every forward profile must bind each output by name with role `prepared`.
Forward and head output contracts are unchanged; the head still binds original
source weights, not preparation outputs. Preparation does not replace
the physical source-weight bindings or store its results in mutable state.

The runtime contract is to execute preparation once at model load, validate and
fully evaluate its outputs, then retain them as model-owned arrays for forward
calls. Preparation failures fail load; failed load and model close release owned
preparation resources. This package validates metadata and files only; it never
executes preparation or verifies numerical equivalence.

## Version 5 programs and MTP

V5 retains V4 cursor-free cache ownership and model-derived context. Earlier
versions reject V5 fields even when explicitly empty or zero. `Version` remains
2; producers must opt into `MTPVersion` (5).

A profile may declare an inclusive `min_query_length`/`max_query_length` interval
containing its trace `query_length`. Without the pair, the query is exact.
History selection uses planned extents through `SelectForwardExtents`,
`SelectVerification`, or `SelectDraft`; the position-only legacy selector is not
valid for engine-owned caches.

Each profile contains either a file/hash or a `program`. Programs use append-only
SSA array slots: profile inputs come first, each step appends its results, and
program outputs reference the final profile outputs. A step calls an archived
function, selects a call/scan by an input dimension, or scans prepared sequences.
Selections cover the profile query range; producers nominate the dimension that
carries that query. Each leaf declares its filename, hash, compilation mode,
and input/output counts.

A scan calls its preparation graph once, slices every prepared output to length
one along the declared axis, and calls its body with those slices and the carried
state. Its results are concatenated values, final state, and a leading-axis stack
of the initial and all updated states. Only structural operations live outside
the archives; model numerical operations remain in archived functions.

Optional `verify` profiles return normalized hidden, final target states, and
`boundary` outputs for every recurrent component, shaped `[Q+1]+state.Shape`.
An optional `draft` declares method `mtp`, conditioning `normalized_hidden`, its
own states/caches, and forward profiles. Draft inputs include the `conditioning`
port named `hidden`. Draft weights share the parent's physical weight catalog
and projection head. Declared MTP requires complete verification, draft, and
whole-block head query coverage. Physical weight/preparation inputs may be
declared subsets rather than the entire shared catalog.

`GraphFunctions` and `GraphFiles` enumerate every unique executable leaf,
including selection branches and scan preparation/body members. Conflicting
definitions are rejected; admission and identity rechecks cover all members.
Metadata acceptance alone does not establish native numerical or serving parity.

## Admission and packaging

Assets bind original config/tokenizer/index bytes by portable filename and hash.
The export directory contains copied companions and shard symlinks to the
read-only checkpoint. Graph metadata contains no absolute runtime paths; moving
the directory requires preserving or recreating those external shard references.

Validation gates: bounded strict JSON, contract/version/hash, dimensions/names,
ports/profile coverage, graph/companion hashes, and selected physical tensor
headers/index bindings. `Descriptor.GraphFiles()` enumerates the complete executable
closure, including optional preparation and all V5 program leaves (not assets).
Admission hashes and resolves every executable member and includes it in identity `Recheck` checks.
Keep the package immutable while admitted: rechecks detect accidental replacement,
not hostile concurrent writes. Tensor payloads are never read during admission.

Create imports every executable member as `application/vnd.ollama.image.graph`
without changing its bytes, and preserves whole physical Safetensors shards.
Missing or corrupt preparation is rejected before any blob write. The original
config is preserved as `graph-source-config.json`; the entry config selects
`SerializedGraphModel` so older runners cannot fall back to a model author.
Admission alone does not prove native execution. The prototype records its export
and runtime evidence separately; see `docs/mlx-graph-prototype.md`.
