# Experimental serialized graphs

Pure-Go admission; no MLX or author imports. The runner compares the fingerprint
of its actual loaded wrapper/core libraries, resolves external weights, and owns
arrays. This is an exact-binary experimental contract, not an upgrade policy.

The metadata reader and runner support versions 1–7 with the declared
`mlxfn-64le-query-replay-v1` archive layout. This does not promise that every old
bundle runs on a new native payload. In `ollama-models`, `--native` selects V6
Qwen3.5-family dense/MoE recipes, optionally with inline `--mtp`. The separate
`--native --dflash2` route selects V7 for a packaged target/DFlash2 pair.
Omitting all three flags still selects V4 Qwen/Gemma exports; `--mtp` alone
selects V5 Qwen programs. The execution schemas and loose-file readers are unchanged.
Versions 1/2 retain generic state holders; V3 retains its capacity/cursor contract.

See the [current package workflow](../../docs/serialized-graphs.md) for the support
table, matching builds and exporter commands. Metadata, numerical and serving
checks have separate prerequisites; see [testing](../../docs/serialized-graph-tests.md).

## Graph storage

New exports store all logical `.mlxfn` members in `graphs.mlxpack`. The optional
`graph_container` field declares its filename and SHA-256; its absence selects
loose files. `GraphFiles` enumerates logical members, while `GraphStorageFiles`
enumerates physical files. Safetensors shards and assets stay separate.

The container starts with `MLXPACK1`, followed by little-endian uint64 index offset
and length fields. Verbatim members follow the 24-byte header in filename order.
The final strict JSON array records each member's `name`, `offset`, `length` and
`sha256`. Entries must cover the payload contiguously, with no duplicates or gaps.
Admission limits the index to 8 MiB and each member to 128 MiB, without imposing
that member limit on the whole container. It checks both whole-file and member
hashes against the complete descriptor closure before native import.

The matching runtime imports packed members directly on first use and keeps their
handles until model close. Loose packages keep their eager loading behavior.
Storage versioning does not change the execution schema or native fingerprint
requirement. Older strict readers reject `graph_container`; use `--loose-graphs`
when the matching older reader requires loose storage.

## Descriptor

`graph.json` declares `version`, `archive_layout`, `native_library_sha256`,
`context_length`, `hidden_size`, `vocab_size`, `weights`, `states`, `forward`,
`head`, and `assets`, with optional V2–V7 `preparation` and V3–V7 `caches`.
V5–V7 support `verify`, inline `draft`, query intervals and numerical programs;
V6/V7 require programs and use the recipes/effects described below. Version 1
rejects preparation; versions 2–7 may omit it. Versions 1 and 2 reject cache
declarations and state `init`/`cursor` fields, including explicitly empty fields.
Weight `name` is a logical slot; `tensor` is the original
physical safetensors key. Both carry the same physical `shape` and `dtype`.
Weights admit BF16/F32 and packed U32/U8 storage without conversion or renaming.
States retain BF16/F16/F32/I32 only. State and preparation-output shapes require
rank 1–8. Versions 3–7 additionally admit source weights with dtype F32 and an
explicit scalar shape `[]`; physical header admission requires exactly four bytes.
Missing/null shapes and scalar weights of other dtypes remain invalid. Versions
1 and 2 still reject all scalar weights.

In versions 1 and 2, absent `history_axis` means opaque zero-initialized state;
present means linear history with backing capacity on that axis. Those versions
retain the existing generic state-holder path, without rotating cache support.

In V1–V4, profiles have portable `file`, `sha256`, exact `query_length`, `shapeless`,
optional `selector` (`state`, inclusive `min_extent`/`max_extent`), and ordered
`inputs`/`outputs`. Ports are `{role,name}`. Weight/state/history ports reference
slots by name; tokens/positions/hidden/logits use those literal names. Forward
returns normalized BF16 `[T,H]` hidden plus every updated state. Head projects
BF16 `[1,H]` to `[1,V]` in versions 1–4. Versions 1 and 2
require one BF16 projection weight. Versions 3 and 4 allow a unique, nonempty subset
of declared source-weight operands, including packed weights, scales, and a scalar
global scale. It still rejects state/prepared head inputs and extra outputs.

V1–V4 forward input order: `tokens` I32 `[1,T]`, `positions` I32 `[T]`,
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
`SelectForward(query, position)` remains the legacy selector and rejects versions 3–7.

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
flag. In V2–V4, inputs must be every source weight in descriptor order, role `weight`.
V5–V7 may select a nonempty subset of physical weight operands.
Outputs are 1–8192 `{name,shape,dtype}` tensors with unique valid names that do
not collide with logical source weights. They require bounded rank-1–8
shapes and BF16/F32/U32/U8 dtypes; scalar preparation outputs remain unsupported.

Every V2–V4 forward profile must bind each output by name with role `prepared`;
V5–V7 profiles may select the operands they use. Through V5, the head binds
original source weights, not preparation outputs. V6/V7 also permit prepared head
inputs. Preparation does not replace the physical source-weight declarations or
store its results in mutable state.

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
carries that query. Each leaf declares its filename, hash, archive shapeless flag,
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

## Version 6 native recipes

V6 (`NativeVersion`) requires a program for each forward, verification, draft and
head profile. Each archived leaf has an explicit `compile` policy: `raw`, `fixed`
or `shapeless`, independent of the archive's `shapeless` flag. Preparation is raw
and runs once at load. The runner binds these programs at load, not by importing
model-author callbacks at serving time.

Programs add shape-derived `range` indices, declared cache `effect` steps and
recurrent recipe banks. Effects name engine-owned caches; archives do not capture
cache owners. V6 supports full KV and recurrent owners only, not rotating KV.
All recurrent-bank leaves belong to the hashed executable closure. This path is
distinct from V3–V5 state/history ports and returned-state publication.

Forward inputs include `tokens` I32 `[1,Q]`, scalar-vector `offset` I32 `[1]`,
optional `shape`, required draft `conditioning`, and selected `weight`/`prepared`
operands.
Hidden output and normalized-hidden draft conditioning retain BF16 `[1,Q,H]`.
State reads/updates belong to cache effects and recurrent recipes, not profile
state outputs. Head programs may consume prepared operands but forbid cache effects.

Forward profiles must cover the full declared query range. Optional inline MTP
requires target verification, independent draft caches and complete draft/head
coverage. Exported context comes from model configuration; coverage admission is
not proof of numerical execution at every length or adaptive serving-policy parity.
See `descriptor.go`, `program.go`, `draft.go`, and the exporter repository's
`cmd/export-ollama/native_plan.go` for the current contract.

## Version 7 paired DFlash2

V7 (`BlockDraftVersion`) extends native recipes with `draft.method: "dflash2"`,
`conditioning: "aux_hidden"` and `draft.block`. Target forward/verification return
normalized hidden plus ordered raw post-layer taps. The block declaration binds
the draft config asset, tap geometry, block size, mask token, top-k and head source.
The current export uses the exact existing `qwen3.8:27b-dflash2-nvfp4` target and
draft weights through a source-backed combined view; see the
[export workflow](../../docs/serialized-graphs.md#export-and-materialize-the-package).

Block profiles separate pending context rows C from proposal rows Q: context-only,
block-only and combined calls retain independent draft cache owners. V7 admits
rotating KV and archived `attention` dispatch selected from the engine's retained
KV history/mask. All attention branches, block heads and `before_choose` /
`after_choose` selector leaves belong to the hashed executable closure.
The existing sampler's `choose` callback stays between those archived selector
halves; model numerical operations do not fall back to native author code.

After successful weight loading, `SelfDraft` exposes a `BlockSelector` from the
same package. There is no external `DRAFT` model. The selected checkpoint keeps
the existing fixed-depth-7 controller, maximum block size 8 and 2048-row draft
windows. V6 remains unchanged and still rejects rotating KV. See [block.go](block.go),
[attention.go](attention.go) and the separate
[numerical/controller gates](../../docs/serialized-graph-tests.md#dflash2-full-pair-and-controller-gates)
for the completed bounded acceptance and its limits.

## Admission and packaging

Assets bind original config/tokenizer/index and protocol bytes by portable filename
and hash. The `ollama-models` exporter copies companions but links checkpoint shards.
Materialize a fresh package with `cp -RL "$EXPORT_DIR" "$PACKAGE_DIR"` before moving
it. Keep its source files independent of destination-store blobs; shared inodes can
fail the final identity recheck when blob reuse changes mtimes. Package portability
does not relax exact native identity. See the [workflow](../../docs/serialized-graphs.md).

Validation gates: bounded strict JSON, contract/version/hash, dimensions/names,
ports/profile coverage, graph/companion hashes, and selected physical tensor
headers/index bindings. `Descriptor.GraphFiles()` enumerates the complete executable
closure, including optional preparation, V5 program leaves, V6 recurrent banks
and V7 block/selector/attention leaves (not assets).
Admission hashes and resolves every executable member and includes it in identity `Recheck` checks.
Keep the package immutable while admitted: rechecks detect accidental replacement,
not hostile concurrent writes. Tensor payloads are never read during admission.

Create imports every executable member as `application/vnd.ollama.image.graph`
without changing its bytes, and preserves whole selected physical Safetensors shards.
It rejects quantization and separate `DRAFT` imports; inline MTP/DFlash2 stays in `graph.json`.
This imports a directory package, not a graph overlay on an existing tag or a copy
of every old manifest layer/parameter.
Missing or corrupt preparation is rejected before any blob write. The original
config is preserved as `graph-source-config.json`; the entry config selects
`SerializedGraphModel` so older runners cannot fall back to a model author.
Create checks the package's declared fingerprint. Only runtime compares it with
the actual loaded wrapper/core pair through `NativeLibraryFingerprint`; neither
an MLX version string nor a matching wrapper alone is sufficient for a split build.
Admission alone does not prove native execution. Export, numerical and serving
checks remain separate; see [testing](../../docs/serialized-graph-tests.md).
