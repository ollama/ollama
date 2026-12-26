# Model pull test plan

Use this plan when changing the downloader. Start with the local tests. Reproduce the user symptom in a disposable store, then compare complete downloads on the same machine. Record which cases you ran, skipped or could not reproduce.

## What to preserve

[Download](download.go) shares a bounded worker pool across blobs. Workers interleave HTTP ranges from several shards and write each range at its file offset. As each gap closes, a worker reads the completed ranges back from the temporary file in byte order and advances **one SHA-256 digest per blob**. Different blobs can hash in parallel. A gap early in one file can leave gigabytes waiting for verification even after the network finishes.

* Keep progress, verification and publication distinct. A byte count at 100% can precede the final digest check. A newly downloaded file can be renamed into place only after the size, digest and file identity checks pass. The model manifest comes last.
* Resume at the first missing byte of each range. Checkpoints record the layout and written lengths. Rehash saved bytes from disk. Never trust a saved hash state after a crash. Keep support for valid older 64 MiB layouts.
* Distinguish a dead connection from one still trickling data. The no-data timer is 10 seconds. A request below one quarter of the observed per-request rate can qualify for earlier recovery. A slow replacement can be reconsidered after about 3.3 seconds in a full pool when enough later data has arrived. An ordinary partial resume gets the full interval.
* With more work queued, the lead must be at least 1 GiB on a large layer or two ranges on an eligible shard in a wide pull. Allow at most three early slow restarts per range while work remains queued. Check the separate queue-empty behavior too. Keep explicit stream limits authoritative.

Start in `newDownloader`, `take` and `add` for scheduling, `get`, `fetch`, `slowThreshold`, `restartSlow` and `retry` for requests, and `load`, `save`, `advance` and `finish` for recovery and integrity. [Server integration](../server/images.go) selects layers and installs the manifest.

## 1. Fast checks

From the repository root, with the [development prerequisites](../docs/development.md) installed, run the following. HTTP fixtures need loopback access. They do not download model weights.

```sh
go test -race -count=2 ./transfer
go vet ./transfer
go test -count=1 ./server ./manifest ./progress ./cmd/...
go build -o ./ollama .
```

To stress scheduling, interruption and cleanup, repeat the focused tests. Confirm that the named tests actually ran. Use `-v` to inspect individual cases.

```sh
go test -race -count=20 -run '^TestDownload(BoundsOpenBlobs|WideShards|WindowBounds|MaxStreams|SlowRestartBudget|SlowThreshold|ConcurrentPullTakesOver)$' ./transfer
go test -count=3 -run '^TestDownload(Resume|ResumeLayouts|ResumeVerifiesBytesOnDisk|LargeResumeLayout|QueueResumesHoles|SlowReplacement|ResumesLargeGap|Stalls|EarlyEOF|RangeMetadata|CorruptData)$' ./transfer
go test -count=1 -run '^Test(PruneLayersKeepsRecentPartialDownloads|PullModelDuplicateDigestVerifiesBlob|PullModelManifestListDownloadsSelectedChildOnly)$' ./server
```

**Pass criteria.** No race, hang or leaked partial after success. Workers must honor the configured cap even on manifests with thousands of blobs. Count open partials at a stable point with the requests blocked. A live directory scan can see filenames from two successive batches.

## 2. End-to-end pull

Use a private temporary home, model directory and an unused loopback port. Do not run these tests against a regular model store. In one terminal start a disposable server. Keep its directory for restart tests.

```sh
sandbox=$(mktemp -d)
printf 'Test directory %s\n' "$sandbox"
HOME="$sandbox" OLLAMA_MODELS="$sandbox/models" OLLAMA_HOST=127.0.0.1:11567 ./ollama serve
```

After confirming that this server is listening, run the following in a second terminal. The first pull downloads a small embedding model. The second should reuse its verified blobs.

```sh
export OLLAMA_HOST=127.0.0.1:11567
./ollama pull all-minilm
curl --fail-with-body -sS -H 'Content-Type: application/json' \
  -d '{"model":"all-minilm","stream":false}' http://127.0.0.1:11567/api/pull
```

Look for `"status":"success"`. Repeat with `"stream":true`. Check every event for errors and confirm that completed bytes stay between zero and the reported total. Require a final success event. Verify the files **after** timing. In the first terminal, stop this server and run the following with Python 3.11 or newer.

```sh
python3 - "$sandbox/models" <<'PYTHON'
import hashlib, json, sys
from pathlib import Path

store = Path(sys.argv[1])
manifest, = (store / "manifests").glob("*/*/all-minilm/latest")
model = json.loads(manifest.read_text())
for part in [model["config"], *model["layers"]]:
    blob = store / "blobs" / part["digest"].replace(":", "-")
    assert blob.stat().st_size == part["size"], blob
    with blob.open("rb") as f:
        assert "sha256:" + hashlib.file_digest(f, "sha256").hexdigest() == part["digest"], blob
    print(blob.name, blob.stat().st_mtime_ns)
assert not list((store / "blobs").glob("*-partial*"))
PYTHON
```

Repeat the pull and audit using the same store. Expect unchanged blob modification times. Separately test a model update that replaces one layer and shares another with a second installed model. The shared blob must remain usable. Stop the test server and remove only its disposable directory when done.

## 3. Reproduce reported failures

These links are reports of symptoms in earlier releases. Use [the local test registry](download_test.go) and its `setHook` to inject failures. The last column describes what to verify, including manual cases beyond existing automated coverage.

| User symptom | Reproduction | Expected behavior |
| --- | --- | --- |
| [Slow Wi-Fi resets progress](https://github.com/ollama/ollama/issues/17329) | Pace every response equally, then make just one early range send 4 KiB every 20 ms. Make its replacement slow too. | Equal slowness must not cause a retry storm. A genuine outlier resumes from its saved offset once the lead and rate checks pass. Check `TestDownloadSlowReplacement` and `TestDownloadSlowThreshold`. |
| [Wi-Fi switch leaves repeated EOFs](https://github.com/ollama/ollama/issues/16917) | Close a connection after a partial body, disconnect the test client for 15 seconds, then restore connectivity. Repeat with a fresh pull. | Resume valid ranges. A retry succeeds without restarting the service or deleting files. Never count the same bytes twice. See `TestDownloadEarlyEOF` and `TestDownloadStalls`. |
| [Restart during a long download](https://github.com/ollama/ollama/issues/19337) | Interrupt after a checkpoint. In the test store age both partial data and JSON by two hours. Restart with the same directory and pull again. Repeat after an abrupt stop and on Windows. | Startup pruning keeps recent partials. Skip completed ranges, rehash restored data, and install the full expected size. Invalid records restart cleanly. Check the seven-day expiry boundary separately. |
| [A proxy error looks like EOF](https://github.com/ollama/ollama/issues/19675) and [a pull stays at zero](https://github.com/ollama/ollama/issues/8533) | First fail before manifest headers. Separately return a storage 403 with a short HTML body, then test a wrong 206 span, wrong total, truncated body and ignored Range. | Identify the failing stage and preserve actionable status. Never write an error page as weights. Reject an invalid range. A 200 is valid only for a complete file starting at zero. A fresh URL should recover an expired redirect. |
| [Disk fills during a pull](https://github.com/ollama/ollama/issues/1731) | Use a disposable quota-limited test volume or a write-failure fixture. Run out of space mid-write. Restore space and retry in the same process. | Report the disk error promptly. No partial file or failed update becomes an installed model. Retry without clearing unrelated models or restarting the server. |
| [Digest mismatch at completion](https://github.com/ollama/ollama/issues/941) | Change one byte without changing length, first in a response and then in a recorded partial. Replace the partial file during verification as a third case. | Never publish corrupt or replaced data. A pull of the correct bytes must succeed. Check `TestDownloadCorruptData`, `TestDownloadResumeVerifiesBytesOnDisk` and `TestDownloadDetectsReplacedPartial`. |

Also exercise these cases with deterministic fixtures.

- **Backoff and protocol handling.** Return 429 and 503 with both forms of `Retry-After`, then succeed. Verify bounded retries, cancellation during a wait, refresh on an expired storage URL and fallback when storage requires a different HTTP version. Verify the existing redirect and auth tests with dummy tokens. No credentials or signed URLs belong in diagnostics.
- **Concurrent pulls.** Start two pulls that share a digest. Cancel the owner, then repeat while cancelling only the waiter. Confirm takeover, a single valid destination and a clean subsequent pull. Reject conflicting sizes for the same digest.
- **Checkpoints and updates.** Test empty, malformed and truncated JSON, holes between complete ranges, stale layouts and an already downloaded partial awaiting verification. Interrupt during a manifest update. The previous model must remain usable on failure.
- **Boundary cases.** Cover zero bytes, exactly 64 MiB and one byte over, the 1, 2, 16 and 128 GiB boundaries, and 8, 9, 17 and 33 shards. Use synthetic sizes for the layout checks. Exercise `OLLAMA_MAX_TRANSFER_STREAMS` unset, 1, 2, 16 and 64 on the server. Include Windows, macOS and Linux.

## 4. Network and storage matrix

Apply shaping only inside the test environment or pace the local fixture. The profiles are suggested inputs. Record achieved throughput in both directions, round-trip time and packet loss. Leave the host's shared connection unchanged.

| Profile | Down / up | RTT and disruption | What to check |
| --- | --- | --- | --- |
| Constrained | 5 / 1 Mb/s | 150 ms, 1% loss | Small weights finish and cancellation stays responsive. |
| Home Wi-Fi | 50 / 10 Mb/s | 50 ms, 15 s outage halfway through | Resume without restarting the entire file. |
| Asymmetric | 500 / 5 Mb/s | 80 ms, background upload | Observe stalls and retries when upstream capacity is scarce. |
| Office | 1 Gb/s symmetric | 20 ms, then a proxy that rejects ranges | Recover from transient failures and explain unsupported ranges. |
| Fast local SSD | 10 Gb/s or faster, both ways | Native RTT, no competing test traffic | Measure full throughput, the hash backlog and end-to-end install time. |
| Shared link | Same fast link | Start a second download 10 s in for 24 s, then repeat with sustained overlap | Record both timelines and the recovery rate after contention ends. Keep these results separate from isolated runs. |
| Storage limited | Same fast link | Throttle writes on a disposable volume | Separate disk wait from network retries. Check memory and file descriptor growth. |

## 5. Compare performance

1. Use a small decision or embedding model, a sub-GB GGUF and safetensors file, a medium model, a large sharded model and a single file over 100 GB. For the large comparison use all 17 Qwen2.5-32B-Instruct safetensors shards and DeepSeek V4 Flash Q2_K GGUF. Exercise a full `qwen2.5:72b` registry pull separately.
2. Pin repository revision, file list, sizes and digests. Use the same output bytes for Ollama, Hugging Face Hub with high-performance Xet, and aria2. Record versions, flags, actual Xet dispatch, and what each client verifies inside its timer. Time the Ollama transfer library for Hub weights. For 72B time the entire `POST /api/pull` through successful installation.
3. Alternate control and candidate order. Rotate all clients, using a fresh model and client cache for every trial. Run one job on one machine at a time, including the independent audit. Run at least three trials per cell. Keep slow runs and report failures separately. Compare like hardware, storage, network and timing boundaries.
4. Record time to first byte, 95% written, last write, last hash, publication and client return. Track peak written-but-unhashed bytes, requests, retry counts, bytes received and HTTP statuses. If a pause follows the last hash, time file close, rename and worker shutdown separately before changing network policy.
5. Report individual times, median, range and paired deltas. For one cross-client result, take the geometric mean of the four median time ratios across two formats and two machines. Exclude registry installs and contention. Do not claim a win from a small difference within the run-to-run spread.

**Regression checks.** Reject integrity, resume, cancellation, cache or resource-limit regressions regardless of speed. Compare each workload with its own fresh control. On comparable 10 GbE Linux hardware, keep the 72B median below 52 seconds and report every run exceeding that target. Look for repeatable changes in the slowest workloads before increasing concurrency or issuing more requests.

**Record for the next engineer.** Include commit IDs, OS, disk and available space, profile, model revision, cold or warm store, client order, all timings, hash outcome, retries, failure stage and a minimal reproduction. Keep machine names, credentials, storage URLs and private traces out of public logs.
