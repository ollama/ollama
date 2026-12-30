# Model pull test plan

A successful pull must leave the requested manifest and exactly the expected bytes in each new blob. The server can report all bytes received while SHA-256 and the final file sync are still running. Measure through successful completion. Check the digest and file size independently after timing.

## Local checks

From the repository root, with [the development prerequisites](../docs/development.md) installed, run the following. The transfer fixtures use Go's virtual clock and local HTTP servers.

```sh
go test -count=1 -shuffle=on ./transfer ./server ./manifest ./envconfig ./progress ./cmd/...
go test -race -count=2 -shuffle=on ./transfer ./server ./manifest ./envconfig
go test -race -count=15 -shuffle=on -run '^Test(Download(BusyStorage|ExpiredLink|ResumeWithoutRanges|DiscardsUnsupportedPartial|Concurrently|Shards|Resume|SlowConnections)|TakeNext|TakeOver)$' ./transfer
go vet ./transfer ./server ./envconfig
golangci-lint run --timeout=8m ./transfer ./server ./envconfig
go build -o ./ollama .
```

Use [the transfer fixtures](download_test.go) for deterministic faults. Use [the server tests](../server/images_test.go) for manifest selection, installation, progress and cleanup.

| Condition | Check |
| --- | --- |
| Small file cut off halfway, server ignores Range | `TestDownloadResumeWithoutRanges` covers an immediate retry and a new pull. Accept a valid full body, skip the prefix already on disk, and count it once. Verify the whole file. The warm pull must make no further storage requests. |
| Large file, server ignores Range | `TestDownloadDiscardsUnsupportedPartial` checks the error and removal of that blob's unusable partial and record. Retry against a working source in the same directory. |
| Cached storage URL returns 429 or 503 | `TestDownloadBusyStorage` checks the first Retry-After and a single registry lookup. `TestDownloadRetries` covers both forms of Retry-After. Check cancellation during the wait. |
| Expired storage URL | `TestDownloadExpiredLink` covers 400, 401 and 403. Time the affected request from rejection to the fresh response. A registry authentication challenge has its own token refresh path. |
| Several large files | `TestDownloadShards` checks overlapping progress with an early gap and a shared request limit. `TestTakeNext` covers unequal part counts and saved ranges. |
| Range size changes | `TestLargeBlobParts` covers the 16 GiB boundary. `TestLargeBlobResumesSmallerParts` checks for holes in the new layout around a saved 16 MiB range. Repeat a stopped pull with some shards already cached. Count each distinct missing blob once. |
| macOS receive buffers | Run `TestRangeReadBuffer` and `TestLargeDownloadPreservesClient`. Check a long path, a proxy, a custom transport and a small stream limit. A socket hint must never fail a pull. |
| The first part stalls | `TestDownloadResume` blocks the first range. Later ranges must appear in the checkpoint. Restart from a stale checkpoint, fetch the holes and rehash the saved bytes. |
| Uniformly slow link, slow peer or outage | Run `TestDownloadSlowLink`, `TestDownloadSlowConnections`, `TestDownloadStallWithOneStream` and `TestDownloadOutage`. Count extra requests and duplicate bytes separately. No request may assume a link rate before a sizable request has finished. |
| Corrupt or replaced file | Run `TestDownloadResumeCorrupt`, `TestDownloadOversizedPartial`, `TestDownloadIgnoresBadRecords` and `TestDownloadReplacedPartial`. Never install a different file, invalid digest or trailing bytes. |
| Model update | `TestPullModelPrunesReplacedTensors` checks that unused tensors disappear and shared tensors remain. Exercise a failed update as well. The old manifest must still work. |

## End-to-end tests

Use a disposable model store and an unused loopback port. Start this server in a dedicated terminal. Keep the printed directory for restart tests. Only interrupt this test process.

```sh
sandbox=$(mktemp -d)
printf 'Test directory %s\n' "$sandbox"
HOME="$sandbox" OLLAMA_MODELS="$sandbox/models" OLLAMA_HOST=127.0.0.1:11567 ./ollama serve
```

After confirming the private server is listening, run in a second terminal.

```sh
export OLLAMA_HOST=127.0.0.1:11567
./ollama pull all-minilm
curl --fail-with-body -sS -H 'Content-Type: application/json' \
  -d '{"model":"all-minilm","stream":false}' http://127.0.0.1:11567/api/pull
```

Check for a final success event and unchanged blob modification times on the warm pull. Repeat with streaming enabled. Confirm progress remains between zero and the layer size. Check the current manifest in `manifests-v2`, including its config, and the downgrade reference in `manifests`. Recompute the SHA-256 of each blob. Remove only the disposable store after stopping its server.

Repeat these cases with a larger model on Linux, macOS and Windows. Use an isolated fixture or test network for disruption. Record which cases were simulated.

1. **[Crash during a long pull](https://github.com/ollama/ollama/issues/19337).** Wait for a nonempty `-partial.json` file. Kill the private server without graceful shutdown. Age the partial and its record by two hours, restart using the same store and pull again. No recorded range should transfer twice. Check pruning on both sides of seven days with `TestPruneLayersKeepsRecentPartialDownloads`.
2. **Simultaneous pulls.** Start three clients with the same digest. Wait for progress on all three. Cancel the first, then repeat canceling only a waiter. Remaining clients must finish without a second full transfer. Check for leftover partials, blocked API calls and backward progress.
3. **[Connection changes](https://github.com/ollama/ollama/issues/16917) and [slow Wi-Fi](https://github.com/ollama/ollama/issues/17329).** Cut the connection mid-body and expire the old storage URL. Resume at a second endpoint. Separately switch between two Wi-Fi networks on a dedicated machine. Record new requests, bytes, retries and time to recovery. Require success without clearing the cache or restarting the application.
4. **[Proxy errors](https://github.com/ollama/ollama/issues/19675) and [zero progress](https://github.com/ollama/ollama/issues/8533).** Fail before manifest headers, return a short HTML error body, truncate a valid response, and send wrong range metadata. Identify the failing host or stage and preserve the HTTP status. Never print tokens or signed query strings.
5. **[Disk full](https://github.com/ollama/ollama/issues/1731) and [digest mismatch](https://github.com/ollama/ollama/issues/941).** Exhaust a quota-limited test volume during a write. Free space and retry in the same process. In a separate test, alter one saved byte while preserving file length. Verify that the failure leaves no installed corrupt blob and that a clean retry succeeds.

## Performance gate

Use fresh directories for every timed job. Pin the manifest, file sizes and digests. Alternate control and candidate order, run one job at a time and use at least three trials per workload when making a performance claim. Retain slow runs. Record the client, commit, OS, filesystem, available space, network rates, timings, request count, bytes, retry count and integrity outcome.

| Profile | Workloads and checks |
| --- | --- |
| Dedicated 10 GbE, Mac Studio and Linux NVMe | Pull a small embedding or decision model, a small GGUF, a 27B model and a 72B model. Check 17 large safetensors shards and one GGUF above 100 GB separately. |
| 5/1, 40/4, 100/20, 300/50 and 1000/200 Mb/s down/up | Use a small reranker or embedding model at the slow end, then 0.5B GGUF and safetensors files. Share both rate limits across the client's connections. Repeat with added latency, 1% loss and a 15-second outage. Keep traffic shaping local to the test. |
| Physical Wi-Fi | Bind only the test sockets to the wireless interface. Record the interface byte counts before and after each trial, including for Xet, and reject results that bypass the link. Run a separate test for changing networks. |
| Shared connection | Start a second download or upload ten seconds into a large pull. Stop it after 30 seconds, then repeat with sustained contention. Measure both clients and recovery. |
| Limited storage throughput | Use a disposable slow volume. Time the last network byte, end of hashing, file sync, rename and API return separately. On Linux, compare with and without range writeback on the same filesystem. Require a successful final sync in both builds. |

Repeat with `OLLAMA_MAX_TRANSFER_STREAMS` unset and set to 1, 4, 16 and 64 on the server. Check the shared limit across shards and the HTTP/1.1 connection count. Require an observed average of 1 MiB/s per active stream before growing beyond 16. Keep the existing scheduler if a replacement loses on either real host or the slow link.

Report each trial, median and range. Separate transfer-library timings from full API installs. For comparisons with Hugging Face Xet and aria2, use identical output files and fresh client caches. Record what each timer includes and audit all outputs. A performance gain cannot justify weaker verification, skipped syncs, lost resume data or failed cancellations.

For 72B, time the registry request through a successful `/api/pull` response. Use a separate pair of runs on the same pinned Hub file for an Xet comparison. Equal file sizes do not imply equal digests. For each 10 GbE host, compare the 17 shards and the single 100 GB file against the previous Ollama build as well. A win over Xet can hide a regression against Ollama.

Verify that a file of 16 GiB or more starts with 32 MiB requests. Individual 4 GB shards still start with 16 MiB requests even when the model exceeds 16 GiB. On macOS the receive buffer decision uses the total uncached size across all distinct files. Check both paths with fewer than 64 streams, with the default pool, and through an HTTPS proxy.

If run times drift, repeat each comparison back to back in both orders. Record free disk space before each pull, write throughput, time spent waiting for I/O and the number of range takeovers. Keep these pairs visible alongside the full series. Separate canceled tuning probes and trials with extra instrumentation from the production timings.
