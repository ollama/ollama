# Local installer for Qwen4 35B on Kirin X90

This is an opt-in build for text chat on HarmonyOS PC. For installation and
model downloads see the [user guide](../../docs/QWEN4_X90.md). The ordinary
HDC package keeps its public HNP, CLI and generic runners.

## Process ownership

The entry ability uses the [ArkTS child process API](https://developer.huawei.com/consumer/cn/doc/harmonyos-references/js-apis-app-ability-childprocessmanager/)
to start the packaged desktop, Ollama core and one text worker. Each runs in
a separate process. The host loads only named libraries from the signed
application. There are no model weights or separate executables in this build.

- The desktop can request the core. Only the core can request a short or
  long worker. A per-child socket pair carries a launch request and one
  descriptor for the parent and child to communicate. The host matches the
  child's PID to the PID returned by the OS before acknowledging startup.
- The core reports its actual listener to the desktop on the private
  channel. The desktop also probes the HTTP service. A different listener
  on the port cannot satisfy the launch protocol by itself.
- The desktop's private lifeline runs until tray Quit or host loss. Closing
  just the window preserves the tray. Quit drains the services, checks
  child control sockets and matches the desktop shutdown acknowledgement
  with its PID and start time. An unresolved launch prevents a clean Quit.
- The Go services use `-buildmode=c-shared`. The Go overlay adapts
  ARM64 thread-local storage and constructor arguments for loading a
  library after Ark has created threads. The overlay checks all five Go
  source hashes and does not modify the installed Go distribution.
- The local installer uses the private model store. Its model picker and
  download API are scoped to `qwen4:35b`. There is no generic server,
  independent CLI, multi-model support or custom store migration here.

## Release build

Use the [standard release process](../../docs/RELEASE_PROCESS.md) from a
clean `harmonyos` checkout with the same [SDK and native prerequisites](../../HARMONYOS.md).
Build [the full ARM64 release](../../docs/BUILD_KIRIN_NPU_HAP.md) first in a
fresh ignored build directory with the published plugin and executable
Qwen4 worker pair. Keep that complete output including the prepared source
under its cache directory. Use Go 1.26.0 for the base build.

Obtain the ARM64 local-installer worker assets from the authorized
`ho-llama-models` release `ark-v0.2.1-kirin-x90.1`. Verify the checksum
file against the release before using the assets. The two libraries and
`qwen4-x90-ark.json` must be from the same release. No private sources,
weights or model compiler are required to consume them.

Use Linux or WSL with Python 3.10+, Node 22+, npm, Git, GNU readelf,
[Go 1.26.12](https://go.dev/dl/) and the matching HarmonyOS 26.0.1
toolchain. Run the following from the repository root. Set `BASE` to the
full output above, `WORKERS` to the verified library directory, `CLT` to
the toolchain root and `LOCAL` to a new directory under `build/`.

```sh
(cd "$WORKERS" && sha256sum -c SHA256SUMS.txt)
python3 -m unittest discover -s harmonyos/tests -v
go test -race -tags harmonyos,harmony_ark ./harmonyos/ark/go/internal/harmonychild
python3 -B harmonyos/tools/build_local_x90_app.py \
  --base "$BASE" --workers "$WORKERS" --out "$LOCAL" \
  --go "$GO12612/bin/go" --sdk-root "$CLT/sdk" \
  --tools-dir "$CLT/bin" --java-home "$CLT/tool/jre" \
  --version "$VERSION" --version-code "$VERSION_CODE"
```

The builder stages the application and patches in fresh directories.
It verifies the base receipt, worker pair, entry points, dynamic TLS
relocations, frontend, bridge source hashes, module permissions and
release configuration. Check `$LOCAL/packaged/identity.json` and sign
`$LOCAL/packaged/ollama.hap` with
[sign_local_installer.py](../tools/sign_local_installer.py) as described in
the [release guide](../../docs/RELEASE_PROCESS.md), using
`--compatible-version 60101024`. Confirm the inner HAP and outer installer
both verify and the packaged libraries match the receipt. Keep signing
credentials outside the repository. Distribute the original signed
`.app` inside a stored ZIP with checksums.

## Device acceptance

Verify on a physical 32 GB Kirin X90 PC with the intended local distribution
signature. Check the app version, the four runtime digests in the private
`desktop/runtime-sha256.json` and the desktop and core listeners. Test an
empty store, ModelScope download, pause, resume, both shard hashes and
automatic selection. Send a prompt in the native window, cancel once,
check the draft, retry and verify the loading indicator and response.
Check idle eviction, tray Quit with a resident model, relaunch and
same-signature upgrades. Test the short and long workers separately with
matched prompts. Distinguish cold loading, time to first streamed text and
model-reported evaluation time.

Keep this scoped installer a separate pre-release. CLI and CPU fallback
results from the HDC package do not qualify this installer for full release.
