# ho-ollama: HarmonyOS PC port (CPU & Kirin X90 NPU)

[Qwen4 35B A3B on X90 · 安装、下载与使用](docs/QWEN4_X90.md)

> **Building & Releasing the full ARM64 + Kirin X90 NPU HAP across all 3 repositories (`ho-ollama` + `ho-llama.cpp` + `ho-llama-models`)?**
> - Unified Build Guide: [docs/BUILD_KIRIN_NPU_HAP.md](docs/BUILD_KIRIN_NPU_HAP.md) and one-click script [harmonyos/tools/build_kirin_npu_hap.sh](harmonyos/tools/build_kirin_npu_hap.sh)  
> - Release & Artifact Management: [docs/RELEASE_PROCESS.md](docs/RELEASE_PROCESS.md)

This official-upstream fork contains the HarmonyOS Go/React adapters,
ArkWeb/ArkTS HAP shell, model-storage and service supervision code, patches, tests and build tools.
The prepared Go/React changes are also applied in the normal upstream source locations.
Keep generic fixes separate from downstream product work when preparing future upstream submissions.
[Supported build paths](harmonyos/STATUS.md)

See [HarmonyOS service launch designs](harmonyos/SERVICE_LAUNCH_DESIGNS.md) for the
maintained executable path and the earlier HAP-managed native-child experiment.

## Dependencies

Linux/WSL, Git, Python 3.10+, CMake, Ninja or Make, Go 1.26.0, Node 22+ (tested with 24), npm,
JDK 17, official HarmonyOS command-line tools/SDK (26.0.1 for the desktop installer, compatible API 23), and the
[ho-llama.cpp](https://github.com/hkrc-agents/ho-llama.cpp) `harmonyos` branch.
Dependencies are external; keep SDKs and generated results outside tracked source.
Obtain the SDK using the [official command-line tools instructions](https://developer.huawei.com/consumer/en/doc/harmonyos-guides/ide-commandline-get). Install [Go](https://go.dev/dl/), [Node.js](https://nodejs.org/en/download) and JDK 17 externally; select their paths explicitly.

## Matched runtime and APP

Run from the repository root and choose a fresh run directory under the Git-ignored
`build/` or `target/`. Both repositories may be cloned anywhere. Pass their paths explicitly.
The runtime recipe creates clean source trees from the tested Git base objects, then applies the
owned platform patches. It never copies a dirty upstream cache. The fork's `harmonyos/` adapters
are the maintained preparation inputs; generated prepared trees are build artifacts.

```bash
export HARMONY_NATIVE_SDK=/path/to/sdk/default/openharmony/native
export PICO_GO=/path/to/go1.26/bin/go
export PATH=/path/to/node24/bin:$PATH
run_dir="$PWD/build/harmonyos-x86_64"
python3 harmonyos/tools/build_runtime.py \
  --llama-port /path/to/ho-llama.cpp --runner-objects /path/to/ho-llama.cpp \
  --sdk "$HARMONY_NATIVE_SDK" --go "$PICO_GO" \
  --cache "$PWD/build/cache" --out "$run_dir/runtime"
prepared_ollama=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["ollama"])' \
  "$run_dir/runtime/source-selection.json")
python3 harmonyos/tools/build_official_app.py \
  --source "$prepared_ollama" \
  --runtime-payload "$run_dir/runtime/payload" --out "$run_dir/app-runtime"
```

Use `--tls --router` on the runtime builder for the existing LibreSSL/explicit CA-directory
and subprocess route. LibreSSL is fetched by the pinned upstream CMake recipe and its
archive SHA256 is checked. The native CA directory is supplied explicitly by the platform host.
Without `--tls`, HTTPS is unavailable; do not describe that minimal build as a complete product.
ARM64 native-only builds use `--arch arm64 --native-only`. The default Go/HAP recipe is x86_64; the explicit experimental ARM64 route is described below.
The runtime build emits native libraries/headers, binaries and hashes. The APP build performs
a real npm/React build before Go embeds the frontend; it does not synthesize empty assets.
All outputs are build candidates, not inherited device qualification.

## HAP and full packaging

```bash
python3 harmonyos/tools/build_hap.py --out "$run_dir/hap-build" \
  --tools-dir /path/to/command-line-tools/bin --java-home /path/to/jdk17 \
  --sdk-root /path/to/sdk --mode debug
python3 harmonyos/tools/package_full_hap.py \
  --native "$run_dir/hap-build/entry-default-unsigned.hap" \
  --build-record "$run_dir/hap-build/identity.json" --runtime "$run_dir/app-runtime" \
  --sdk /path/to/sdk/default/openharmony --java /path/to/jdk17/bin/java \
  --out "$run_dir/packaged"
```

The new full packager creates the HNP from the complete hash-checked payload and preserves
SDK HAP contents; it needs no historical signed package or frozen private runtime.
The HAP builder stages the project in `hap-build/app/` and exports the unsigned HAP
beside its build record.
Outputs are unsigned. Configure personal signing externally; no certificates are in the repository.
The public tree contains source and static test fixtures only. Keep output packages, logs and build receipts in the selected output directories.

## Validation

```bash
python3 -m unittest discover -s harmonyos/tests -v
# In app/ui/app, after npm ci and route generation:
npm run test -- --run
npm run build
python3 harmonyos/tools/test_model_storage.py \
  --web "$prepared_ollama/app/ui/app" --out "$run_dir/storage-tests"
# In the prepared source, after frontend dist has been built:
python3 harmonyos/tools/run_app_host_tests.py \
  --source "$prepared_ollama" --go "$PICO_GO" --out "$run_dir/app-host-check"
```

The independent HNP test app is built from [harmonyos/test-client](harmonyos/test-client/README.md); it needs no private scaffold, model or runtime binary in the source tree. Run its host tests with `node --test harmonyos/test-client/tests/*.test.mjs`.

For deliberate device tests, `harmonyos/tools/harmonyos_ui.py` and `run_hnp_automation.py`
accept `HDC` from the environment. They require an explicitly selected device and the
corresponding installed test client. They are not part of the offline build or a claim of
complete device acceptance. No model, SDK, device credentials or artifact path is bundled.


## Application-process power policy

The HAP declares `ohos.permission.BACKGROUND_MANAGER_POWER_SAVE_MODE` and requests
`backgroundProcessManager.PowerSaveMode.EFFICIENCY_MODE` (1, request staying out
of power-save mode) for its own PID in the launcher onCreate, before creating the main host, and
again in the main host onCreate before starting services. It retries while foregrounded with an active continuous task and before
hiding to the tray. The request stays active for the process lifetime; the OS clears it when the
PID exits. Ability destruction does not reset it because the process may be cached. Service stop still releases
TASK_KEEPING after verified shutdown, but does not reset the power request. It does not alter global system power mode.

Request before focus loss/minimization: applying it after Nap has already started
is not a reliable immediate exit mechanism. TASK_KEEPING remains necessary for
the existing background lifecycle contract. The helper checks `isPowerSaveMode`
and logs rejected requests or an effective power-saving state. Opening the APP
is still allowed, but managed inference admission requires a verified non-Nap
state before dispatching a new inference request.
The diagnostic is available through AppStorage key `processPowerPolicy`.

Closing to the tray uses `hideAbility()`, not `window.minimize()`. Hiding and
automatic window restoration never request notification authorization. Optional
notifications are published only when already enabled; users can open notification
settings explicitly. Notification delivery does not block subsequent tray actions.
A successful power request is not an unconditional scheduling guarantee: user
overrides and system decisions can still prevent it. Managed inference requests
return 503 if host admission or effective foreground placement cannot be confirmed.

**Scope is the HAP host PID only.** The maintained executable architecture uses
separate Go APP/core/runner processes. Neither this API call nor a successful
HAP readback proves that those processes inherited the exemption. Parent-to-child
requests did not qualify in the earlier native-child probe. Do not report the
Ollama runner as protected or faster until its actual resource groups and timed
inference are tested. No child PID guessing or hidden driver interface is used.

### Managed inference admission

Both supported service modes use the HAP policy: the public Ollama core request
middleware and the embedded llama-server POST handlers. This covers ordinary
clients as well as the built-in UI. Readiness, model administration and unrelated
HTTP endpoints do not trigger restoration. Unmanaged CLI/server launches remain
unchanged when `HARMONY_INFERENCE_ADMISSION_DIR` is absent.

The bridge supplies that private application-files directory to its owned APP
children. The HAP installs `InferenceAdmission` before launching services. A
cryptographically random request lease contains only the caller PID/start ticks;
it never contains prompts or model data. The HAP polls at 50 ms, verifies liveness,
coalesces pending requests, checks power mode1, and restores a hidden Ability
before acknowledging. Callers wait at most five seconds and independently verify
their foreground cpuset. A missing/rejected host fails closed before computation.
The directory is not selected through a public HTTP parameter.

Each HTTP request retains its lease until processing and streaming finish,
including disconnect and error cleanup. HAP busy protection uses all outstanding
leases, including queued/concurrent requests. Closing/minimizing an active window
restores it without requesting keyboard focus. When idle, tray hiding works as
before. Completion does not automatically hide the window; it becomes hideable
again. Stop rejects new admissions before draining owned services.

`TrayService.showPassive` makes the main window nonfocusable before showAbility
and keeps it so until explicit user Open restores the original property. It rolls
back on failure. Hiding/restoring never launches notification authorization; an
unanswered attached system dialog can regain focus with its host. Users configure
optional notifications through the explicit settings action. Never infer an
auxiliary window's owner from its name: verify its PID/UID and global focus.

The debug delayed-restore Want remains a separate diagnostic and is rejected by
release builds. The real request gate is not debug-only and does not require HDC,
a timer-triggered fake request or a global system power-mode change.

Tests include the admission broker lifecycle, MainAbility busy/coalescing rules,
strict power readback, Go middleware rejection before compute, and native request
ownership through streaming. SDK applications using libllama directly should use
the host pattern documented in ho-llama.cpp's SDK example, not this HTTP protocol.

Host behavior tests use an explicitly supplied external TypeScript compiler:

```sh
TYPESCRIPT_JS=/path/to/typescript/lib/typescript.js \
  node harmonyos/tests/test_process_power_policy.cjs
```

This checks own-PID scope, ordered release, effective-state warnings and rejection
recovery. The ARM64 isolation HAP has been rebuilt with the actual Go APP/core and
native services and checked through both real HTTP routes on HPR-W72. This
scoped check does not qualify the formal product provisioning profile, other
devices or every application feature. Preserve matched build and device receipts
when repeating the qualification.

### Explicit ARM64 Go/HAP candidate builds

The existing x86_64 default is unchanged. ARM64 Go candidates can now be built
with `build_runtime.py --arch arm64 --experimental-arm64-go`, followed by
`build_official_app.py --experimental-arm64` and
`package_full_hap.py --experimental-arm64`. The native-only route is still
available and does not imply Go or HAP qualification. The Go toolchain remains
Linux/arm64 plus OHOS cgo, not a new GOOS port.

For the tested Clang 15 toolchain, the bundled upstream MLX declaration requires
BF16 type support even when inference uses the CPU llama-server backend. Supply
`CGO_CFLAGS` and `CGO_CXXFLAGS` explicitly for a target known to support the chosen
ISA; the HPR-W72 candidate used `-O2 -march=armv8.6-a+bf16`. Do not assume that
this is safe on every ARM64 device. This compile setting is not a new optimized
ARM BF16 inference kernel.

`stage_packaged_hap_signing.py --app <isolated-project> --hap <packaged.hap>`
can stage a hash-pinned, post-packaging hook before DevEco's official SignHap
task. It uses the generated project's existing signing configuration and does
not export credentials. It refuses to overwrite an existing custom build hook.
Verify that every packaged HNP/native/ArkTS entry is unchanged in the signed HAP;
the official signer may add `.pages.info`. A profile must still authorize both
the actual bundle and the target device. `--diagnostic-bundle` on the packager
is an explicit com.hkrc.deviceprobe isolation build, not product provisioning.


A same-process mode2 -> mode1 cycle was unreliable after a minimized Nap state
on the tested system, despite a successful API reply while focused. A fresh
mode1 lifetime avoided Nap. Keep the request for the process lifetime, including
service stop/start and cached ability recreation, rather than resetting it on
service stop or UIAbility destruction. This does
not keep the CPU busy, change global power mode or replace TASK_KEEPING; the
idle host remains opted out of Nap until exit, subject to system/user policy.

The public launcher tags each forwarded action with a fresh `hostLaunchId`.
The main Ability retains a bounded history so restoring the same Ability cannot
replay an earlier explicit Open and regain focus. A parameterless lifecycle Want
is also ignored while passive inference owns the window. A new launcher or tray
Open remains an explicit focusable action. Host tests cover both replay forms.

On HarmonyOS ARM64, the GGUF runner and the app's independent llama-server service use the same packaged executable, `lib/ollama/llama-server`. Their CPU build flags come from `cpu_release_flags()` in the ho-llama.cpp checkout supplied with `--llama-port`, also used to build standalone libllama. The runtime builder checks the prepared scheduling, quantization and BF16 kernel sources against that checkout before compiling. Its `runtime-identity.json` records the CPU flags and payload hashes.

Managed scheduling is the ARM64 default. Each graph uses the process's current CPU allowance and the caller's thread ceiling. The Ollama parent or server router can also supply a per-process request budget. Foreground activation and Task Keeping remain responsibilities of the host app. [CPU scheduling contract](https://github.com/hkrc-agents/ho-llama.cpp/blob/harmonyos/harmonyos/CPU_SCHEDULING.md)

The HarmonyOS ARM64 Runner build imports the CPU ISA selector from the
specified `--llama-port` checkout. Its runtime payload includes the common
GGML base and two independent CPU modules. The Runner checks hardware
capabilities before loading the tuned module; GGML Q8_0 retains its K32
block scales in either module. Set `GGML_OHOS_FORCE_PORTABLE=1` before
starting the Runner to exercise the portable route. The runtime identity
records the selector inputs and hashes of the packaged modules.

For the ARM64 runtime, KleidiAI is built in for BF16 projections. GGML checks the device BF16 capability before enabling it. Set `GGML_KLEIDIAI_BF16=0` before starting the service to use the GGML BF16 control, or build with `--no-kleidiai` to omit the library. Other weight types retain their GGML paths. OpenBLAS is disabled.

| Weight format | HPR-W72 default | Why |
|---|---|---|
| Q4_0 and K-quants | GGML | The Q4_0 test found similar prefill and 17.7% lower decode throughput with KleidiAI. GGML already has interleaved weight layouts and Arm SIMD GEMV. The relative contribution of packing, kernel execution and threading has not been timed. K-quants require separate coverage. |
| Q5_0, Q5_1, Q5_K | GGML | On I8MM-capable targets, eligible Q5_0/Q5_1 prefill chunks expand into registers. Q5_K already uses compact interleaved matrix kernels. Single-token decode keeps its compact weight path. Dispatch is per tensor, including mixed GGUFs. |
| Q8_0 | GGML | KleidiAI improved prefill by 48.2% and reduced decode by 6.5%. I8MM handles more independent outputs in a batch. The current KleidiAI adapter also requantizes block scales to one scale per output channel at load time. GGML preserves the original block scales and has a dedicated SIMD GEMV. A mixed route needs accuracy, packing and memory validation. |
| BF16 | KleidiAI when available | Native BF16 DOT and MMLA use FP32 accumulators and avoid the generic GGML path's operand expansion and scalar FP64 accumulation. The Qwen3.5-0.8B device A/B improved prefill 18.47× and decode 3.52×. |
| FP16 | GGML | GGML already uses Arm FP16 SIMD multiply-accumulate in the dot product. The current KleidiAI FP16 dispatch needs SME2. The available Neon alternative has a different output type and has no same-model device comparison. |

Keep GGML as the default for Q8_0. In the HPR-W72 inventory tool-call probe, KleidiAI per-channel requantization reduced request time from 1121 ms to 888 ms but lowered the probability of closing the JSON at the required position from 38.44% to 16.58%. Segmenting KleidiAI at K32 moved the distribution closer to GGML but raised request time to 4115 ms. The fused K32 prototype is still a projection-level experiment. Revisit the default after a candidate preserves the original weight scales and meets both end-to-end performance and tool-call quality goals.
