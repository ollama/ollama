# ho-ollama: Ollama for HarmonyOS PC Build & Packaging Guide

Downstream HarmonyOS PC (`harmonyos` branch) adaptation of [Ollama](https://github.com/ollama/ollama) producing an installable HarmonyOS PC `.app` (Developer ID local sideload installer) or `.hap` (HDC debug/release package), with optional Kirin X90 NPU acceleration via [ho-llama-models](https://github.com/hkrc-agents/ho-llama-models) and [ho-llama.cpp](https://github.com/hkrc-agents/ho-llama.cpp).

- **Full Unified Build Guide (`ho-ollama` + `ho-llama.cpp` + `ho-llama-models`)**: [docs/BUILD_KIRIN_NPU_HAP.md](docs/BUILD_KIRIN_NPU_HAP.md)
- **Release & Local `.app` Signing Guide**: [docs/RELEASE_PROCESS.md](docs/RELEASE_PROCESS.md)
- **Qwen4 35B A3B Setup & Local Installer Guide**: [docs/QWEN4_X90.md](docs/QWEN4_X90.md) and [harmonyos/ark/README.md](harmonyos/ark/README.md)

---

## 1. Build Environment Prerequisites

Prepare an `x86_64` Linux or WSL2 host with the following external tools (keep all SDKs, signing keys, and build outputs outside tracked source):

1. **Git**, **Python 3.10+**, **CMake 3.16+**, **Ninja** (or Make), and standard host C/C++ build tools.
2. **Go 1.26.0** (`linux/amd64`, [download](https://go.dev/dl/)).
3. **Node.js 22+ (recommended 24 LTS)** and **npm** ([download](https://nodejs.org/en/download)).
4. **HarmonyOS Command Line Tools 26.0.1+** ([official download](https://developer.huawei.com/consumer/en/doc/harmonyos-guides/ide-commandline-get)), providing `bin/{hvigorw,ohpm}`, `sdk/default/{openharmony,hms}`, and bundled `tool/jre` (or external **JDK 17+**).
5. **Sibling `ho-llama.cpp` checkout** on the `harmonyos` branch.
6. *(Optional, for Kirin X90 NPU support)*: Either a prebuilt `libllama-kirin-npu.so` or a `ho-llama-models` (`main`) checkout + **CANN 9.3.0 Mobile SDK** (`onnx` Python package installed).

---

## 2. One-Command Clean Build (Recommended)

Use a fresh output directory on a native Linux filesystem (e.g., `/tmp/clean-kirin-npu`):

```bash
./harmonyos/tools/build_kirin_npu_hap.sh \
  --out /tmp/clean-kirin-npu \
  --llama-src /path/to/ho-llama.cpp \
  --models-src /path/to/ho-llama-models \
  --cann-sdk /path/to/cann-9.3.0 \
  --sdk-root /path/to/command-line-tools-26.0.1.450/sdk \
  --tools-dir /path/to/command-line-tools-26.0.1.450/bin \
  --go /path/to/go1.26/bin/go \
  --java-home /path/to/command-line-tools-26.0.1.450/tool/jre \
  --mode debug
```

- Replace `--models-src ... --cann-sdk ...` with `--kirin-npu-plugin /path/to/libllama-kirin-npu.so` when using a prebuilt NPU plugin (no CANN SDK required).
- Pass `--mode release` for production release packages.
- Append `--qwen4-x90-dir /path/to/verified-qwen4-workers` to bundle the `Qwen4 35B A3B` short/long context workers.

Outputs:
- Unsigned full HAP: `/tmp/clean-kirin-npu/packaged/ollama.hap`
- Packaged HNP runtime: `/tmp/clean-kirin-npu/packaged/hnp-packed/ollama.hnp`
- Verification receipt: `/tmp/clean-kirin-npu/packaged/identity.json`

---

## 3. Signing for HarmonyOS PC (`.app` Sideload Installer or HDC `.hap`)

### Option A: Sideloadable `.app` Installer (HarmonyOS PC Double-Click Install, SDK 26.0.1+)

```bash
CLT=/path/to/command-line-tools-26.0.1.450
HO_SIGN_PWD='<keystore-password>' python3 harmonyos/tools/sign_local_installer.py \
  --hap /tmp/clean-kirin-npu/packaged/ollama.hap \
  --sdk-toolchains "$CLT/sdk/default/openharmony/toolchains/lib" \
  --java "$CLT/tool/jre/bin/java" \
  --keystore /path/outside-repo/signing/ho-ollama/ho-ollama.p12 \
  --key-alias ho-ollama \
  --cert /path/outside-repo/signing/ho-ollama/ho-ollama-developer-id.cer \
  --profile /path/outside-repo/signing/ho-ollama/ho-ollama-developer-id-profileRelease.p7b \
  --out-dir /tmp/release-signed \
  --prefix ollama-harmonyos-arm64
```

### Option B: HDC Debug / Release `.hap` Signing

Stage the unsigned `ollama.hap` into an external DevEco Studio signing project (kept outside this repository), run `hvigorw assembleHap`, and install via `hdc install -r`:

```bash
python3 harmonyos/tools/stage_packaged_hap_signing.py \
  --app /path/outside-repo/isolated-signed-hap-project \
  --hap /tmp/clean-kirin-npu/packaged/ollama.hap
```

---

## 4. Host & Contract Tests

```bash
python3 -m unittest discover -s harmonyos/tests -v
go test -race ./harmonyos/go/admission
go test -race -tags harmonyos,harmony_ark ./harmonyos/ark/go/internal/harmonychild
```
