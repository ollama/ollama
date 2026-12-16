#!/usr/bin/env bash
# End-to-end clean builder for Ollama for HarmonyOS PC (ARM64 + Kirin X90 NPU plugin).
# Orchestrates all 3 repositories:
#   1) ho-llama-models  -> (optional .omc rebuild) + libllama-kirin-npu.so
#   2) ho-llama.cpp     -> libllama + llama-server/cli/bench/quantize (via build_runtime.py)
#   3) ho-ollama        -> Go ollama/ollama-app + React UI + ArkTS HAP + ollama.hnp -> ollama.hap
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OLLAMA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

OUT_DIR=""
LLAMA_SRC=""
MODELS_SRC=""
PLUGIN_SO=""
QWEN4_X90_DIR=""
SDK_ROOT="${DEVECO_SDK_HOME:-}"
TOOLS_DIR="${HARMONY_TOOLS_BIN:-}"
GO_BIN="${PICO_GO:-$(command -v go || true)}"
JAVA_HOME_ARG="${JAVA_HOME:-}"
CANN_SDK="${CANN_SDK:-}"
MODE="debug"
OMC_DIR_ARG=""
REBUILD_OMC=0
DIAGNOSTIC_BUNDLE=0
WITH_LLAMA_SIMPLE=0
WITH_ONBOARDING=0
NO_TLS=0
SKIP_NPM_CI=0
CACHE_DIR=""

usage() {
    cat <<EOF
Usage: $(basename "$0") --out <dir> --llama-src <ho-llama.cpp> (--models-src <ho-llama-models> | --kirin-npu-plugin <.so>) [options]

Required:
  --out <dir>                    Fresh output directory outside source trees (must not exist or be empty)
  --llama-src <path>             Path to ho-llama.cpp checkout (harmonyos branch)
  --models-src <path>            Path to ho-llama-models checkout (main branch)
    OR --kirin-npu-plugin <.so>  Prebuilt libllama-kirin-npu.so (skips Stage 0/1)
  --sdk-root <path>              HarmonyOS SDK root containing default/{openharmony,hms} (or DEVECO_SDK_HOME)
  --tools-dir <path>             HarmonyOS command-line-tools/bin containing hvigorw & ohpm (or HARMONY_TOOLS_BIN)
  --go <path>                    Go 1.26+ compiler binary (or PICO_GO / PATH)
  --java-home <path>             JDK 17 root directory (or JAVA_HOME)

Optional:
  --qwen4-x90-dir <path>         Verified pair of ARM64 Qwen4 workers and qwen4-x90.json
  --mode <debug|release>         HAP build mode (default: debug)
  --cann-sdk <path>              CANN 9.3.0 Mobile SDK root (required when building from --models-src without prebuilt --omc-dir)
  --omc-dir <path>               Directory containing prebuilt .omc blobs (skips Stage 0 if all 4 .omc exist)
  --rebuild-omc                  Force recompilation of all 4 .omc blobs (ignores source-hash cache)
  --diagnostic-bundle            Build with com.hkrc.deviceprobe bundleName (for local diagnostic signing profiles)
  --with-llama-simple            Also build/bundle llama-simple example binary (off by default)
  --with-onboarding              Keep upstream first-run onboarding flow (skipped by default; opens main Chat+Sidebar directly)
  --no-tls                       Disable LibreSSL HTTPS build (minimal dev build only)
  --skip-npm-ci                  Skip 'npm ci' if frontend node_modules is already cached
  --cache <dir>                  Shared build cache directory (default: <out>/cache)
  -h, --help                     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out)               OUT_DIR="$2"; shift 2 ;;
        --llama-src)         LLAMA_SRC="$2"; shift 2 ;;
        --models-src)        MODELS_SRC="$2"; shift 2 ;;
        --qwen4-x90-dir)     QWEN4_X90_DIR="$2"; shift 2 ;;
        --kirin-npu-plugin)  PLUGIN_SO="$2"; shift 2 ;;
        --sdk-root)          SDK_ROOT="$2"; shift 2 ;;
        --tools-dir)         TOOLS_DIR="$2"; shift 2 ;;
        --go)                GO_BIN="$2"; shift 2 ;;
        --java-home)         JAVA_HOME_ARG="$2"; shift 2 ;;
        --cann-sdk)          CANN_SDK="$2"; shift 2 ;;
        --omc-dir)           OMC_DIR_ARG="$2"; shift 2 ;;
        --mode)              MODE="$2"; shift 2 ;;
        --rebuild-omc)       REBUILD_OMC=1; shift ;;
        --diagnostic-bundle) DIAGNOSTIC_BUNDLE=1; shift ;;
        --with-llama-simple) WITH_LLAMA_SIMPLE=1; shift ;;
        --with-onboarding)   WITH_ONBOARDING=1; shift ;;
        --no-tls)            NO_TLS=1; shift ;;
        --skip-npm-ci)       SKIP_NPM_CI=1; shift ;;
        --cache)             CACHE_DIR="$2"; shift 2 ;;
        -h|--help)           usage; exit 0 ;;
        *)                   echo "[ERROR] Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

# Validate required arguments
for pair in \
    "OUT_DIR:--out" \
    "LLAMA_SRC:--llama-src" \
    "SDK_ROOT:--sdk-root" \
    "TOOLS_DIR:--tools-dir" \
    "GO_BIN:--go" \
    "JAVA_HOME_ARG:--java-home"; do
    var="${pair%%:*}"
    flag="${pair#*:}"
    if [[ -z "${!var}" ]]; then
        echo "[ERROR] Missing required argument: $flag" >&2
        exit 2
    fi
done

if [[ -z "$MODELS_SRC" && -z "$PLUGIN_SO" ]]; then
    echo "[ERROR] Provide either --models-src <ho-llama-models> or --kirin-npu-plugin <libllama-kirin-npu.so>" >&2
    exit 2
fi
if [[ "$MODE" != "debug" && "$MODE" != "release" ]]; then
    echo "[ERROR] --mode must be 'debug' or 'release' (got: $MODE)" >&2
    exit 2
fi

LLAMA_SRC="$(cd "$LLAMA_SRC" && pwd)"
SDK_ROOT="$(cd "$SDK_ROOT" && pwd)"
TOOLS_DIR="$(cd "$TOOLS_DIR" && pwd)"
JAVA_HOME_ARG="$(cd "$JAVA_HOME_ARG" && pwd)"
GO_BIN="$(realpath "$GO_BIN")"

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
CACHE_DIR="${CACHE_DIR:-$OUT_DIR/cache}"
mkdir -p "$CACHE_DIR"

export HARMONY_NATIVE_SDK="$SDK_ROOT/default/openharmony/native"
export HARMONY_SDK="$SDK_ROOT/default"
export PICO_GO="$GO_BIN"
export CGO_CFLAGS="${CGO_CFLAGS:--O2 -march=armv8.6-a+bf16}"
export CGO_CXXFLAGS="${CGO_CXXFLAGS:--O2 -march=armv8.6-a+bf16}"

echo "========================================================================"
echo "  Ollama for HarmonyOS PC (ARM64 + Kirin X90 NPU) Clean Build Pipeline"
echo "========================================================================"
echo "  ho-ollama       : $OLLAMA_ROOT"
echo "  ho-llama.cpp    : $LLAMA_SRC"
echo "  ho-llama-models : ${MODELS_SRC:-<prebuilt plugin>}"
echo "  out             : $OUT_DIR"
echo "  mode            : $MODE (diagnostic_bundle=$DIAGNOSTIC_BUNDLE)"
echo "  sdk             : $SDK_ROOT"
echo "  go              : $GO_BIN"
echo "  java            : $JAVA_HOME_ARG"
echo "========================================================================"

# Stage 0 & 1: Build Kirin NPU plugin (.so) from ho-llama-models
if [[ -z "$PLUGIN_SO" ]]; then
    MODELS_SRC="$(cd "$MODELS_SRC" && pwd)"
    OMC_DIR="${OMC_DIR_ARG:-$OUT_DIR/omc}"
    NEED_OMC_BUILD=0
    if [[ "$REBUILD_OMC" -eq 1 ]]; then
        NEED_OMC_BUILD=1
    else
        for f in x90_qwen9b_prefill_prod.omc x90_qwen9b_decode_prod.omc x90_qwen9b_lmhead_prod.omc x90_qwen9b_vit_prod.omc; do
            if [[ ! -f "$OMC_DIR/$f" ]]; then
                NEED_OMC_BUILD=1
                break
            fi
        done
    fi
    if [[ "$NEED_OMC_BUILD" -eq 1 ]]; then
        if [[ -z "$CANN_SDK" ]]; then
            echo "[ERROR] Missing compiled .omc blobs in $OMC_DIR; pass --cann-sdk <path/to/cann-9.3.0> (or provide --omc-dir / --kirin-npu-plugin)" >&2
            exit 2
        fi
        echo ""
        echo "[Stage 0/5] Compiling 4 Kirin X90 Qwen3.5-9B production OMCs from AscendC source..."
        OMC_ARGS=(
            --cann-sdk "$CANN_SDK"
            --build-dir "$CACHE_DIR/omc-build"
            --out-dir "$OMC_DIR"
        )
        if [[ "$REBUILD_OMC" -eq 1 ]]; then
            OMC_ARGS+=(--force)
        fi
        python3 "$MODELS_SRC/runtime/kirin_npu_plugin/build_omcs.py" "${OMC_ARGS[@]}"
    else
        echo ""
        echo "[Stage 0/5] Using existing .omc directory: $OMC_DIR"
    fi
    PLUGIN_SO="$OUT_DIR/plugin/libllama-kirin-npu.so"
    echo ""
    echo "[Stage 1/5] Building libllama-kirin-npu.so..."
    bash "$MODELS_SRC/runtime/kirin_npu_plugin/build_plugin.sh" \
        --sdk "$SDK_ROOT/default" \
        --omc-dir "$OMC_DIR" \
        --out "$PLUGIN_SO"
else
    PLUGIN_SO="$(realpath "$PLUGIN_SO")"
    echo ""
    echo "[Stage 1/5] Using prebuilt Kirin NPU plugin: $PLUGIN_SO"
fi

# Stage 2: Build ho-llama.cpp + Go CLI + bundle Kirin NPU plugin
echo ""
echo "[Stage 2/5] Building ARM64 runtime (ho-llama.cpp + ollama CLI + Kirin NPU plugin)..."
RUNTIME_ARGS=(
    --arch arm64
    --experimental-arm64-go
    --router
    --llama-port "$LLAMA_SRC"
    --runner-objects "$LLAMA_SRC"
    --sdk "$HARMONY_NATIVE_SDK"
    --go "$GO_BIN"
    --kirin-npu-plugin "$PLUGIN_SO"
    --cache "$CACHE_DIR"
    --out "$OUT_DIR/runtime"
)
if [[ -n "$QWEN4_X90_DIR" ]]; then
    RUNTIME_ARGS+=(--qwen4-x90-dir "$QWEN4_X90_DIR")
fi
if [[ "$NO_TLS" -eq 0 ]]; then
    RUNTIME_ARGS+=(--tls)
fi
if [[ "$WITH_LLAMA_SIMPLE" -eq 1 ]]; then
    RUNTIME_ARGS+=(--with-llama-simple)
fi
python3 "$OLLAMA_ROOT/harmonyos/tools/build_runtime.py" "${RUNTIME_ARGS[@]}"

PREPARED_OLLAMA="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["ollama"])' \
    "$OUT_DIR/runtime/source-selection.json")"

# Stage 3: Build official desktop APP (React frontend + Go ollama-app + helpers)
echo ""
echo "[Stage 3/5] Building official desktop APP (React UI + Go ollama-app + C helpers)..."
APP_ARGS=(
    --experimental-arm64
    --source "$PREPARED_OLLAMA"
    --runtime-payload "$OUT_DIR/runtime/payload"
    --out "$OUT_DIR/app-runtime"
)
if [[ "$SKIP_NPM_CI" -eq 1 ]]; then
    APP_ARGS+=(--skip-npm-ci)
fi
if [[ "$WITH_ONBOARDING" -eq 1 ]]; then
    APP_ARGS+=(--with-onboarding)
fi
python3 "$OLLAMA_ROOT/harmonyos/tools/build_official_app.py" "${APP_ARGS[@]}"

# Stage 4: Build native ArkTS/NAPI HAP shell for arm64-v8a
echo ""
echo "[Stage 4/5] Building HarmonyOS ARM64 HAP shell (mode=$MODE)..."
HAP_ARGS=(
    --arch arm64
    --mode "$MODE"
    --tools-dir "$TOOLS_DIR"
    --java-home "$JAVA_HOME_ARG"
    --sdk-root "$SDK_ROOT"
    --out "$OUT_DIR/hap-build"
)
if [[ "$DIAGNOSTIC_BUNDLE" -eq 1 ]]; then
    HAP_ARGS+=(--bundle-name com.hkrc.deviceprobe)
fi
python3 "$OLLAMA_ROOT/harmonyos/tools/build_hap.py" "${HAP_ARGS[@]}"

# Stage 5: Package ollama.hnp + unsigned ollama.hap
echo ""
echo "[Stage 5/5] Packaging ollama.hnp + full unsigned ollama.hap..."
PKG_ARGS=(
    --experimental-arm64
    --native "$OUT_DIR/hap-build/entry-default-unsigned.hap"
    --build-record "$OUT_DIR/hap-build/identity.json"
    --runtime "$OUT_DIR/app-runtime"
    --sdk "$SDK_ROOT/default/openharmony"
    --java "$JAVA_HOME_ARG/bin/java"
    --out "$OUT_DIR/packaged"
)
if [[ "$DIAGNOSTIC_BUNDLE" -eq 1 ]]; then
    PKG_ARGS+=(--diagnostic-bundle)
fi
python3 "$OLLAMA_ROOT/harmonyos/tools/package_full_hap.py" "${PKG_ARGS[@]}"

FINAL_HAP="$OUT_DIR/packaged/ollama.hap"
echo ""
echo "========================================================================"
echo "  [SUCCESS] Clean unsigned HAP built and contract-verified!"
echo "  HAP     : $FINAL_HAP"
echo "  HNP     : $OUT_DIR/packaged/hnp-packed/ollama.hnp"
echo "  Plugin  : $PLUGIN_SO"
echo "  Receipt : $OUT_DIR/packaged/identity.json"
echo "========================================================================"
echo "Next (signing): configure signing in an isolated DevEco project, run"
echo "  python3 $OLLAMA_ROOT/harmonyos/tools/stage_packaged_hap_signing.py --app <isolated-hap-project> --hap $FINAL_HAP"
echo "and invoke hvigorw assembleHap/SignHap, then install with: hdc install -r <signed.hap>"
