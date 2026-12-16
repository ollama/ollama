#!/usr/bin/env bash
set -euo pipefail
# Requires the pinned upstream tree plus ollama_harmony_manifest_copy.patch.
source_dir="${1:?Ollama source directory}"
output_file="${2:?absolute output binary path}"
sdk_native="${HARMONY_NATIVE_SDK:?Set HARMONY_NATIVE_SDK to the native SDK directory}"
go_bin="${PICO_GO:-go}"
test -f "$source_dir/manifest/copy_policy_harmony.go"
cd "$source_dir"
target_arch="${HARMONY_GOARCH:-amd64}"
case "$target_arch" in
  amd64) target_triple=x86_64-linux-ohos; arch_flags="" ;;
  arm64) target_triple=aarch64-linux-ohos; arch_flags="-march=armv8.2-a+bf16" ;;
  *) echo "Unsupported HarmonyOS Go architecture" >&2; exit 2 ;;
esac
export GOOS=linux GOARCH="$target_arch" CGO_ENABLED=1 GOTOOLCHAIN=local
export CC="$sdk_native/llvm/bin/clang --target=$target_triple --sysroot=$sdk_native/sysroot $arch_flags"
export CXX="$sdk_native/llvm/bin/clang++ --target=$target_triple --sysroot=$sdk_native/sysroot $arch_flags"
# Experimental Linux Go runtime + OHOS C bindings, not a native GOOS port.
# Prefer the target libc resolver without requiring a diagnostic GODEBUG setting.
# Keep upstream net unchanged; CGO_ENABLED=1 is required above.
go_flags=(-tags=harmonyos,netcgo -trimpath)
if [[ "$target_arch" == arm64 ]]; then
  go_flags+=(-buildmode=pie)
fi
exec "$go_bin" build "${go_flags[@]}" -o "$output_file" .
