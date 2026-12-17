# HarmonyOS Build & Packaging Tools

See [../../HARMONYOS.md](../../HARMONYOS.md) and [../../docs/BUILD_KIRIN_NPU_HAP.md](../../docs/BUILD_KIRIN_NPU_HAP.md) for complete build commands and prerequisite setup.

- `build_kirin_npu_hap.sh`: End-to-end clean builder orchestrating NPU plugin compilation, `ho-llama.cpp` runtime build, React/Go desktop app build, ArkTS HAP shell compilation, and HNP/HAP packaging.
- `build_runtime.py`: Builds native `llama.cpp` tools/libraries and the `ollama` Go CLI from pinned upstream Git commits (`harmonyos/upstream-lock.json`) plus the owned HarmonyOS patches.
- `prepare_official_app.py` & `build_official_app.py`: Applies HarmonyOS Go/React adaptations, builds the React UI, and compiles `ollama-app` and C helpers.
- `build_hap.py` & `package_full_hap.py`: Builds the native ArkTS/NAPI HAP shell, packages `ollama.hnp`, and verifies archive contracts via `hap_contract.py`.
- `sign_local_installer.py` & `stage_packaged_hap_signing.py`: Signs sideloadable HarmonyOS PC `.app` installers (API 26.0.1+) or stages `ollama.hap` into an external DevEco signing project.
- `build_local_x90_app.py`: Builds the ArkTS child-process `.app` variant for `Qwen4 35B A3B`.
- `publish_preview_release.py`: Publishes or updates GitHub Release assets with SHA-256 verification.

Keep all generated packages, intermediate directories, signing keys, and logs outside tracked source.
