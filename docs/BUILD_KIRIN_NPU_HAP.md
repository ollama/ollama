# Ollama for HarmonyOS PC（含麒麟 X90 9B NPU 插件）统一构建指南

如需包含 **Qwen4 35B A3B**，请同时传入 `--qwen4-x90-dir "$VERIFIED_WORKERS"`，
目录结构和配套版本见[35B 构建与安装说明](QWEN4_X90.md)。应用启动后通过
Models 页面按需下载原版 GGUF。签发可本地安装的 `.app` 需要 26.0.1 或更新版工具链。

本文档提供**从零干净重建**鸿蒙 PC ARM64 版 Ollama HAP（内置 `Qwen3.5-9B` Kirin X90 NPU 融合加速插件、`ollama` CLI 转发代理及独立 `llama.cpp` 原生命令行）的完整说明，覆盖全部 3 个仓库的分支、依赖关系、一键构建脚本、手工分步命令、签名及 `hdc` 部署。

---

## 1. 三仓库分支与依赖架构

| 仓库 | 目标分支 | 职责 | 产出 |
|---|---|---|---|
| **ho-llama-models** | `main` | 麒麟 X90 9B Paged Prefill(>256K)/Batch Decode(Q4_K_M Asym)/LMHead/ViT AscendC 融合算子、`.omc` 编译及自包含 NPU 插件 | `libllama-kirin-npu.so`（内嵌 4 个无权重 `.omc`） |
| **ho-llama.cpp** | `harmonyos` | `libllama` 鸿蒙 CPU 优化（双 ISA / KleidiAI BF16 / 物理核策略）与纯 C `dlopen` NPU 插件钩子 | 由 `ho-ollama` 驱动编译为 `libllama`、`llama-server/cli/bench/quantize` |
| **ho-ollama** | `harmonyos` | Go 桌面前端与后台服务、ArkTS/NAPI HAP 壳、HNP 打包与构建流水线 | `ollama.hnp` 与完整 `ollama.hap` |

### 依赖定义与耦合方式
1. **`ho-ollama` → `ho-llama.cpp`（源码补丁叠加）**
   - `harmonyos/upstream-lock.json` 锁定上游基准 commit（`ollama 8a971df3`、`llama.cpp b11351`）。
   - `build_runtime.py` 通过 `--llama-port` / `--runner-objects` 接收 `ho-llama.cpp` 路径，从干净 Git 对象导出基准代码后，自动调用 `ho-llama.cpp/harmonyos/tools/prepare_*.py`（含 `prepare_kirin_npu.py`）并叠加 `harmonyos/*.patch` 再由 CMake 编译（**不会读取脏工作区**）。
2. **`ho-ollama` / `ho-llama.cpp` → `ho-llama-models`（二进制松耦合）**
   - 编译 `ho-llama.cpp` **不依赖** `ho-llama-models` 源码，两侧仅约定版本化纯 C ABI（`ho-llama-models/include/kirin_npu_plugin.h` 与 `ho-llama.cpp/src/kirin-npu-plugin.h`）。
   - `ho-llama-models` 独立编出 `libllama-kirin-npu.so` 后，通过 `--kirin-npu-plugin` 打包进 HNP 的 `lib/`，运行时由 `libllama` 通过 `dlopen` 自动发现加载。

---

## 2. 外部依赖与环境准备（不入库）

在 Linux / WSL2（x86_64）宿主机上提前准备以下外部工具链：

1. **HarmonyOS Command Line Tools / SDK（API 23）**：包含 `bin/{hvigorw,ohpm}`、`sdk/default/openharmony` 与 `sdk/default/hms`（提供 `libhiai_foundation` / `libneural_network_core`）。
2. **Go 1.26.0**（Linux x86_64 宿主机编译器，用于 `GOOS=linux GOARCH=arm64 CGO_ENABLED=1` 交叉编译）。
3. **Node.js 22+（建议 24）与 npm**（编译 Ollama React 前端）。
4. **JDK 17**（供 `hvigorw` 与 `app_packing_tool.jar` 使用）。
5. **基础工具**：Git、Python 3.10+、CMake 3.16+、Ninja/Make。
6. **CANN 9.3.0 Mobile SDK**（+ Python `onnx`）：从源码编译 `ho-llama-models` 的 4 个 `.omc` 时需要（`.omc` 属于编译产物，不入库）。如果团队内部通过制品库分发预编好的 `libllama-kirin-npu.so`，应用侧同学可直接传 `--kirin-npu-plugin <.so>`，无需安装 CANN SDK。
7. **外部签名证书 / DevEco Studio 签名工程**：仓库不包含任何私钥与证书；构建产出为未签名 `ollama.hap`，签名步骤见第 5 节。

---

## 3. 方式一：一键从头干净构建（推荐）

在 `ho-ollama` 根目录执行统一串联脚本 `harmonyos/tools/build_kirin_npu_hap.sh`：

```bash
chmod +x harmonyos/tools/build_kirin_npu_hap.sh

./harmonyos/tools/build_kirin_npu_hap.sh \
  --out /tmp/clean-kirin-npu \
  --llama-src /path/to/ho-llama.cpp \
  --models-src /path/to/ho-llama-models \
  --cann-sdk /path/to/cann-9.3.0 \
  --sdk-root /path/to/command-line-tools/sdk \
  --tools-dir /path/to/command-line-tools/bin \
  --go /path/to/go1.26/bin/go \
  --java-home /path/to/jdk17 \
  --mode debug
```

### 常用可选参数
- **强制忽略缓存重编 `.omc`**：追加 `--rebuild-omc`（默认按源码哈希缓存，源码未改时秒级复用）。
- **直接复用预编译插件 `.so`（无需 CANN SDK）**：将 `--models-src` + `--cann-sdk` 替换为 `--kirin-npu-plugin /path/to/libllama-kirin-npu.so`。
- **正式发布模式**：将 `--mode debug` 改为 `--mode release`（禁用诊断命令，设 `buildMode=release`）。
- **本地诊断签名包名（`com.hkrc.deviceprobe`）**：追加 `--diagnostic-bundle`（默认包名为 `com.pico.ollama`）。
- **同时编入 `llama-simple`**：追加 `--with-llama-simple`（默认裁剪关闭）。
- **WSL2 提速建议**：将 `--out` 与 `--cache` 放在 Linux 原生文件系统（如 `/tmp/clean-kirin-npu` 或 `$HOME/build/...`），比放在 `/mnt/d/`（NTFS/9p）快约 10 倍。

构建成功后产出位于：
- 未签名完整 HAP：`<out>/packaged/ollama.hap`
- HNP 包：`<out>/packaged/hnp-packed/ollama.hnp`
- NPU 插件：`<out>/plugin/libllama-kirin-npu.so`
- 校验清单：`<out>/packaged/identity.json`

---

## 4. 方式二：手工分步构建（便于排查或单库迭代）

### 步骤 1（`ho-llama-models`）：编译 `libllama-kirin-npu.so`
```bash
cd /path/to/ho-llama-models

# 1. 编译 4 个无权重 .omc（产物不入库，由源码编译生成）：
python3 runtime/kirin_npu_plugin/build_omcs.py \
  --cann-sdk /path/to/cann-9.3.0 \
  --out-dir /tmp/kirin-build/omc

# 2. 编译自包含 ARM64 插件（内嵌上述 4 个 .omc）：
./runtime/kirin_npu_plugin/build_plugin.sh \
  --sdk /path/to/command-line-tools/sdk/default \
  --omc-dir /tmp/kirin-build/omc \
  --out /tmp/kirin-build/libllama-kirin-npu.so
```

### 步骤 2（`ho-ollama` + `ho-llama.cpp`）：编译运行时与 `llama.cpp` CLI
```bash
cd /path/to/ho-ollama
export HARMONY_NATIVE_SDK=/path/to/command-line-tools/sdk/default/openharmony/native
export PICO_GO=/path/to/go1.26/bin/go
export CGO_CFLAGS="-O2 -march=armv8.6-a+bf16"
export CGO_CXXFLAGS="-O2 -march=armv8.6-a+bf16"
RUN_DIR="$PWD/build/manual-kirin-npu"

python3 harmonyos/tools/build_runtime.py \
  --arch arm64 --experimental-arm64-go --tls --router \
  --llama-port /path/to/ho-llama.cpp \
  --runner-objects /path/to/ho-llama.cpp \
  --sdk "$HARMONY_NATIVE_SDK" \
  --go "$PICO_GO" \
  --kirin-npu-plugin /tmp/kirin-build/libllama-kirin-npu.so \
  --cache "$RUN_DIR/cache" \
  --out "$RUN_DIR/runtime"
```

### 步骤 3（`ho-ollama`）：编译桌面前端与 `ollama-app`
```bash
PREPARED_OLLAMA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["ollama"])' \
  "$RUN_DIR/runtime/source-selection.json")

python3 harmonyos/tools/build_official_app.py \
  --experimental-arm64 \
  --source "$PREPARED_OLLAMA" \
  --runtime-payload "$RUN_DIR/runtime/payload" \
  --out "$RUN_DIR/app-runtime"
```

### 步骤 4（`ho-ollama`）：编译 ARM64 原生 HAP 壳
```bash
python3 harmonyos/tools/build_hap.py \
  --arch arm64 --mode debug \
  --tools-dir /path/to/command-line-tools/bin \
  --java-home /path/to/jdk17 \
  --sdk-root /path/to/command-line-tools/sdk \
  --out "$RUN_DIR/hap-build"
# 如本地签名 Profile 绑定 com.hkrc.deviceprobe，请额外加：--bundle-name com.hkrc.deviceprobe
```

### 步骤 5（`ho-ollama`）：打包 `ollama.hnp` 与完整未签名 `ollama.hap`
```bash
python3 harmonyos/tools/package_full_hap.py \
  --experimental-arm64 \
  --native "$RUN_DIR/hap-build/entry-default-unsigned.hap" \
  --build-record "$RUN_DIR/hap-build/identity.json" \
  --runtime "$RUN_DIR/app-runtime" \
  --sdk /path/to/command-line-tools/sdk/default/openharmony \
  --java /path/to/jdk17/bin/java \
  --out "$RUN_DIR/packaged"
# 如步骤 4 使用了 com.hkrc.deviceprobe，请额外加：--diagnostic-bundle
```

---

## 5. 签名与真机安装

1. 在**独立隔离的 DevEco Studio 签名工程目录**（不在仓库源码内）中配置好个人调试或正式发布签名（`signingConfigs`）。
2. 将打包好的 `ollama.hap` 通过哈希校验钩子挂载到官方 `SignHap` 任务：
   ```bash
   python3 harmonyos/tools/stage_packaged_hap_signing.py \
     --app /path/to/isolated-signed-hap-project \
     --hap "$RUN_DIR/packaged/ollama.hap"
   ```
3. 在该隔离工程中执行 `hvigorw --no-daemon --mode module -p module=entry -p product=default -p buildMode=debug assembleHap`（Windows 侧 DevEco Studio 亦可用对应 `hvigorw.js`），即生成签名包 `entry/build/default/outputs/default/entry-default-signed.hap`。
4. 真机安装：
   ```bash
   hdc install -r /path/to/entry-default-signed.hap
   ```

---

## 6. Release 发布与二进制制品管理

所有 `.omc` / `.so` / `.hnp` / `.hap` 编译产物不入 Git，统一通过 GitHub Releases 分发与归档；完整三仓发版流程、Tag 约定、`gh release create` 命令与发布门禁见：[RELEASE_PROCESS.md](RELEASE_PROCESS.md)。
