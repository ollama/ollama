# Ollama for HarmonyOS PC（三仓库联动）Release 发布与制品管理规范

本文档定义 `ho-llama-models`、`ho-llama.cpp`、`ho-ollama` 三个仓库的 **GitHub Releases 发布流程、制品存储管理规范及发布门禁**。

---

## 1. 核心原则：源码与编译产物严格分离

- **Git 仓库只保留源码、构建脚本与文档**：所有二进制编译产物（`.omc`、`.so`、`.hnp`、`.hap`）均由 `.gitignore` 忽略，**禁止提交到 Git 历史**。
- **二进制产物统一托管在 GitHub Releases**：
  - Release 附件（Assets）存储在 GitHub 独立对象存储与 CDN 中，**不增大 `.git` 仓库体积**，不影响 `git clone`/`git pull`。
  - 单文件上限 2 GB，每个附件绑定到不可变的 Git Tag，拥有固定 HTTPS 下载地址，配合 `SHA256SUMS.txt` 保证完整性。
  - 测试版标记为 **Pre-release**，过时测试版可随时通过 `gh release delete` 清理，不影响 Git 提交记录。

---

## 2. 三仓库发布顺序与制品清单

由于三仓库存在明确的构建依赖，发版遵循 **底层插件 → 引擎打标 → 应用整包** 的顺序：

| 发布顺序 | 仓库与分支 | Tag 命名建议 | Release 附件（Assets） | 使用方 |
|---|---|---|---|---|
| **1** | `ho-llama-models` (`main`) | `vX.Y.Z-kirin-x90`（例：`v0.2.1-kirin-x90`） | `libllama-kirin-npu.so`、`omc_manifest.json`、`SHA256SUMS.txt`（可选：`kirin-x90-omcs.tar.gz`） | `ho-ollama` 构建直接下载 `.so`，**无需安装 CANN SDK** |
| **2** | `ho-llama.cpp` (`harmonyos`) | `harmonyos-vX.Y.Z` | 源码 Tag（可选附独立 ARM64 CLI 压缩包） | 锁定与插件 ABI 匹配的 `libllama` 源码版本 |
| **3** | `ho-ollama` (`harmonyos`) | `vX.Y.Z-harmonyos-arm64` | `ollama-harmonyos-arm64-vX.Y.Z.hap`（签名或未签名明确标注）、`ollama.hnp`、`identity.json`、`SHA256SUMS.txt` | 团队测试与终端鸿蒙 PC 用户直接安装 |

---

## 3. 标准发布操作步骤（基于 `gh` CLI）

### 步骤 1：发布 `ho-llama-models` NPU 插件 Release
在装有 CANN 9.3.0 Mobile SDK 与 HarmonyOS SDK 的编译机上，基于干净 `main` 分支从头编译并发布：

```bash
cd /path/to/ho-llama-models
git checkout main && git pull --ff-only
# 确认工作区干净
git status --short

REL_DIR="/tmp/release-kirin-npu-v0.2.1"
rm -rf "$REL_DIR" && mkdir -p "$REL_DIR"

# 1. 从 AscendC 源码编译 3 个 .omc（产物不入库）
python3 runtime/kirin_npu_plugin/build_omcs.py \
  --cann-sdk /path/to/cann-9.3.0 \
  --out-dir "$REL_DIR/omc" \
  --force

# 2. 编译自包含 libllama-kirin-npu.so
./runtime/kirin_npu_plugin/build_plugin.sh \
  --sdk /path/to/command-line-tools/sdk/default \
  --omc-dir "$REL_DIR/omc" \
  --out "$REL_DIR/libllama-kirin-npu.so"

cp "$REL_DIR/omc/omc_manifest.json" "$REL_DIR/"
(cd "$REL_DIR" && sha256sum libllama-kirin-npu.so omc_manifest.json > SHA256SUMS.txt)

# 3. 打 Tag 并创建 GitHub Release
TAG="v0.2.1-kirin-x90"
git tag -a "$TAG" -m "Kirin X90 NPU plugin $TAG (Qwen3.5-9B Prefill/Decode/LMHead)"
git push origin "$TAG"

gh release create "$TAG" \
  "$REL_DIR/libllama-kirin-npu.so" \
  "$REL_DIR/omc_manifest.json" \
  "$REL_DIR/SHA256SUMS.txt" \
  --title "Kirin X90 NPU Plugin $TAG" \
  --notes "Self-contained ARM64 Kirin X90 fused plugin (ABI v1.1, SKIP_CPU_WEIGHTS, Qwen3.5-9B 32L Prefill/Decode/LMHead)."
```

### 步骤 2：在 `ho-llama.cpp` 打对应版本 Tag
```bash
cd /path/to/ho-llama.cpp
git checkout harmonyos && git pull --ff-only
git tag -a "harmonyos-v0.2.1" -m "HarmonyOS ARM64 runtime matching ho-llama-models v0.2.1-kirin-x90"
git push origin "harmonyos-v0.2.1"
```

### 步骤 3：消费插件 Release 并发布 `ho-ollama` 整包 HAP Release
应用侧构建机（**不需要 CANN SDK**）拉取步骤 1 的插件并校验哈希，执行一键 Release 构建：

```bash
PLUGIN_DIR="/tmp/plugin-v0.2.1"
mkdir -p "$PLUGIN_DIR"
gh release download v0.2.1-kirin-x90 \
  -R hkrc-agents/ho-llama-models \
  -D "$PLUGIN_DIR" \
  -p "libllama-kirin-npu.so" -p "SHA256SUMS.txt"
(cd "$PLUGIN_DIR" && grep libllama-kirin-npu.so SHA256SUMS.txt | sha256sum -c -)

cd /path/to/ho-ollama
git checkout harmonyos && git pull --ff-only

OUT_DIR="/tmp/release-ho-ollama-v0.2.1"
./harmonyos/tools/build_kirin_npu_hap.sh \
  --out "$OUT_DIR" \
  --llama-src /path/to/ho-llama.cpp \
  --kirin-npu-plugin "$PLUGIN_DIR/libllama-kirin-npu.so" \
  --sdk-root /path/to/command-line-tools/sdk \
  --tools-dir /path/to/command-line-tools/bin \
  --go /path/to/go1.26/bin/go \
  --java-home /path/to/jdk17 \
  --mode release
```

使用外部正式证书签名后，生成校验和并发布 Release：
```bash
REL_HAP="$OUT_DIR/release-assets"
mkdir -p "$REL_HAP"
cp /path/to/entry-default-signed.hap "$REL_HAP/ollama-harmonyos-arm64-v0.2.1-signed.hap"
cp "$OUT_DIR/packaged/hnp-packed/ollama.hnp" "$REL_HAP/"
cp "$OUT_DIR/packaged/identity.json" "$REL_HAP/"
(cd "$REL_HAP" && sha256sum * > SHA256SUMS.txt)

TAG="v0.2.1-harmonyos-arm64"
git tag -a "$TAG" -m "Ollama for HarmonyOS PC $TAG"
git push origin "$TAG"

gh release create "$TAG" \
  "$REL_HAP/ollama-harmonyos-arm64-v0.2.1-signed.hap" \
  "$REL_HAP/ollama.hnp" \
  "$REL_HAP/identity.json" \
  "$REL_HAP/SHA256SUMS.txt" \
  --title "Ollama for HarmonyOS PC $TAG" \
  --notes "Built with ho-llama-models v0.2.1-kirin-x90 and ho-llama.cpp harmonyos-v0.2.1."
```
*注：内测/候选版本请在 `gh release create` 时追加 `--prerelease`；确认无误后再取消 Pre-release 标记升级为 Latest。*

---

## 4. 后续 CI/CD 自动化演进（Self-hosted Runner）

由于 CANN 9.3.0 Mobile SDK 与 HarmonyOS SDK 需本地授权安装，后续可通过 GitHub Actions + 团队内网 **Self-hosted Linux Runner** 实现全自动发版：
- 在各仓添加 `.github/workflows/release.yml`，触发条件：`on: push: tags: ['v*']`。
- Runner 监听到 Tag 后自动调用 `build_omcs.py` / `build_plugin.sh` / `build_kirin_npu_hap.sh`、运行单测、生成 `SHA256SUMS.txt`，并通过 `softprops/action-gh-release` 自动上传附件。
- 签名私钥与密码仅存放在隔离签名机/GitHub Secrets，绝不写入仓库或日志。

---

## 5. 发布前门禁检查清单（Release Gate）

- [ ] 三个仓库目标分支工作区干净，所有源码改动已 commit 并 push。
- [ ] 无 `.omc` / `.so` / `.hap` / `.p12` / `.pem` 等二进制或密钥文件混入 Git。
- [ ] 从空输出目录执行 `build_kirin_npu_hap.sh` 全流程通过，且 `identity.json` 校验通过。
- [ ] 正式发布包使用 `--mode release` 构建（禁用调试诊断命令）。
- [ ] 真机（Kirin X90 鸿蒙 PC）完成 `hdc install -r`、`llama-bench`/`llama-cli`/`llama-server`（NPU 与 `-ngl 0` CPU 回退）及 `Ollama` HAP 对话/模型管理/CLI 转发全量验收。
- [ ] 附带 `SHA256SUMS.txt` 并在 Release Notes 中记录关联的三仓库 commit / tag。
