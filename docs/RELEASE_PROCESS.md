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

## 2.5 滚动内测发布（`latest-preview` Pre-release，每次覆盖）

在正式发版前，推荐使用固定的滚动 Pre-release 标签 **`latest-preview`** 进行每日/每次构建覆盖，避免在验证期产生大量废旧正式版本号：

- **定位与策略**：
  - `latest-preview` 始终标记为 **Pre-release**（不会抢占正式版 Latest 位置），每次更新会强制移动同名 Tag 到目标 Commit 并覆盖全部附件。
  - **正式版本号**（`vX.Y.Z-kirin-x90` / `vX.Y.Z-harmonyos-arm64`）一旦公开发布后遵循**只增不改**原则（修复问题请递增版本号，或在发布前先用 Draft 草稿核对无误后再 Publish）。
- **一键本地安装 `.app` 签发脚本（API 26.0.1 `installer` 模式）**：
  鸿蒙 PC 本地侧载安装（[官方指导](https://developer.huawei.com/consumer/cn/doc/doccenter-getting-started/local-app-install)）要求使用 **API 26.0.1+** 工具链（`app_packing_tool.jar --mode installer` 生成 `manifest.json` + `Contents/<bundleName>/entry-default.hap` 结构，`hap-sign-tool.jar` 开启 `-signCode 1 -permSign 1`），并用 **Developer ID Release** 证书签发。仓库内置了 [sign_local_installer.py](../harmonyos/tools/sign_local_installer.py)（密码通过环境变量 `HO_SIGN_PWD` 传入，证书保存在代码仓外）：
  ```bash
  CLT=/path/to/command-line-tools-26.0.1.450
  HO_SIGN_PWD='<keystore-password>' python3 harmonyos/tools/sign_local_installer.py \
    --hap /tmp/release-ho-ollama/packaged/ollama.hap \
    --sdk-toolchains "$CLT/sdk/default/openharmony/toolchains/lib" \
    --java "$CLT/tool/jre/bin/java" \
    --keystore /path/outside-repo/signing/ho-ollama/ho-ollama.p12 \
    --key-alias ho-ollama \
    --cert /path/outside-repo/signing/ho-ollama/ho-ollama-developer-id.cer \
    --profile /path/outside-repo/signing/ho-ollama/ho-ollama-developer-id-profileRelease.p7b \
    --out-dir /tmp/release-signed \
    --prefix ollama-harmonyos-arm64
  ```
  *注：GitHub Releases 服务端禁止直接上传 `.app` 后缀（返回 HTTP 422），上传到 GitHub Releases 时以无损 `ZIP_STORED` 封装为 `.app.zip`；用户下载解压即得原始 `.app`。*

- **一键覆盖脚本（零外部依赖，无需安装 `gh` CLI）**：
  仓库内置了 [publish_preview_release.py](../harmonyos/tools/publish_preview_release.py)，自动读取 `GITHUB_TOKEN`/`GH_TOKEN` 或本地 `git credential` 完成强推 Tag + 更新 Pre-release + 清理旧附件 + 上传新附件：
  ```bash
  # 示例：覆盖发布 ho-llama-models 的 latest-preview 插件包
  python3 harmonyos/tools/publish_preview_release.py \
    --repo hkrc-agents/ho-llama-models \
    --repo-dir /path/to/ho-llama-models \
    --tag latest-preview \
    --target main \
    --title "Kirin X90 NPU Plugin (latest-preview)" \
    --notes-file /tmp/release-preview-kirin-npu/RELEASE_NOTES.md \
    --asset /tmp/release-preview-kirin-npu/libllama-kirin-npu.so \
    --asset /tmp/release-preview-kirin-npu/omc_manifest.json \
    --asset /tmp/release-preview-kirin-npu/SHA256SUMS.txt \
    --prune-unlisted
  ```
- **等价的 `gh` CLI 覆盖命令**：
  ```bash
  git tag -fa latest-preview -m "latest-preview update"
  git push origin refs/tags/latest-preview --force
  gh release upload latest-preview \
    libllama-kirin-npu.so omc_manifest.json SHA256SUMS.txt \
    --clobber
  ```
- **消费侧下载 `latest-preview` 插件（无需 CANN SDK）**：
  ```bash
  mkdir -p /tmp/plugin-preview && cd /tmp/plugin-preview
  curl -fLO https://github.com/hkrc-agents/ho-llama-models/releases/download/latest-preview/libllama-kirin-npu.so
  curl -fLO https://github.com/hkrc-agents/ho-llama-models/releases/download/latest-preview/omc_manifest.json
  curl -fLO https://github.com/hkrc-agents/ho-llama-models/releases/download/latest-preview/SHA256SUMS.txt
  sha256sum -c SHA256SUMS.txt
  ```

---

## 3. 标准正式发布操作步骤（基于 `gh` CLI）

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
