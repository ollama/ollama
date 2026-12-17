# 在鸿蒙 PC 上使用 Qwen4 35B A3B

本预览支持麒麟 X90、32 GB 内存的鸿蒙 PC。使用前请预留至少 36 GB
可用磁盘空间，另为应用、系统和其他模型留出余量。长上下文需要更多可用内存。
本机运行文本对话，无需另起推理服务器。

## 在鸿蒙 PC 上双击安装

适用于支持[华为本地安装](https://developer.huawei.com/consumer/cn/doc/doccenter-getting-started/local-app-install)
的鸿蒙 PC。已在系统 7.0.0.136 的麒麟 X90 真机测试。

1. 在 [GitHub Releases](https://github.com/hkrc-agents/ho-ollama/releases) 中选择
   **X90 本地安装版**。下载 `Ollama-X90.app.zip` 和同页的 `SHA256SUMS.txt`。
2. 在鸿蒙电脑上解压，核对文件校验值，双击 `Ollama-X90.app`，确认系统安装提示。
   安装包已使用 Developer ID 签名，使用者无需自行签名。
3. 打开 Ollama，展开左上角侧栏，进入 **Models**，按下方步骤下载 35B。

此版本仅包含 Qwen4 35B 的本地文本推理服务，使用应用私有目录。如果需要其他模型、
命令行程序或自选存储目录，请使用 HDC 版本。两版的包名相同，签名不同。
已经使用其中一版的电脑请沿用同一分发渠道升级。跨渠道覆盖可能失败，直接卸载会丢失
模型和会话，请先备份。

## 通过 USB 安装 HDC 调试预览版

### 已有适用于目标设备的签名包

从 [HDC 预览版](https://github.com/hkrc-agents/ho-ollama/releases/tag/hdc-v0.2.0-harmonyos-arm64.1)
查看支持范围。已获得签名版 `Ollama-X90.hap` 时，核对同页 SHA-256，连接 USB 调试设备后执行

```sh
hdc install -r Ollama-X90.hap
```

安装成功后直接进入[下载模型](#在鸿蒙-pc-上下载模型)。不同来源的签名可能不兼容。
普通华为调试签名需要覆盖目标设备。OpenHarmony 集成测试包仅适用于接受该签名的开发设备。
请勿关闭系统验签或将测试签名用于正式分发。

### 需要为自己的设备签名时

1. 从 [Qwen4 HDC 预览版](https://github.com/hkrc-agents/ho-ollama/releases/tag/hdc-v0.2.0-harmonyos-arm64.1)
   下载 **Ollama-X90-HDC.zip**，用同页的 `SHA256SUMS.txt` 核对文件并解压。
   工程内已包含完整的未签名 HAP，无需额外下载 HNP、算子或模型。
2. 在开发电脑上用 DevEco Studio 26.0.1 Release 打开 `OllamaDebug`，
   通过 USB 连接目标鸿蒙 PC 并确认调试授权。进入 **File → Project Structure →
   Project → Signing Configs**，登录有权签名 `com.pico.ollama` 的开发者账号，
   选择自动生成签名并应用 `default` 调试配置。调试签名需要覆盖当前设备。
3. 选择 `entry` 和目标设备并运行 Debug。也可以构建已签名的 HAP 后，在工程根目录执行
   `hdc install -r entry/build/default/outputs/default/entry-default-signed.hap`。
   工程通过仓库的 SignHap 钩子校验并签发内置的完整 HAP。请保管好本地签名文件。

升级时请沿用原来的应用包名和签名，直接覆盖安装。已下载到应用内的完整模型可继续使用。
如果系统提示签名不兼容，请先核对签名和数据备份，避免卸载后丢失模型或对话记录。

如果出现安装错误 9568407，请先排查其他演示应用是否已占用 `ollama` 等公共命令。
确认冲突应用及数据备份后再处理，避免手动删除系统目录中的链接。

## 在鸿蒙 PC 上下载模型

1. 打开 Ollama，进入 **Models**，在 **Qwen4 35B A3B** 卡片点击 **Download**。
   HDC 版也可以在模型输入框填写 `qwen4:35b`。安装包不包含模型权重。
2. 下载期间请保留 Models 页面，等待两片 GGUF 全部下载并通过 SHA-256 校验。
   如果切换页面或网络中断导致下载暂停，请回到 Models 页面点 **Resume download**。
   客户端会检查已下载的部分并从断点继续。
3. 若这是首次下载的本地模型，客户端将自动选中 **qwen4:35b**。
   否则请在新对话的模型选择框手动选中它，发送“你好”。
4. 模型尚未载入内存时，发送消息会弹出选择窗口。可选「加载模型，闲置5分钟后卸载」
   或「加载模型，关闭程序后卸载」。加载时显示转圈，完成后自动发送原消息及附件。
   选择「取消」会保留草稿。模型已经载入时直接发送。
   首次加载需要准备运行时权重，可能耗时几十秒。

关闭窗口可能只会隐藏应用。需要释放常驻模型时可在托盘退出 Ollama，或在 Models 页点
**Unload**。卸载内存中的模型不会删除已下载的权重。切换至其他大模型时也可能自动释放。

## 用本机终端下载和对话

在本地安装版 0.2.19 中，保持 Ollama 在前台，展开 **Settings → Inference service**。
等服务显示 `ready`，将下方第一行改为 **Local API** 显示的地址。默认端口为 11434，
如启动时被占用会改用 12434。每次从托盘退出后再打开，都会重新检查默认端口。

```sh
API=http://127.0.0.1:12434
curl --noproxy '*' -sSN "$API/api/pull" -d '{"model":"qwen4:35b"}'
curl --noproxy '*' -sSN "$API/api/chat" -d '{"model":"qwen4:35b","messages":[{"role":"user","content":"你好"}]}'
```

等下载返回 `success` 后再发送对话。已有完整模型时可跳过下载。重复拉取会重新校验
两片文件，显示 `verifying sha256 digest` 期间网络下载速度可以为零。
命令行会直接加载模型。带独立 CLI 的鸿蒙版可在连接本工程服务端后使用
`ollama pull qwen4:35b` 和 `ollama run qwen4:35b "你好"`。

如果收到 `User agreement has not been accepted`，先在托盘退出 Ollama，再运行
`curl --noproxy '*' -i --max-time 5 http://127.0.0.1:11434/api/version`。
退出后仍有 HTTP 响应，说明另有服务使用该端口。请重新打开 Ollama，以设置中显示的
地址为准。旧的本地安装版可用同签名新版覆盖升级，无需先卸载或清除数据。

## 权重来源

使用 [Unsloth 发布的 ModelScope GGUF](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF)
的 `UD-Q4_K_M` 版本，两片共 35,184,587,040 字节。下载固定在提交
`926874980b8daeb472a04dbf521236a97e0f2327`。两片文件与
[Unsloth 的 Hugging Face 发布](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
提交 `3260a77d6f04ad2a5b227b1915b6a1d148140fad` 的同名文件一致。
这是 Unsloth 量化的 GGUF，Qwen 发布的 FP8 使用另一种格式。

| 文件 | SHA-256 |
| --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

## 使用范围

- 默认使用 32,768 个输入词元的文本引擎。显式请求更大的 `num_ctx`
  会切换到长上下文引擎，输入上限 262,144 个词元。切换引擎需要重新加载模型。
- 支持普通文本、纯文本文件内容、流式输出、多轮历史以及思维链推理强度控制
  （`off`、`low`、`high`、`xhigh`，默认 `off`）。暂不支持图像、工具调用、
  嵌入和结构化输出。
- 使用固定的贪心解码和内置多词元预测。采样温度等随机采样选项不会改变此路径。
  默认输出上限为 4,096 个词元，可通过请求的 `num_predict` 指定上限。
- 同一时刻运行一个 35B 会话。其他模型与它切换时会释放旧模型的内存。
  如果启动失败，请检查设备型号、可用内存和下载状态，关闭占用较多内存的应用后再试。

## 构建

本地安装版的构建与验收请看 [ArkTS 子进程构建说明](../harmonyos/ark/README.md)。
下方为 HDC 版构建步骤。按[整包构建说明](BUILD_KIRIN_NPU_HAP.md)准备 ARM64 release 构建。
在原有 `--kirin-npu-plugin` 参数外，给
`harmonyos/tools/build_kirin_npu_hap.sh` 传入
`--qwen4-x90-dir "$VERIFIED_WORKERS"`。目录中应有配套的
`ollama-qwen4-x90`、`ollama-qwen4-x90-long` 和 `qwen4-x90.json`。
先使用受信任的发布校验和核验三个文件。打包程序会再次检查两份可执行文件的
SHA-256、目标架构、协议版本和上下文上限。缺少任一部分时拒绝打包。
省略该参数可构建原有的基础版本。

本地安装用的签名包需要 API 26.0.1 或更高版本的华为工具链和 Developer ID
Release 证书。按[发布规范](RELEASE_PROCESS.md)完成签发和真机验收。
模型权重、签名材料和私有算子源文件均不得加入此仓库或公开附件。
