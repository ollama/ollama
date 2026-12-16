# 在鸿蒙 PC 上使用 Qwen4 35B A3B

本预览支持麒麟 X90、32 GB 内存的鸿蒙 PC。使用前请预留至少 36 GB
可用磁盘空间，另为应用、系统和其他模型留出余量。长上下文需要更多可用内存。
本机运行文本对话，无需另起推理服务器。

## 安装和下载

1. 从 [HarmonyOS 预览版](https://github.com/hkrc-agents/ho-ollama/releases/tag/latest-preview)
   下载 `ollama-harmonyos-arm64-signed.app.zip`。可用同页的 `SHA256SUMS.txt`
   核对下载文件。解压后在鸿蒙 PC 上打开签名的 `.app` 并完成安装。
2. 打开 Ollama，进入 **Models**，在 **Qwen4 35B A3B** 卡片点击 **Download**。
   也可以在模型输入框填写 `qwen4:35b`。安装包不包含模型权重。
3. 下载期间请保留 Models 页面，等待两片 GGUF 全部下载并通过 SHA-256 校验。
   如果切换页面或网络中断导致下载暂停，请回到 Models 页面点 **Resume download**。
   客户端会检查已下载的部分并从断点继续。
4. 在新对话的模型选择框选中 **qwen4:35b**，发送“你好”。首次加载需要在
   本机准备运行时权重，耗时高于模型已就绪时的首字时延。
   之后可直接继续对话。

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
- 支持普通文本、纯文本文件内容、流式输出和多轮历史。暂不支持图像、
  工具调用、嵌入、结构化输出和独立的思考模式。
- 使用固定的贪心解码和内置多词元预测。采样温度等随机采样选项不会改变此路径。
  默认输出上限为 4,096 个词元，可通过请求的 `num_predict` 指定上限。
- 同一时刻运行一个 35B 会话。其他模型与它切换时会释放旧模型的内存。
  如果启动失败，请检查设备型号、可用内存和下载状态，关闭占用较多内存的应用后再试。

## 构建

按[整包构建说明](BUILD_KIRIN_NPU_HAP.md)准备 ARM64 release 构建。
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
