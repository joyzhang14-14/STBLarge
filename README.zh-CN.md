<!-- README.md 是这一页的英文版: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD 串流推理引擎，消除等盘时间，把机器性能拉到极限。</b></p>

<p align="center"><sub><a href="README.md">English</a>&ensp;·&ensp;<b>简体中文</b></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.zh-CN.png">
    <img src=".github/assets/speed.zh-CN.png" alt="三个模型在一台 DGX Spark 上每个样本的速度与平均" width="880">
  </picture>
</p>

## 用法

需要一台 NVIDIA DGX Spark（CUDA 13）和 Python 3.12 或更高版本。

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**（下载 510 GB）

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)**（下载 441 GB；转换只做一次，约 4 分钟，盘上要有约 335 GB 空闲）

```bash
stblarge convert tencent/Hy4-flash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**（下载 328 GB；转换只做一次，约 32 分钟，盘上要有约 625 GB 空闲）

```bash
stblarge convert zai-org/GLM-5.3-Flash
stblarge run zai-org/GLM-5.3-Flash
```

`stblarge run 模型` 进入对话，`stblarge serve 模型` 提供 OpenAI 与 Anthropic 接口。

<details>
<summary>细节与全部参数</summary>

模型用 Hugging Face 仓库名或本地目录来指定。Hy4-flash 和 GLM-5.3-Flash 要先用 `stblarge convert` 做一次副本（模型还没下载时它会先下载），之后用 `stblarge run`。DeepSeek-V4.1-Flash-1017 不需要做副本。

Hy4-flash：做副本约 4 分钟，占 234 GB；转换时盘上要有约 335 GB 空闲。

GLM-5.3-Flash：做副本约 32 分钟，做完占 266 GB；转换时盘上要有约 625 GB 空闲，其中 257 GB 是中间副本，做完可以删掉，`stblarge convert` 结束时会列出它的路径。

副本放在模型文件旁边：用仓库名时在 Hugging Face 缓存里它的快照旁边（换一个版本要另做一份），用本地目录时在该目录旁边。`stblarge convert` 可以重复运行：已经做好的副本会跳过；中途停下后再跑，大的副本接着做，几 GB 的小副本重做。`stblarge run` 和 `stblarge serve` 启动时如果缺副本，会提示缺哪一份、该运行哪条命令；不做副本也能运行，只是更慢。

### `stblarge run`

- `-p, --prompt TEXT`: 只问这一句，打印回答后退出。不写就进入对话（`/quit` 或 Ctrl+D 结束）。
- `-n, --max-tokens N`: 每次回答最多生成多少 token（默认 4096）。
- `--system TEXT`: 系统提示词。
- `--think`: 思考模式，推理过程也会打印。
- `--ctx N`: 上下文长度，单位 token（默认 32768）。
- `--reserve GIB`: 给别的程序留多少内存（默认 0，最快）。回答不变。
- `--revision REV`: Hugging Face 仓库的版本。
- `--state-dir DIR`: 引擎存放本机测量结果的目录（默认 `~/.cache/stblarge`）。

### `stblarge serve`

`stblarge serve 模型` 支持 OpenAI 接口（`/v1/chat/completions`、`/v1/completions`）和 Anthropic 接口（`/v1/messages`），支持流式输出和工具调用。另有 `/v1/models`、`/health`、`/metrics`。一次处理一个请求。解码是贪心的，请求里的 `temperature` 和 `top_p` 会被接受，但不起作用。模型载入完成前返回 503。

- `--host ADDR`: 监听地址（默认 127.0.0.1；0.0.0.0 表示所有网卡）。
- `--port N`: 端口（默认 8008）。
- `--api-key KEY`: 除 `/health` 外的接口都要带这个密钥。
- `--ctx N`: 上下文长度，单位 token（默认 65536）。
- `--reserve GIB`: 给别的程序留多少内存（服务默认一共留出 15 GiB）。
- `--headroom GIB`: 定专家缓存大小时留出的空闲内存，替代引擎自己的留白（`--reserve` 在它之上再加）。
- `--served-model-name NAME`: `/v1/models` 和响应里显示的模型名。
- `--cache-max-gib GIB`: 专家缓存的上限。
- `--session-budget-gib GIB`: 保存会话用的内存（默认 2）。
- `--max-prefixes N`, `--prefix-min N`: 保留多少个系统提示词前缀（默认 8），以及值得保留的最短长度，单位 token（默认 64）。
- `--no-warm`: 启动时不读回上次运行的专家缓存。
- `--revision REV`、`--state-dir DIR`: 同上。

</details>

## 为什么要转换？

- 不是量化。转换后的文件解码出来与官方权重逐位相同。
- 文件更小，从 SSD 读得更少，内存里能放更多专家。
- 只做一次。DeepSeek-V4.1-Flash-1017 不需要转换。

## 限制

- 只支持贪心解码，`temperature` 等采样参数不起作用。
- 一次只服务一个请求，多个请求不合批、不并发。
- 目前只有上面三个模型，只在 DGX Spark 上。

## 单台 DGX Spark 之外

由于经费有限，引擎目前只在一台 NVIDIA DGX Spark 上开发和测试过。我很乐意和有其他机器的人合作，把这套方法用到别的机器上。

## 许可证

STBLarge 以 [GNU Affero 通用公共许可证第 3 版](LICENSE)（AGPL-3.0）发布。欢迎商业合作。

## 联系

邮箱：joyzhang144@gmail.com<br>
Discord：`joyzhang14`
