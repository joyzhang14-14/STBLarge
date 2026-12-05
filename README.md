<!-- README.zh-CN.md is this page in 简体中文: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD-streaming inference engine that eliminates waiting on the disk and pushes the machine to its limit.</b></p>

<p align="center"><sub><b>English</b>&ensp;·&ensp;<a href="README.zh-CN.md">简体中文</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.png">
    <img src=".github/assets/speed.png" alt="Speed of each sample and the average, for three models on one DGX Spark" width="880">
  </picture>
</p>

## Use it

It needs an NVIDIA DGX Spark (CUDA 13) and Python 3.12 or later.

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (510 GB download)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)** (441 GB download; the one-time conversion takes about 4 minutes and needs about 335 GB of free space)

```bash
stblarge convert tencent/Hy4-flash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (328 GB download; the one-time conversion takes about 32 minutes and needs about 625 GB of free space)

```bash
stblarge convert zai-org/GLM-5.3-Flash
stblarge run zai-org/GLM-5.3-Flash
```

`stblarge run MODEL` opens a chat, and `stblarge serve MODEL` speaks the OpenAI and Anthropic APIs.

<details>
<summary>Details and all options</summary>

A model is named by its Hugging Face repo or by a local directory. Hy4-flash and GLM-5.3-Flash need copies that `stblarge convert` makes once (it downloads the model first if needed); `stblarge run` then uses them. DeepSeek-V4.1-Flash-1017 needs no copies.

Hy4-flash: The copies take about 4 minutes and 234 GB; the conversion needs about 335 GB of free space.

GLM-5.3-Flash: The copies take about 32 minutes and 266 GB. The conversion needs about 625 GB of free space: 257 GB of that is an intermediate copy that can be deleted afterwards, and `stblarge convert` prints its path when it finishes.

The copies are kept beside the model's files: in the Hugging Face cache beside its snapshot when the model is named by its repo (another revision needs its own copies), beside the directory when it is named by a directory. `stblarge convert` can be run again: copies already made are skipped, and after a stop the large copies go on from where they stopped while the small ones (a few GB) are made again. If a copy is missing, `stblarge run` and `stblarge serve` say which one and the command that makes it; the model still runs, more slowly.

### `stblarge run`

- `-p, --prompt TEXT`: one prompt; the answer is printed and the command exits. Without it you get a chat (`/quit` or Ctrl+D ends it).
- `-n, --max-tokens N`: tokens per answer at most (default 4096).
- `--system TEXT`: system prompt.
- `--think`: thinking mode; the reasoning is printed too.
- `--ctx N`: context length in tokens (default 32768).
- `--reserve GIB`: memory left to other programs (default 0, the fastest). The answers stay the same.
- `--revision REV`: revision of the Hugging Face repo.
- `--state-dir DIR`: where the engine keeps its measurements of the machine (default `~/.cache/stblarge`).

### `stblarge serve`

`stblarge serve MODEL` speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`) and the Anthropic API (`/v1/messages`), with streaming and tools. It also answers `/v1/models`, `/health` and `/metrics`. It serves one request at a time. Decoding is greedy, so `temperature` and `top_p` in a request are accepted and have no effect. Until the model is loaded it answers 503.

- `--host ADDR`: address to listen on (default 127.0.0.1; 0.0.0.0 for all interfaces).
- `--port N`: port (default 8008).
- `--api-key KEY`: require this key on every endpoint except `/health`.
- `--ctx N`: context length in tokens (default 65536).
- `--reserve GIB`: memory left to other programs (by default the server leaves 15 GiB free in all).
- `--headroom GIB`: memory left free when the expert cache is sized, in place of the engine's own headroom (`--reserve` adds to it).
- `--served-model-name NAME`: model name in `/v1/models` and in responses.
- `--cache-max-gib GIB`: upper bound of the expert cache.
- `--session-budget-gib GIB`: memory for saved sessions (default 2).
- `--max-prefixes N`, `--prefix-min N`: how many system-prompt prefixes are kept (default 8), and the shortest one worth keeping in tokens (default 64).
- `--no-warm`: do not reload the expert cache of the last run at start.
- `--revision REV`, `--state-dir DIR`: as above.

</details>

## Why convert?

- It is not quantization. The converted files decode to the exact bits of the released weights.
- They are packed smaller, so less is read from the SSD and more experts fit in memory.
- It runs once. DeepSeek-V4.1-Flash-1017 needs no conversion.

## Limits

- Greedy decoding only. `temperature` and the other sampling settings have no effect.
- One request at a time. Requests are not batched or run concurrently.
- Only the three models above, on a DGX Spark.

## Beyond the Single DGX Spark

Due to limited funding, I have so far developed and tested the engine on only one NVIDIA DGX Spark. If you have other machines, I would be glad to work with you to bring this method to them.

## License

STBLarge is licensed under the [GNU Affero General Public License v3.0](LICENSE). I am open to commercial partnerships.

## Contact

Email: joyzhang144@gmail.com<br>
Discord: `joyzhang14`
