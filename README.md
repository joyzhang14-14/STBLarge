<!-- README.zh-CN.md is this page in 简体中文: change them together.
     ARXIV_ID below is filled in (twice) when arXiv has announced the report. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>An advanced SSD-streaming inference engine.</b></p>

<p align="center">STBLarge squeezes the machine dry. While the SSD reads, the GPU thinks ahead.<br>While the GPU computes, the SSD reads ahead. Built to leave nothing idle.</p>

<p align="center">
  <a href="https://arxiv.org/abs/ARXIV_ID"><img src="https://img.shields.io/badge/arXiv-2612.XXXXX-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center"><sub><b>English</b>&ensp;·&ensp;<a href="README.zh-CN.md">简体中文</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.png">
    <img src=".github/assets/speed.png" alt="Speed of each sample and the average, for three models on one DGX Spark" width="880">
  </picture>
</p>

<p align="center"><sub>Models several times larger than the memory.</sub></p>

## Use it

It needs an NVIDIA DGX Spark (CUDA 13) and Python 3.12 or later.

Decoding is greedy. The engine always takes the most likely token, so `temperature` and the other sampling settings cannot be changed.

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

### The three models

A model is named by its Hugging Face repo or by a local directory. Hy4-flash and GLM-5.3-Flash need copies that `stblarge convert` makes once (it downloads the model first if needed); `stblarge run` then uses them. DeepSeek-V4.1-Flash-1017 needs no copies.

**DeepSeek-V4.1-Flash-1017** (510 GB download)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**Hy4-flash** (441 GB download)

```bash
stblarge convert tencent/Hy4-flash
stblarge run tencent/Hy4-flash
```

The copies take about 13 minutes and 234 GB; the conversion needs about 340 GB of free space.

**GLM-5.3-Flash** (328 GB download)

```bash
stblarge convert zai-org/GLM-5.3-Flash
stblarge run zai-org/GLM-5.3-Flash
```

The copies take about 32 minutes and 266 GB. The conversion needs about 630 GB of free space: 257 GB of that is an intermediate copy that can be deleted afterwards, and `stblarge convert` prints its path when it finishes.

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

## Beyond the DGX Spark

Due to limited funding, I have so far developed and tested the engine on only one NVIDIA DGX Spark. If you have other machines, I would be glad to work with you to bring this method to them. Contact: joyzhang144@gmail.com, or `joyzhang14` on Discord.

## License

STBLarge is licensed under the [GNU Affero General Public License v3.0](LICENSE). For commercial partnerships, please contact joyzhang144@gmail.com.
