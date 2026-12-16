# 4. Usage recording and a usage-based split

## What it is

- **`STBL_USAGE_FILE=PATH`**: the engine counts, for every main-layer routed expert, the forwards that routed it, and adds
  the counts to PATH when the model closes (`uint64 [layers][experts]`, little-endian; an existing file of the right size
  is added to, so a file accumulates over runs).
- **The worker's share is whatever its cache holds.** At the handshake the worker sends a bitmap of its experts (document
  2), so the launcher is free to choose them.
- **`scripts/cluster/split.py`** turns usage files into two lists: the worker's experts and the head's own, each most used first.

## The rule

Experts are ranked by use. Going down the ranking, an expert goes to the worker while the worker's share of the uses so
far is under `--share` (default 0.45) and it has room; the others stay with the head, whose cache then holds the most used
of them. Worker slots left over take the next experts down the ranking, so the two memories together hold the top of the
ranking.

The share is a balance, not a maximum: the worker computes its pairs while the head computes its own, and the layer waits
for the slower side. At 0.45 the head's stream waits about 100 us a call for the worker's rows (47 us with the by-id
split, where the worker had about 40% of the uses), so a larger share would start to cost time.

## Result

The split was built from the usage of 7 of the 13 samples (c-hashtable, bfcl-simple_python_0, bfcl-multiple_0, chat,
lbv2-66f39aa7, lbw-zh-95, en-story: 1,393,006 expert uses, 14,959 of 15,360 experts used at least once). The worker's
5,300 experts carry 44.3% of those uses, the head's cache can hold experts carrying 52.7%, and 2.98% fall on experts in
neither memory. Same conditions as document 2; tokens/s:

| | One machine | Two, by id | Two, by usage | Two, by usage, head cache warmed |
|---|---|---|---|---|
| Mean of 13 | 19.65 | 26.45 | 27.63 | 28.04 |
| The 7 samples the split was built from | 19.96 | 26.11 | 27.26 | 27.99 |
| The 6 it never saw | 19.29 | 26.85 | 28.07 | 28.10 |

- The usage split is 4.5% faster than the by-id split, on unseen samples as much as on seen ones.
- Tokens identical to the one-machine run on all 13 samples in every column.
- **Warming the head's cache** from the usage list (the head's experts, most used first, until 1,100 slots are left free)
  adds 1.5% on average. It helps short answers (chat 24.36 to 25.71, c-hashtable 43.20 to 46.03) and short prompts
  (prefill of a 30-token prompt from about 3 s to about 1 s), and it made one sample slower: lbw-en-98, a 4,594-token
  answer, went from 23.91 to 21.05 tok/s with 3.20 misses a token in place of 2.03. Not investigated.

## On two DGX Spark

The same comparison on a second pair of machines: two NVIDIA DGX Spark (GB10, 128 GB unified memory, Samsung
MZALC4T0HBL1 4 TB PCIe 5.0 drive each, ConnectX-7 RoCE at 200 Gb/s between them), DeepSeek-V4.1-Flash-1214 with the full
checkpoint on each drive. 7 samples of the suite (`c-hashtable py-lru chat en-story zh-essay bfcl-simple_python_0
bfcl-multiple_0`), `--tokens 1024`, `SUITE_CTX=262144`, page cache dropped on both machines before the run, a fresh worker
for every sample.

Here the split was built from the usage of 4 **other** samples, recorded on one machine (`bfcl-parallel_0 tau-airline-113
lbw-en-98 lbw-zh-95`: 1,240,290 expert uses, 14,517 of 15,360 experts used), so none of the measured samples was seen.
`split.py --worker 4412 --head 4940`, the slot counts the two engines report on these machines: the worker's experts carry
43.7% of the uses, the head's cache can hold experts carrying 52.6%, and 3.70% fall on experts in neither. The head's cache
was warmed with about 3,850 of its experts (`SUITE_WARM`, 1,100 slots left free). Decode tokens/s:

| Sample | One machine | Two, by id | Two, by usage, head cache warmed |
|---|---|---|---|
| c-hashtable | 29.39 | 39.42 | 41.09 |
| py-lru | 25.51 | 34.92 | 36.16 |
| en-story | 15.83 | 17.66 | 21.63 |
| zh-essay | 17.31 | 19.89 | 20.96 |
| chat | 19.19 | 22.65 | 25.34 |
| bfcl-simple_python_0 | 24.67 | 30.05 | 31.53 |
| bfcl-multiple_0 | 24.05 | 35.00 | 39.22 |
| **Mean** | **22.28** | **28.51** | **30.85** |

- Tokens identical to the one-machine run on all 7 samples in every column.
- Two machines by id: +28% over one; by usage with the head warmed: +38% over one, +8% over by id. The largest gain from
  the usage split is on the long English answer (en-story, 17.66 to 21.63).
- The by-id worker took 110 of 384 experts a layer (4,736 cache slots with the default 20 GiB headroom).

## By the id rule, for comparison

Without a key list the worker takes, of each layer, the experts with `(e * 173) % experts < per_layer` (173 is coprime
with 384, 512 and 288). It needs no measurement and gives the worker 38 to 42% of the uses on these samples.

## Changes, by file

| File | Change |
|---|---|
| `stbl/core/engine.h` | `stbl_model::use_cnt`, `use_path` |
| `stbl/core/moe_sched.cu`, `moe()` | one count a routed expert a forward |
| `stbl/core/engine_api.cu` | `STBL_USAGE_FILE` read at `stbl_open`; the file written at `stbl_close` (read, add, write to `.part`, rename) |
| `stbl/core/cluster.h`, `cluster.cu` | the ownership bitmap in `kClInfo`; `cl_owns` reads it |
| `scripts/cluster/split.py`, `scripts/cluster/worker.py` (`WORKER_KEYS`) | new |

## Limits

- **Only the decode path counts.** The layer-wise prefill's routing is not recorded.
- **Counts are per forward, not per pair:** an expert routed by three positions of one forward counts once.
- **One workload.** The usage came from the benchmark's samples; a split built from one kind of traffic was not tested on
  another kind beyond the 7 / 6 division above.
- `split.py` reads the layer and expert counts from the model's `config.json` (`--model`); its slot defaults (5,300 on the worker, 5,390 on the head) are DeepSeek-V4.1-Flash's on two 128 GB machines.
