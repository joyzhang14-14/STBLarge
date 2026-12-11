# 7. Prefill split between the head and the worker

## What it is

A pass of the layer-wise prefill computed by two machines. Per layer:

1. the **head** sends the worker the layer's input of every row and the mixing coefficients, then runs the front half
   (mHC, attention, FFN input, routers, shared FFN) of rows `[0, M)`;
2. the **worker** computes, for rows `[0, M)`, only what later rows need of them (their KV rows, the compressor's rows and
   latents, the index keys: `Recipe::pf_split_ctx`), then the whole front half of rows `[M, n)`, writes the layer's state as
   a pass does, and returns its rows' results;
3. the head routes every row, and each machine computes the routed experts it holds: the head its cached and read ones,
   the worker the experts of its share (document 2) for **every** row of the pass;
4. the head adds the experts' outputs and runs the back half of every row, as before.

It works because, within a layer, a row's front half needs of the other rows only what their own inputs give. The worker
ends each layer with every row's KV, latents and keys, so it mirrors the sequence's state and the later passes of the same
prefill can be split too.

## Result

`scripts/cluster/pfgate.py` (the prefill alone, last position's logits saved), context 262,144, cold start, one sample each:

| Prompt | Mode | One machine | Two machines, split | Logits |
|---|---|---|---|---|
| lbv2-66f39aa7, 15,834 tokens | exact | 62.8 s (252 tok/s) | 42.4 s (374 tok/s) | bitwise equal |
| lbv2-66f39aa7, 15,834 tokens | fast (`STBL_PF_FAST=2`) | 43.1 s (368 tok/s) | 30.4 to 30.9 s (512 to 521 tok/s) | bitwise equal |
| lbv2-66fcf2f2, 22,435 tokens (two passes) | fast | 65.2 s (344 tok/s) | 45.8 s (490 tok/s) | bitwise equal |
| bfcl-multiple_0, 685 tokens | exact | 18.8 s (36 tok/s) | 12.9 s (53 tok/s) | bitwise equal |

"Bitwise equal" compares the split run's logits [vocab] with the one-machine run's in the same mode. In **exact mode the
split keeps the engine's guarantee**: the result is bit for bit the one-machine prefill's. The generated tokens after a
split fast prefill equal those after a one-machine fast prefill (64 of 64 on lbv2-66f39aa7).

Where the 15,834-token fast pass goes (worker's share of rows 0.4, the worker holding 4,666 experts):

- the worker: the head's rows' context 1.0 s, its own 6,362 rows 11.5 s, state and packing 0.3 s, writing them back 1.6 s;
  the routed experts of its share 4.9 to 5.2 s (1.48 to 1.58 million of the pass's 3.8 million pairs), writing them back
  1.1 to 1.2 s;
- the head (with `STBL_PF_TIMING=1`): sparse attention 7.4 s, its routed experts 8.5 s, the rest of its rows' front half
  about 11 s, sum and back half 1.7 s;
- the head read 10,390 experts (195 GB) from its drive in place of 14,656 (275 GB).

The head is the slower side in the second half of a layer (it holds the larger part of the routed experts' pairs and adds
them), and the worker starts each layer only after the layer's input has arrived. A larger share of rows for the worker
made the pass slower (0.5: 32.6 s with the head waiting 6.7 s for the worker's rows; 0.56: 34.0 s, 9.3 s), a smaller one
(0.3) too. The per-layer timeline and what would change it are in [document 9](09-prefill-limits.md).

The whole 13-sample suite with the split prefill, in both modes, is in document 9: in exact mode the generated tokens
equal the one-machine run's on all 13 samples.

## Protocol additions (to document 2's)

| Kind | Direction | Meaning |
|---|---|---|
| `kClPfBegin` | head to worker | a pass: rows, split row, sub-chunk, `STBL_PF_FAST` mode, first position, and the head's receive buffer (address, rkey) |
| `kClPfOk` | worker to head | accepted, with the worker's receive buffer; or an error code (1 no layer-wise prefill, 2 another sub-chunk, 3 bad sizes, 4 a position the worker is not at, 5 a pass already open, 9 an exception) |
| `kClPfLayer` | head to worker | layer il's input has been written to the worker's buffer (flag: F32 or bf16) |
| `kClPfExp` | head to worker | layer il's routed experts of the worker's share: experts and pairs written to its buffer |
| `kClPfDone` | worker to head | the rows (or the pairs' outputs) have been written to the head's buffer |
| `kClPfEnd` | head to worker | the pass is over: rows done (0: abandoned) |

The data moves by RDMA WRITE between pinned buffers registered once a pass size (`cl_bulk_alloc`); the control messages
are SENDs on the same queue pair. Per layer of a 15,834-row pass about 0.65 GB goes to the worker (every row's stream
as bf16; F32, twice that, at the Engram layers, whose gate output is not a bf16 value) and about 0.6 GB comes back
(its rows' FFN input, shared FFN output, stream, router scores, KV rows, latents and keys), then about 0.2 GB out (the
head's rows' FFN input, the pairs) and 0.4 GB back (the pairs' outputs, bf16) for the routed experts.

## Changes, by file

| File | Change |
|---|---|
| `stbl/core/cluster_pf.cu` (new) | bulk buffers and writes; head: `cl_pf_begin`, `cl_pf_export`, `cl_pf_import`, `cl_pf_stash`, `cl_pf_exp_send`, `cl_pf_exp_recv`, `cl_pf_end`; worker: `cl_pf_worker` (begin, layer, experts, end) |
| `stbl/models/deepseek_v41/prefill_cluster.cu` (new) | the recipe's side: `pf_split_export`, `pf_split_load`, `pf_split_input`, `pf_split_ctx`, `pf_split_pack` / `pf_split_unpack` (`ds_pf_split_rows`), `pf_split_xq` |
| `stbl/core/recipe.h` | the eight `pf_split*` virtuals (default: no split) |
| `stbl/core/prefill_pass.cu`, `pf_pass` | the split row from `cl_pf_begin`; export after `pf_layer`; the worker's rows skipped in the sub-chunk loop; import before `pf_write_state`; the worker's experts left out of the reads and sent with `cl_pf_exp_send`, their outputs taken before the sum; `cl_pf_end` |
| `stbl/core/drafter.h`, `dspark.cu` | `Drafter::pf_first_row(n)`: the first row whose layer inputs the draft head reads (DSpark: the last 128), so the head does not rebuild the input of rows the worker computes |
| `stbl/core/cluster.h`, `cluster.cu` | the new kinds and state; the worker's capability bit in `kClInfo`; the worker notices a head that vanished (the disconnect event on the connection's channel) |
| `scripts/cluster/worker.py` | opens with the head's context (`WORKER_CTX`, 262144), keeps the layer-wise prefill, leaves `WORKER_PF_SLOTS` (260) cache slots free for a pass's buffers |

Switches: `STBL_PF_SPLIT` (the worker's share of a pass's rows, default 0.4; 0 off), `STBL_PF_SPLIT_MIN` (the fewest rows
of a pass that is split, default 512).

## Limits

- A pass that continues a sequence (`P0 > 0`) is split only if the worker followed that very sequence: the head keeps the
  position the worker's mirror reached **and** the engine's sequence epoch (`stbl_model::seq_epoch`, raised by `stbl_reset`,
  a state load and a slot switch). The position alone could match another session's; with the epoch a restored session's
  pass runs on the head alone (tested through the server: document 9).

- **A prefill that continues a sequence the worker did not follow runs on the head alone.** The worker mirrors the state
  only through split passes from position 0 (`Cluster::mirror_pos`); after any decoded token, rollback or session load
  the next prefill is not split. So the first prompt of a conversation is split, later turns are not.
- **DeepSeek-V4.1-Flash only**: the other recipes do not implement the `pf_split*` hooks.
- **The two machines must run the same binary, sub-chunk and mode**; the sub-chunk and the mode are checked or sent at
  `kClPfBegin`, the binary is not.
- **Memory**: each side pins two buffers of about 1.3 GB for a 16,384-row pass (and the head a third of 0.4 GB); the
  worker's pass buffers borrow cache slots it keeps free for them, and it is opened at the head's context.
- **No recovery**: a worker that fails in a pass, or at its start, fails that prefill with an error; the server goes on.
- **The worker's timing laps synchronize its stream** at four points a layer (it has nothing else queued).
- A fresh `kClPfBegin` at position 0 resets the worker's sequence (`stbl_reset`).
