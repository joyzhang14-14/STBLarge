# 2. Expert worker: a second machine computes part of each layer's routed experts

## What it is

The **head** runs the whole model as before. A **worker** on a second machine holds a fixed set of the routed experts in
its expert cache and computes them when asked. In each MoE layer the head:

1. routes as usual;
2. sends the worker the layer's quantized expert input (`moe_xq`, `n` rows of `xw` floats) and the list of
   (position, rank, expert, routing weight) pairs that fall on the worker's experts;
3. computes its own cached experts, and reads and computes its missing ones, as usual and at the same time;
4. receives one output row a pair and copies each into the row of `moe_eo` its own kernels would have written;
5. runs the unchanged sum (`moe_sum`).

All sequence state (KV, Engram history, the draft head, rollback, sessions, prefill) stays on the head. The worker is
stateless between calls: it keeps nothing but its expert cache.

## Why this shape

- `moe()` already writes pair (position j, rank i) to the fixed row `moe_eo[j][i]` and adds the rows in a fixed order, so
  where a row was computed does not reach the sum. `STBL_WAVE` already copies rows computed on another stream into
  `moe_eo`; the worker's rows arrive the same way.
- Each pair is computed by the same `ExpertOp` kernels (`gemv`, `act` / `act2`, `mid_quant`, `gemv`) with an expert's
  pairs as the columns of one launch, which the engine documents as computing each column as a one-position call would.
  The worker's loop (`cl_compute`) is `wave_launch`'s body with the request's pairs.
- It doubles the memory that holds experts and lets two GPUs work on a layer's experts at once. A layer split (each
  machine running half the layers) would give the first without the second, and needs the sequence state on both.

## Result

`scripts/bench_suite.py`, context 262,144, `STBL_CACHE_RESERVE_GIB=8`, cold start a sample, every mechanism on; the worker
holds 5,280 experts (92.4 GiB, chosen by id: see document 4 for the usage-based choice), the head's cache 5,394 slots.

| Sample | One machine | Two machines | Change | Misses a token, one / two |
|---|---|---|---|---|
| c-hashtable | 28.30 | 41.01 | +45% | 10.37 / 4.19 |
| py-lru | 23.94 | 36.19 | +51% | 11.35 / 4.30 |
| bfcl-simple_python_0 | 21.12 | 27.79 | +32% | 15.26 / 9.81 |
| bfcl-parallel_0 | 19.78 | 27.65 | +40% | 17.07 / 9.49 |
| bfcl-multiple_0 | 19.56 | 25.87 | +32% | 16.91 / 10.30 |
| tau-airline-113 | 19.46 | 28.30 | +45% | 12.79 / 5.54 |
| chat | 19.38 | 23.55 | +22% | 6.53 / 3.27 |
| lbv2-66fcf2f2 | 18.45 | 24.93 | +35% | 10.97 / 5.60 |
| lbv2-66f39aa7 | 17.69 | 22.82 | +29% | 10.63 / 5.70 |
| lbw-en-98 | 17.15 | 23.13 | +35% | 8.19 / 2.47 |
| lbw-zh-95 | 17.15 | 21.20 | +24% | 6.28 / 2.01 |
| zh-essay | 17.00 | 20.90 | +23% | 7.39 / 3.79 |
| en-story | 16.52 | 20.54 | +24% | 7.16 / 2.78 |
| **Mean** | **19.65** | **26.45** | **+35%** | |

- **Exactness:** the generated tokens of the two-machine run equal the one-machine run's on all 13 samples (20,496
  tokens). This is a token comparison; logits were not compared bit for bit.
- **Prefill is unchanged** by the worker: 62.8 s on both for 15,834 tokens, 91.5 against 90.9 s for 22,435.
- A second run of the two-machine column on the same build repeated every sample within about 0.5%.

Where a call's time goes (c-hashtable / en-story): 13.3 / 3.8 pairs a call; worker 758 / 288 us a call, of which 709 /
262 us is its GPU (about 55 to 70 us a pair: an 18 MiB expert read at memory speed), 19 / 11 us queuing kernels and 30 /
15 us sending. On the head, the stream has nothing to run between its own experts and the worker's rows for 47 / 40 us a
call. So with about 40% of the expert uses on the worker the two GPUs finish a layer's experts at nearly the same time.

## Protocol

One RC queue pair through `librdmacm`, SEND / RECV, completions polled without sleeping, strictly request then reply
(one posted receive on each side is always enough). Messages are a 32-byte header (`ClMsg`: magic `STCL`, kind, sequence
number, layer, positions, pairs, expert width, one auxiliary word) and a payload:

| Kind | Direction | Payload |
|---|---|---|
| `kClHello` | head to worker | none; the header carries layers, experts, top-k, expert width |
| `kClInfo` | worker to head | a bitmap, one bit a routed expert (layer * experts + e): the worker's experts |
| `kClReq` | head to worker | `moe_xq` [n][xw] floats, then the pairs (`ClPair`: position, rank, expert, weight; 12 bytes) |
| `kClRep` | worker to head | one row [xw] floats a pair, in the request's order |
| `kClErr` | worker to head | none; the auxiliary word is a code (1 bad shape, 2 not an MoE layer, 3 bad pair, 4 an expert the worker does not hold, 5 more than 8 pairs of one expert, 8 a CUDA error) |
| `kClBye` | head to worker | none |

The message buffers are pinned host memory (`cudaMallocHost`) registered with the NIC, so the GPU copies to and from the
same memory the NIC sends and receives; DGX Spark has no GPUDirect RDMA and needs none for this. The buffer size is the
larger of a full request and a full reply (964 KiB for DeepSeek-V4.1-Flash).

A worker serves one head at a time and waits for the next when a head says goodbye or its link drops.

## Changes, by file

| File | Change |
|---|---|
| `stbl/core/cluster.h` (new) | `ClMsg`, `ClPair`, `Cluster` (the link, the call in flight, counters), `cl_owns(m, layer, e)` |
| `stbl/core/cluster.cu` (new) | transport (`cl_buffers`, `cl_post_recv`, `cl_poll`, `cl_send`, `cl_recv`); head: `cl_connect`, `cl_stage`, `cl_pump`, `cl_finish`, `cl_close`; worker: `cl_compute`, `cl_serve` |
| `stbl/core/moe_sched.cu`, `moe()` | the worker's experts skip `expert()` (no slot, no read); the request is staged right after the expert input is queued; `run_experts` leaves the worker's experts out; the stall-time guess, `spec_launch` and `wave_launch` get `absent = missing or remote` so the partial sum leaves the worker's rows out; the read-wait loops call `cl_pump`; `cl_finish` runs before `moe_sum` |
| `stbl/core/expert_store.cu`, `resident()` | true for the worker's experts, so prediction and prefetch never read them into the head's cache |
| `stbl/core/engine.h` | `stbl_model::cl` |
| `stbl/core/engine_api.cu`, `stbl/stbl.h` | `STBL_CLUSTER_WORKER=ADDR:PORT` at `stbl_open` makes a head; `stbl_cluster_serve(m, addr, port)`; `stbl_close` says goodbye and prints the call statistics |
| `stbl/model.cu` | includes; `<rdma/rdma_cma.h>`, `<rdma/rdma_verbs.h>` |
| `stbl/core/optlib_rdma.h`, `stbl/core/optlib_rdma.cu` (new) | `librdmacm` / `libibverbs` as optional libraries (see Limits). The Makefile is unchanged |

### Ordering details that matter

- **The request waits for the GPU.** `cl_stage` queues a device-to-host copy of `moe_xq` into the send buffer and records
  an event; `cl_pump` sends once the event has passed (polled in the read-wait loops, or waited for in `cl_finish`).
- **The reply buffer is safe to reuse.** The rows are copied to `moe_eo` with `cudaMemcpyAsync` from the receive buffer.
  The next request is sent only after the next layer's `route_ev` has come back, which is behind those copies on the
  stream, so the buffer is not overwritten while a copy is pending.
- **Waiting for the GPU on the worker is polled** (`cudaEventQuery`), not `cudaStreamSynchronize`.

## Limits

- **DeepSeek-V4.1-Flash only was run.** `cl_compute` handles the two- and three-matrix expert forms and both weight
  placements as `wave_launch` does, but not Hy4-flash's f12 blocks (`ExpertOp::f12`), and nothing but DeepSeek was tested.
- **Prefill does not use the worker.** `prefill_pass.cu` has its own expert loop; the head reads the worker's experts from
  its drive during a prefill, like any uncached expert. For a 15,834-token prompt the routed experts are 19% of the
  prefill's time (11.9 of 62.7 s), so the possible gain for long prompts is small; for prompts of a few hundred tokens,
  which are bound by reads, it would be larger. Not built.
- **The draft head's experts stay on the head** (expert groups past the main layers are never the worker's).
- **No recovery.** If the worker dies the head's next call fails with an error ("no answer from the other machine in
  30 s") and the forward throws.
- **One head, one worker, one request at a time.**
- **The two machines must run the same engine binary** for the outputs to agree; nothing checks it at the handshake
  (the launcher in document 5 compares the libraries' checksums before starting).
- **`librdmacm` and `libibverbs` are optional.** Nothing is linked. If their headers are there at build time the
  two-machine code is compiled in, and the libraries are opened with `dlopen` when a link is first made
  (`STBL_CLUSTER_WORKER`, `stbl_cluster_serve`, `stbl_cluster_netload`); a single machine never touches them. Without the
  headers (or with `-DSTBL_NO_RDMA`) that code is compiled out and those three fail with "this build has no two-machine
  mode". The functions the engine calls are defined inside the library as hidden forwarders (`core/optlib_rdma.cu`), so
  it exports nothing new.

## Running it

Worker (see document 5 for the launcher that does both sides):

```
python scripts/cluster/worker.py MODEL_DIR stbl/libstbl.so WORKER_ADDR 18700
```

Head: any entry point, with `STBL_CLUSTER_WORKER=WORKER_ADDR:18700` in the environment. At load it prints
`stbl: cluster: worker at ... holds N of the M routed experts`, and at close the call statistics.
