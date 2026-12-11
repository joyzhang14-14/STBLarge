# 3. Filling a worker's expert cache over RDMA

## What it is

A worker can take its experts from another machine's drive across the RDMA link, and need not hold the checkpoint itself.

- **`scripts/cluster/expertd.cpp`** (standalone, no CUDA): serves byte ranges of a model directory's files. It runs on the machine
  that has the checkpoint.
- **`stbl_cluster_netload`** (`stbl/core/cluster_load.cu`): the client inside the engine. Each listed expert gets a free
  cache slot and the same pieces `expert_pieces` cuts for the local reader; a pool of connections asks for the pieces and
  lands each with the local reader's own copy (`land_copy`).

## Result

A worker loading 5,960 experts (104.4 GiB, 53,640 pieces of at most 2 MiB):

| Source | Time | Rate |
|---|---|---|
| The worker's own drive (1 TB PCIe 4.0), `stbl_cache_warm` | 21.6 s | 4.83 GiB/s |
| Network, 8 connections, both link functions | 13.3 s | 7.88 GiB/s |
| Network, 16 connections, one link function | 12.9 s | 8.09 GiB/s |
| Network, 16 connections, both link functions | 10.9 s | 9.54 GiB/s |
| Network, 32 connections, both link functions | 9.8 s | 10.67 GiB/s |

With 32 connections the server spends about 2.5 ms a piece reading its drive and 0.6 ms sending; the client waits
5.6 ms a piece and lands it in 0.13 ms. The serving machine's drive (measured by the engine at 11.76 GB/s) is the limit,
not the link (196 Gb/s over both functions).

With the experts coming over the link, the worker's own model directory can be a **skeleton**: every file at its full
size, the routed experts' weights and the Engram embedding tables left as holes. For DeepSeek-V4.1-Flash that is 24.9 GB
on disk instead of 510 GB (`scripts/cluster/make_skeleton.py` builds it in 8 s from a full copy). A worker started from the
skeleton gave token-identical output (910 of 910 on c-hashtable).

## Protocol

One RC queue pair a connection, SEND / RECV. A request (`LdReq`, 96 bytes): magic `STLD`, sequence number, the file's
name (no path component), offset and length of the codes, offset and length of the scales. The answer: a 32-byte header
(`LdRep`: magic, sequence, error code, the two lengths), then the codes' bytes, then the scales'.

The server reads with `O_DIRECT` at 4 KiB alignment into a registered buffer and sends from the offset where the
requested bytes begin, so the data is not copied on the server (the scales, at most 128 KiB for DeepSeek, are read apart
and appended). It refuses a name that contains `/`, a range over 4 MiB of codes or 1 MiB of scales, and a file it cannot
open (codes 1 to 4).

## Three problems found on the way

- **The server napped between requests.** Its completion loop slept 50 us after 20,000 empty polls, which a busy
  connection reached between every two requests: 1.13 GiB/s. Sleeping only after 200,000 empty polls gave 9.5 GiB/s.
- **A departed client left its thread behind.** A connection taken with `rdma_get_request` gets its disconnect as an
  event on its own channel; nothing read it, so the thread polled for ever. The idle path now looks at the channel
  (non-blocking) and leaves on `RDMA_CM_EVENT_DISCONNECTED`.
- **File handles.** `expertd` opens each shard file once when it starts and every connection reads through those
  descriptors; it takes at most 64 connections at a time. The launcher still sets `LimitNOFILE=65536`.

## Changes, by file

| File | Change |
|---|---|
| `scripts/cluster/expertd.cpp` (new) | the server: `expertd MODEL_DIR ADDR:PORT [ADDR:PORT ...]` |
| `stbl/core/cluster_load.cu` (new) | `cl_netload(m, where, keys, n, threads, out)` |
| `stbl/core/engine_api.cu`, `stbl/stbl.h` | `stbl_cluster_netload(m, "ADDR:PORT[,ADDR:PORT...]", keys, n, threads, stats)`; stats: bytes, seconds, pieces |
| `stbl/model.cu` | the include, after `core/io_uring.cu` and `core/expert_store.cu` |

## Limits

- **DeepSeek's piece layout only.** `cl_netload` refuses pieces with resident companion scales (GLM-5.3-Flash), nursery or
  direct-slot pieces, and derived stores (f12, ent) were not considered: "this model's expert pieces are not supported
  yet".
- **No integrity check.** The bytes are trusted as the local reader trusts the drive.
- **No authentication.** `expertd` serves the checkpoint's shard files (the `*.safetensors` files of its directory; a link
  may point only into that directory or, for a Hugging Face snapshot, into its cache's blobs) to anything that can reach
  its address. It refuses an address that means every interface; it is meant for a private point-to-point link.
- **The worker still opens a local directory** (the skeleton) for the model's metadata and its resident weights, which a
  worker never uses (about 8.5 GB loaded for nothing). An open that takes only what a worker needs would remove both.
