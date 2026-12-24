# experts: the SSD expert stream of DeepSeek-V4.1-Flash-1214 on the M5 Max

The routed experts (40 layers x 384, plus the drafter's 3 x 128; FP4 with UE8M0 scales, 18.8 MB each, 296.0 GB in
all) do not fit in 128 GB. They are read from the internal SSD into a cache of slots in one shared `MTLBuffer`. This
module holds the store the engine calls, the cache under it, a measurement of the SSD, and a simulator that estimates
the decode speed the I/O allows.

| File | What it is |
|---|---|
| `stbl/mac/experts/experts.h`, `store.mm` | The engine's interface (`open`, `lookup` on the GPU, `resolve` / `wait` / `release` on the host, `keys`, `warm`, counters, `hold`) |
| `cache.h`, `cache.mm` | `ExpertCache`: slots, reader threads, pins (leases), eviction, guesses |
| `layout.h`, `layout.cpp` | Which bytes of which shard make each expert, and the slot layout |
| `pack.h`, `pack.cpp`, `pack_main.cpp` | The packed copy: `pack` writes every expert as a slot into `<checkpoint>.mac-experts/`; `PackedSource` reads it |
| `sim.h`, `sim.cpp`, `sim_main.cpp` | Route traces, synthetic routes, the cache policy without I/O, the timing model, `expert_sim` |
| `replay_main.mm` | `cache_replay`: the real cache on the shards or the packed copy, driven by a trace (compared with the simulator) or timing misses (`--latency`) |
| `ssd_bench.mm` | The SSD benchmark |
| `module.mk` | Adds `layout.cpp cache.mm pack.cpp store.mm` to the engine's library |
| `tests/mac/experts/` | `test_layout`, `test_cache` (also built with TSan), `test_sim`, `test_pack`, `test_store` (run twice: packed copy, then `STBL_MAC_EXPERTS_PACK=0` for the shards) |

`make -C stbl/mac/experts test` runs all of them. Build products go to `stbl/build/mac/experts/` (git-ignored).

## 1. The SSD

The Mac's internal SSD is 4 TB on Apple Fabric, and it holds `~/models`. The measurement used `ssd_bench`:

- `pread` of a 100 GiB test file written with `F_NOCACHE`, 4 s per row.
- Reads land in page-aligned slots of one shared `MTLBuffer`, rotating over 64 slots.
- `cached` is the fraction of 4,096 random pages of the file in the buffer cache before each row (from `mincore`). It
  was 0.0% for every row below, so these are SSD numbers, not memory numbers.
- Two other agents' jobs used the disk lightly during the run (about 0.3 GB/s; iostat logged alongside).

### F_NOCACHE pread at 4 KiB-aligned random offsets

`thr` is the number of threads, each with one read in flight.

| Read size | thr | GB/s | p50 ms | p99 ms |
|---|---:|---:|---:|---:|
| expert, 18,800,640 B | 1 | 10.68 | 1.65 | 3.74 |
| | 2 | 12.57 | 2.89 | 6.62 |
| | 4 | 13.58 | 5.50 | 8.90 |
| | 8 | 13.45 | 11.20 | 15.63 |
| | 16 | 13.69 | 22.03 | 30.77 |
| weights of one expert, 17,694,720 B | 1 | 11.35 | 1.50 | 2.06 |
| | 4 | 13.53 | 5.17 | 7.26 |
| | 16 | 13.82 | 20.57 | 23.07 |
| one FP4 tensor, 5,898,240 B | 1 | 9.47 | 0.60 | 0.98 |
| | 4 | 13.73 | 1.71 | 2.32 |
| | 16 | 13.98 | 6.80 | 7.46 |
| scales of one expert, 1,105,920 B | 1 | 4.44 | 0.24 | 0.31 |
| | 4 | 12.22 | 0.35 | 0.61 |
| | 16 | 13.77 | 1.29 | 2.00 |
| one scale tensor, 368,640 B | 1 | 1.86 | 0.15 | 1.25 |
| | 8 | 11.89 | 0.23 | 0.46 |
| | 16 | 12.90 | 0.43 | 0.92 |
| 4 MiB piece | 1 | 8.10 | 0.51 | 0.77 |
| | 2 | 13.14 | 0.62 | 1.14 |
| | 4 | 13.72 | 1.20 | 1.76 |
| | 8 | 13.84 | 2.40 | 3.14 |
| 2 MiB piece | 2 | 12.14 | 0.33 | 0.51 |
| | 4 | 13.54 | 0.61 | 0.98 |
| | 8 | 13.75 | 1.20 | 1.74 |

What the table shows:

- The SSD saturates at **13.7 to 13.9 GB/s** once about 4 reads of 2 MiB or more are in flight.
- Sequential reads (`seq`, with `F_RDAHEAD`) are no faster: 10.8 to 13.6 GB/s.
- One expert read alone takes **1.65 ms**. Split into 4 MiB pieces on 4 readers it would take about 1.37 ms at
  13.7 GB/s, but measured inside the cache a lone miss takes 1.9 to 2.0 ms (section 2, "Miss latency").
- For comparison, the DGX Spark's SSD gives 11.35 GiB/s (12.2 GB/s) to the CUDA engine's pattern (technical report).
  This Mac's is about 12% faster.

### Two findings that shaped the design

1. **Misaligned reads go through the buffer cache, even with F_NOCACHE.** A read skips the buffer cache only when both
   the file offset and the destination are 4 KiB-aligned. Otherwise macOS reads through the buffer cache. That is
   about half the speed (5.0 to 5.7 GB/s from one thread at expert sizes), and it leaves the file's pages cached:
   70% of the 100 GiB test file was resident after a few misaligned runs.

   The experiment (1 GiB regions of a fresh file, 18.8 MB reads, one thread):

   | Offset alignment | Destination alignment | Pages cached after | GB/s |
   |---|---|---:|---:|
   | 4 KiB | 16 KiB | 0% | 11.9 |
   | 4 KiB | 16 KiB + 4096 | 0% | 11.8 |
   | 4 KiB + 4096 | 16 KiB + 4096 | 0% | 11.8 |
   | 4 KiB | 16 KiB + 16376 | 94% | 10.3 |
   | 4 KiB | 16 KiB + 8 | 94% | 9.1 |
   | 4 KiB + 8 | 16 KiB | 94% | 9.0 |

   The checkpoint's expert extents are not 4 KiB-aligned (see section 2), so the cache reads the 4 KiB-aligned range
   around each extent and then moves the bytes down into place.
2. **The first run of the benchmark was wrong.** It showed up to 86 GB/s. The file it had just written was still in the
   buffer cache, and its misaligned and buffered rows filled the cache further. The `cached` column now catches that,
   and the uncached aligned rows run first.

Other measurements:

- A 17.7 MB `memmove` (the move after an aligned read) costs 0.36 ms on one core on a quiet machine. Inside the cache,
  with the machine loaded by other agents, it measured 0.5 to 0.7 ms per expert.
- Writing to the SSD runs at 7.0 to 12.7 GB/s.

## 2. Which bytes make one routed expert

The checkpoint stores `layers.L.ffn.experts.E` (and `mtp.S.ffn.experts.E` for the drafter) as six tensors:

| Tensor | dtype | Shape | Bytes |
|---|---|---|---:|
| `w1.weight` (gate), `w3.weight` (up) | I8: FP4 E2M1 two per byte, low nibble first | [2304, 2560] | 5,898,240 each |
| `w2.weight` (down) | I8 | [5120, 1152] | 5,898,240 |
| `w1.scale`, `w3.scale` | F8_E8M0, one per 32 inputs | [2304, 160] | 368,640 each |
| `w2.scale` | F8_E8M0 | [5120, 72] | 368,640 |
| **One expert** | | | **18,800,640** |

How the shards lay them out:

- Each shard writes all of a layer's scales first, then all of its weights. Each group is in w1, w2, w3 order and
  contiguous per expert. Shards 3 to 42 hold one layer each, and experts are in name order (0, 1, 10, 100, ...).
- So **one expert is two extents of one shard**: 17,694,720 bytes of weights (w1 | w2 | w3) and, elsewhere in the same
  shard, 1,105,920 bytes of scales (s1 | s2 | s3).
- `scan_checkpoint` checks this for every expert. On the full checkpoint (48 shards, all complete), all 15,744 experts
  are two extents; none is split and none is missing.
- The extents start at offsets that are 0 or 8 mod 16. Their offsets mod 4096 are anywhere: for weights the value is
  one per shard (816, 2568, 3928, ...), and for scales it varies between experts.

The upstream CUDA engine does the same for DeepSeek: raw byte ranges of the shards, no converted file
(`models/deepseek_v41/experts.cu` `expert_srcs`, `io_uring.cu`). It reads them with O_DIRECT, rounded to 4 KiB, through
a staging buffer. Its f11 and f12 files are only for BF16 experts of other models.

### Slot layout

The slot stride is 18,825,216 bytes (1,149 pages of 16 KiB):

```
0            w1   5,898,240 B      FP4 [2304][2560]
5,898,240    w2   5,898,240 B      FP4 [5120][1152]
11,796,480   w3   5,898,240 B      FP4 [2304][2560]
17,694,720   (16 KiB gap: room for the aligned read's overhang)
17,711,104   s1   368,640 B        UE8M0 [2304][160]
18,079,744   s2   368,640 B        UE8M0 [5120][72]
18,448,384   s3   368,640 B        UE8M0 [2304][160]
18,817,024   (8 KiB gap)
```

- The fixed offsets are `SlotOffsets::` in `layout.h`. Slot s starts at `s * expert_bytes()` in `pool()`.
- w1 and s1 are 16 KiB-aligned, and every tensor is at least 16-byte aligned.

### The packed copy (built and in use)

The move after each aligned read of the shards cost 0.4 to 0.7 ms per miss, and a miss needed two reads. The packed
copy removes both: every expert stored exactly as a cache slot, read with one aligned `F_NOCACHE` pread straight into
its slot.

**Format** (`pack.h`). `~/models/DeepSeek-V4.1-Flash-1214.mac-experts/group-GG.bin`, one file per group (00..39 =
`layers.G`, 40..42 = `mtp.0..2`):

- `[0, 16384)`: `PackHeader`: magic `STBLMXP1`, version 1, group, expert count, slot size, payload size, the six
  tensors' offsets and sizes in the slot (must equal this build's `SlotOffsets`), the source directory and revision
  (`1589ebaad349c28fa53ee02584ff0b48c1728522`), per expert {offset, size, CRC32C}, and a CRC32C of the header itself.
- `[16384 + e x 18,825,216)`: expert e as a slot: w1 | w2 | w3 | 16 KiB of zeros | s1 | s2 | s3 | zeros. Every expert
  starts 16 KiB-aligned, and its 18,825,216 bytes are a multiple of 4 KiB.
- Main layers are 7.23 GB per file and drafter layers 2.41 GB. In all: 43 files, 296.4 GB (276 GiB).

**How `pack` writes and checks it.**

- Experts are read from the shards with the cache's own path (4 KiB-aligned cover plus move), on 6 threads.
- Each expert is written with `F_NOCACHE` into `group-GG.bin.tmp`, **read back and compared byte for byte** with what
  was read from the shards, and its CRC32C goes into the header.
- The header is written last, then fsync and rename. A file with a valid header is therefore complete; an interrupted
  run leaves only a `.tmp`, which nobody reads.
- The shards' extraction itself is checked against the tensors read by name in `test_layout`, `test_pack` and
  `test_store`.

**The run on the real checkpoint** (December 19, the checkpoint read-only):

- `pack --threads 6 --rev 1589ebaa...` wrote 15,744 experts (40 x 384 + 3 x 128), 296.4 GB, in 59.8 s: 4.95 GB/s
  written while reading the same from the shards and again for the read-back. That is about 15 GB/s of I/O in all;
  iostat averaged 11.8 GB/s at the device, since part of the shards was in the buffer cache.
- 0 read-back mismatches.
- `pack --check --deep` then re-read all 43 files and found every header valid and every expert's CRC32C matching
  (52 s, one thread).
- Other jobs running: the `ref` module's Python (about 450% CPU, 23 GB, reading the shards through its mapping; the
  disk was otherwise near idle, 0.1 to 0.2 GB/s before the run).

**How the store uses it.** `open` looks for `$STBL_MAC_EXPERTS_DIR`, else `<checkpoint>.mac-experts`.

- It checks every group file's header: magic, version, header CRC, slot layout equal to this build's, file size, the
  index, and the expert count per group.
- If all 43 are valid, the store reads only the packed copy: one extent per expert, no move. Otherwise it falls back to
  the shards and says why in `experts::source(x)`. `STBL_MAC_EXPERTS_PACK=0` forces the shards.
- `STBL_MAC_EXPERTS_VERIFY=1` also checks each filled slot's CRC32C (about 1 ms of CPU per miss on a reader thread);
  a mismatch fails the read like an I/O error.
- With the packed copy present the store does not need the expert tensors in the shards, so they can be dropped from
  the checkpoint (below).

**Miss latency, measured with the cache** (`cache_replay --latency 150`, 4 readers, 4 MiB pieces, experts no slot
held, random layers; the `ref` module was running):

| Experts missing at once | Packed copy, p50 (p99) | Shards, p50 (p99) |
|---:|---:|---:|
| 1 | **1.89 ms** (2.38) | 3.12 ms (3.86) |
| 2 | 3.27 ms (4.08) | 4.86 ms (6.65) |
| 3 | 4.35 ms (5.08) | 4.26 ms (5.54) |
| 4 | 5.72 ms (6.73) | 5.70 ms (7.28) |
| 6 | 8.51 ms (9.47) | 8.26 ms (9.77) |
| 12 | 16.8 ms (18.3) | 15.7 ms (19.7) |

- **A layer's lone miss, the common case, drops from 3.1 to 1.9 ms.** From 3 misses on, both run at the SSD's rate,
  about 1.4 ms per expert (13.2 GB/s). Note the shards' larger batches were helped by 25 to 27% of their pages being in
  the buffer cache (another module had them mapped), which the packed copy never is.
- The lone miss is still 0.3 to 0.5 ms above one 18.8 MB read in `ssd_bench` (1.65 ms). Other splits change nothing:
  8 x 2.4 MiB, 6 x 3.25 MiB, 4 x 4.75 MiB and 2 x 9 MiB all gave 1.95 to 2.08 ms. That looks like the SSD's own latency
  for a burst after idle, not the cache.

### Dropping the expert tensors from the checkpoint later (described, not run)

Once the `ref` module no longer needs them, the routed experts can leave the checkpoint and save 296.0 GB. Shards 3 to
42 hold one layer each (7.22 GB of experts, 0.17 to 0.21 GB of everything else); shards 44 to 46 hold `mtp.0..2`
(2.41 GB of experts, 0.17 to 0.30 GB else). The other shards have no routed experts and stay as they are.

The safe procedure:

1. **Check the packed copy first.** Run `pack --check --deep`: all 43 files valid and every CRC matching. Run
   `make -C stbl/mac/experts test` and see `test_store` report `experts from packed ...`.
2. **Write new shards beside the old ones; never edit in place.** For each of shards 3 to 42 and 44 to 46, write
   `model-000NN-of-00048.safetensors` into a new directory (e.g. `DeepSeek-V4.1-Flash-1214.noexperts/`) containing
   every tensor whose name does not match `^(layers|mtp)\.\d+\.ffn\.experts\.\d+\.w[123]\.(weight|scale)$`.
   - Keep `shared_experts`, `ffn.gate.*` and everything else.
   - Copy each kept tensor's bytes unchanged, with its dtype and shape, and the shard's `__metadata__`.
   - Recompute `data_offsets` and the header (8-byte length, JSON, padded with spaces to 8 bytes, as safetensors
     writers do).
   - Hard-link or copy the untouched shards (1, 2, 43, 47, 48), the config, tokenizer and other files.
3. **Fix the index.** Write `model.safetensors.index.json` without the dropped names in its `weight_map`, and set
   `metadata.total_size` to the new sum.
4. **Verify the new directory against the old.** For every kept tensor, its bytes and dtype and shape must be equal
   (hash per tensor). The dropped names must be exactly the 15,744 x 6 = 94,464 routed-expert tensors, each present in
   the packed copy with a matching CRC. core's `st::Model::open` must index the new directory with no missing files.
5. **Run the engine** on the new directory with the packed copy (`STBL_MAC_EXPERTS_DIR` if it is not at
   `<new dir>.mac-experts`), and compare logits with the old checkpoint on the golden prompts.
6. Only then swap the directories (rename), and keep the old one until one more real run has passed.

What depends on it:

- The store no longer needs the experts in the shards once the packed copy is valid, but it does need the packed copy:
  `STBL_MAC_EXPERTS_PACK=0` would then fail at `open` with the reason.
- `ref` (the official implementation) and upstream's CUDA engine need the experts in the shards: drop them only when
  neither will run from this directory again.
- The packed copy's header records the source revision. It does not depend on the shard files' sizes, so rewriting the
  shards does not invalidate it.

## 3. The cache and the store

### Engine interface (`experts.h`, as `docs/mac/engine.md` expects)

| Function | What it does |
|---|---|
| `Store *open(Ctx*, st::Model*, const ModelCfg&, int64_t cache_bytes, std::string &err)` | `cache_bytes >= 0` gives bytes; `< 0` gives a slot count. Clamped to one `MTLBuffer` (see Memory below). Checks that every expert of the 43 groups is in a complete shard. |
| `close`, `slots`, `free_slots`, `expert_bytes(x, group)` (= 18,825,216), `pool(x)` | |
| `lookup(Store*, Step&, int n, const Route&)` | GPU, one thread: `ids` -> `slot` / `hit` through the device slot table `int32 [43][384]`, and `miss = {count, distinct missing ids by position, then rank}`. |
| `int resolve(Store*, int n, const Route&)` | Host. Pins the route's distinct experts, including the hits pass 0 reads. Gives each miss a slot and starts its read. Writes every entry's slot into `r.slot`. Prefetches `r.guess` for group + 1, within the main layers or within the drafter's. Returns how many are still reading, so 0 means no wait. A guess that landed after the GPU's lookup is resolved as present. |
| `bool wait(Store*, int group, uint64_t timeout_ns, std::string&)` | Until the group's reads have landed. The slot table entry is written when the bytes are in place, never before. |
| `release(Store*, int group)` | Drops the group's pins. |
| `stats`, `keys` (most used first), `warm` (free slots only, never evicts), `prefetch_stats` | `prefetch_stats` returns {guesses read, routed and landed, routed and still reading, not routed}. |
| `io_stats(x, &bytes, &wait_s, &blocking)` | Added for `stbl_io_bytes`, `stbl_read_wait`, `stbl_blocking`. |
| `source(x)` | `"packed <dir>"` or `"shards <dir> (<why the packed copy was not used>)"`. |
| `hold(x, on)` | Added for Engram's priority (below). |

The pins work as the engine's step needs them:

- A slot is evicted only when it has landed and is unpinned.
- `resolve(il)` pins layer il's experts. `release(il - 1)` comes after `S(il)`.
- So the slots the GPU's pass 0 and pass 1 read are never reused under it.
- A slot being read (`Reading`) is never chosen for eviction, including while its bytes are being moved into place.

### `ExpertCache` (`cache.h`)

Slots and keys:

- Slots are spread over one or more MTLBuffers. The store uses one.
- The key is `layer * 384 + expert`, with layers 40..42 being the drafter's `mtp.0..2`.
- Slot states are Free, Reading, Ready and Failed. A slot also carries pins, last use, a guess flag and a generation.

Reads:

- Reader threads (4 in the store) pull 4 MiB pieces from two queues: demand first, then guesses.
- Each piece is a 4 KiB-aligned `pread` with `F_NOCACHE` and `F_RDAHEAD 0` into the slot.
- The last piece of a slot does the moves for the misalignment, outside the lock, while the slot is still Reading.
- A piece that is already reading is never cancelled.

Eviction (the CUDA engine's DeepSeek setting, `expert_store.cu` and `evict_scan.cu`):

- Among evictable slots, take the coldest `tail_frac` = 0.5 by last use.
- From those, evict the one with the lowest decayed routing count, where each route adds `exp((position - pos0) / 128)`
  and the counts are renormalised when the exponent passes 600.
- Ties go to the older slot.
- The store advances the position by n at each resolve of group 0. The drafter's groups do not advance it.

Guesses are settled as the CUDA engine settles them:

| Guess state when its layer routes | Routed to | Not routed to |
|---|---|---|
| Landed | hit | demoted (last use 0, so first to go) |
| Reading | promoted: its unread pieces go to the demand queue | abandoned: the slot is freed when its in-flight pieces land |
| Not started | promoted | cancelled: the slot is freed at once |

A second prefetch for a layer replaces that layer's earlier guesses that are not guessed again.

**Engram's priority** (`docs/mac/engram.md` asks for it). Engram's 48 to 96 small row reads per token slow from about
0.6 ms to 1.2 to 1.8 ms median, and up to 28 ms p99, behind expert streaming. Two changes address it:

1. The store runs 4 readers instead of 8. 4 x 4 MiB in flight already reach 13.7 GB/s, so the SSD queue is shallower
   at no throughput cost.
2. `hold(x, true)` stops starting guessed pieces and keeps at most one demand piece (4 MiB, about 0.3 ms) in flight
   until `hold(x, false)`. The engine should call it right before `engram::begin` queues a token's rows, and release it
   at `rows_ready` (request below).

Tested (`test_cache` "hold"): guesses do not start while held, demand reads still complete, and the guesses go on
release.

**Memory.**

- 18,825,216 B per slot.
- The engine's 90 GiB cap leaves about 70 to 72 GB, which is 3,700 to 3,830 slots.
- **One `MTLBuffer` is at most 86.59 GB on this device (`maxBufferLength`), so at most 4,599 slots (80.6 GiB).** A
  larger cache takes more buffers (`CacheConfig::contiguous`), and the kernels still bind one `pool` and take a slot as
  `slot * kSlotBytes` from its start:
  - The slots get GPU numbers. The pool is the buffer at the lowest GPU address. A slot of another buffer is numbered by
    its GPU address's distance from the pool's start, in slots. Each buffer holds one slot fewer and places its first
    slot within that slack so that the distance is a whole number of slots.
  - The device slot table and `r.slot` hold GPU numbers (`ExpertCache::gpu_slot`). Nothing else changes: the route
    kernels, the prompt pass and the drafter compute the same offsets from the pool.
  - The other buffers are reached through the pool's pointer, not bound. Each encoder that binds the pool calls
    `use_reach(e, pool)` (core), which calls `useResource` on the others: the engine's routed experts, `linear::routed_encode`
    (the drafter's) and the prompt pass's experts. Without it the GPU reads stale or wrong bytes from them and the tokens
    change. A residency set on the queues also gives the right tokens, but it cost a third of the decode speed
    (c-hashtable at the 100 GiB cap: 21.1 against 33.1 tok/s, 47 s of system time against 16).
  - `STBL_MAC_POOL_BUF_SLOTS=N` (testing) puts at most N slots in a buffer, to run the several-buffer path at a smaller cap.
  - A Metal heap cannot do this: on this device a heap is also at most `maxBufferLength`. Plain buffers allocated one after
    another land 32 KiB apart on the GPU, but nothing promises that, hence the numbering.
  - The prompt pass's borrowed slots stay within one buffer, which it binds with its own offset.
  - With one buffer (any cache up to 80.6 GiB, so the 90 GiB cap) the allocation and numbering are as before.
- Small fixed costs: the device slot table is 66 KB and each reader thread's pieces are in the slots themselves.
- The UBC stays empty for expert reads, because the reads are aligned and use F_NOCACHE.

## 4. The simulator and the decode speed the I/O allows

### What the simulator does

`expert_sim` replays a route trace (text: `routes <layers> <experts> <topk>`, then `<token> <layer> <ids...>` per line)
through the cache policy. That policy is a copy of `ExpertCache`'s, checked against the real cache acquire by acquire
in `test_cache`. The timing model:

- **SSD:** n misses of one layer take the cache's measured miss latency (section 2): with the packed copy 1.95 ms for
  one, 3.3 ms for two, then 13.0 to 13.2 GB/s (8.5 ms for six); with the shards (`--ssd shards`) 3.1 ms for one,
  4.9 ms for two, then about 13.2 GB/s. (Before the latency measurement the model used the bare SSD's 1.37 ms per
  lone expert, which made the stall about 30% too small: the tables below replace the earlier ones.)
- **Guesses:** a fraction `cover` of a layer's misses start `lead` ms early, and `waste` adds unused reads to the SSD's
  busy time.
- **Steps:** a step verifies k positions, looks up their union once per layer, and yields `accepted` tokens.
- **Output, per produced token:** misses, GB read, SSD busy ms, stall ms, and tok/s = 1000 / (GPU ms + stall ms).

### Check against the real machine

`cache_replay` ran `ExpertCache` on the real shards (before the packed copy existed) with 500 slots, 8 readers, a
synthetic trace and no GPU:

- Its misses per token were 133.52, the simulator's exactly the same.
- The measured wait was 205 ms per token against the simulator's 183 ms. The effective rate while waiting was 12.2 GB/s
  against the model's 13.7, a gap of 12%.
- The difference is the move after aligned reads (0.69 ms per expert in that run) and other agents' load on the
  machine.
- The simulator now uses the cache's measured miss latency rather than the bare SSD's rate (section 2), which takes
  the move, the thread hand-offs and the SSD's burst latency into account.

### Routes

There are no real route traces yet: the `ref` and `engine` modules will produce them. Upstream ships no expert-usage
data for DeepSeek (no heat or calibration file; `calib.cu` measures only the machine).

Until then the synthetic routes do this per layer:

- A fixed Zipf popularity, exponent 1.0, over a random order of the 384 experts.
- Each top-6 pick re-draws with probability `reuse` from the same layer's picks of the last `window` tokens.

The parameters are calibrated to the CUDA engine's reported misses (technical report): 12.6 routed-expert misses per
token of 240 with the Spark's 104 GiB (5,931-slot) cache, base engine, one token per step.

| Trace | reuse | window | Misses/token at 104 GiB |
|---|---:|---:|---:|
| A | 0.80 | 128 | 11.2 |
| B (harder) | 0.85 | 512 | 19.5 |

Real routes will replace both. Rerun with `expert_sim --trace FILE --gib 65,72,80,90`.

### Results: one token per step, guesses on

Settings:

- 2,000 tokens after 1,000 warm-up tokens. Guesses cover 40% of misses, 0.6 ms early (the engine's estimate of when
  il + 1's guesses land), with 30% extra reads. 4 readers.
- GPU time is the engine's budget estimate of 21 ms per token (`docs/mac/engine.md` section 4).
- The I/O ceiling is the speed if every read overlapped compute: 1000 / max(SSD busy ms, GPU ms).

**Trace A, reading the packed copy**

| Cache | Slots | Hit rate | Misses/token | GB read/token | Stall ms/token | tok/s | I/O ceiling tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65 GiB | 3,707 | 87.9% | 29.0 | 0.71 | 48.0 | 14.5 | 17.1 |
| **72 GiB (90 GiB cap)** | 4,106 | 90.1% | 23.9 | 0.58 | 40.6 | **16.3** | 20.8 |
| 75 GiB | 4,277 | 90.8% | 22.1 | 0.54 | 37.8 | 17.0 | 22.5 |
| 80 GiB (100 GiB cap) | 4,562 | 91.9% | 19.4 | 0.47 | 33.7 | 18.3 | 25.7 |
| 80.6 GiB (one MTLBuffer's limit) | 4,597 | 92.0% | 19.1 | 0.47 | 33.2 | 18.4 | 26.1 |
| 90 GiB | 5,133 | 93.6% | 15.4 | 0.38 | 27.3 | 20.7 | 32.4 |
| 104 GiB (Spark's) | 5,931 | 95.4% | 11.2 | 0.27 | 20.3 | 24.2 | 45.0 |

**The same with the shards, and trace B (harder)**

| Cache | Trace A, shards | Trace B, packed | Trace B, shards |
|---|---:|---:|---:|
| 65 GiB | 10.4 | 11.5 | 8.2 |
| 72 GiB | 11.8 | 12.5 | 8.9 |
| 75 GiB | 12.4 | 13.0 | 9.3 |
| 80 GiB | 13.5 | 13.8 | 9.9 |
| 90 GiB | 15.5 | 15.5 | 11.2 |
| 104 GiB | 18.8 | 18.2 | 13.4 |

(tok/s; trace B's misses per token are 42.4, 36.9, 34.8, 31.5, 25.8 and 19.5.)

### Verify steps of 3 positions

With 2.2 accepted tokens per step (an assumption; the real acceptance comes from `dspark`) and 46.2 ms of GPU per step,
on trace A with the packed copy:

| Cache | tok/s |
|---|---:|
| 65 GiB | 13.4 |
| 72 GiB | 15.0 |
| 80 GiB | 16.8 |
| 90 GiB | 19.0 |

The synthetic trace makes the 3 positions independent consecutive tokens. Real verify positions share more of their
experts, so this case is pessimistic and the least certain of all.

### What it means

- **The packed copy is worth about 4.5 tok/s** at 72 GiB on trace A (11.8 to 16.3), because most layers miss one
  expert at a time and that lone miss went from 3.1 to 1.9 ms.
- **What the cap costs.** Going from the 100 GiB cap (about 80 GiB of cache) to the 90 GiB cap (about 72 GiB) costs
  about 4.5 misses per token, about 7 ms of stall, or about 2 tok/s (18.3 to 16.3 on trace A).
- **Against the target.** On the calibrated trace A, decode reaches 22.2 tok/s only with about 95 GiB of cache or more,
  above both caps and above one MTLBuffer. At the 90 GiB cap, the I/O allows about 16 tok/s on trace A and about
  12.5 on trace B, unless more of the misses are hidden behind compute.
- **The SSD's bandwidth is not the limit.** The reads average 0.5 to 0.7 GB per token, under half the SSD's
  13.2 GB/s at these speeds. The limit is the latency of each layer's one or two misses (1.9 to 3.3 ms) that nothing
  overlaps. Hiding it needs earlier, better guesses: upstream's stall-time lookahead (running il + 1's attention and
  router early to choose reads; report: coordinated prefetch +4.6%, all mechanisms +8.9%), or guesses two layers
  ahead. The simulator can show what a given cover and lead would buy (`--cover`, `--lead`); for example, guesses
  covering 80% of misses 2 ms early would be worth a large part of the stall.
- **These estimates are only as good as the synthetic routes.** They are calibrated to upstream's reported 12.6
  misses per token at 104 GiB; the real routes decide.

## 5. Tests (`make -C stbl/mac/experts test`, all pass)

| Test | What it checks |
|---|---|
| `test_layout` | A synthetic shard in the checkpoint's order: 2 extents per expert, bytes equal the named tensors. The real checkpoint: 48 shards complete, 43 expert groups, 15,744 experts as 2 extents, 0 split, 0 problems. 10 experts read through the map equal their named tensors byte for byte. |
| `test_cache` | Run plain and under ThreadSanitizer. On a synthetic shard-like file, misaligned by 8 bytes like the checkpoint: contents of every slot after aligned reads and moves; duplicates; hits and misses; three buffers; all slots pinned leading to a refused acquire; a failed read leading to `wait` false and the slot reusable; the eviction order (count versus recency); guesses landed, demoted, cancelled, abandoned, promoted and late; `hold`; 300 random steps with 8 readers and guesses with every slot's content checked; the simulator's policy agreeing with the cache on every acquire; a Metal kernel summing each slot through `slot_refs` matching the CPU. On the real checkpoint: 6 experts read by the cache equal their 36 named tensors. |
| `test_pack` | On a synthetic two-layer checkpoint laid out like the real one (misaligned extents): pack, then the packed bytes equal each named tensor at its slot offset with zero gaps; header and deep checks pass; no `.tmp` left; `PackedSource` gives one aligned extent per expert; the cache serves all 6 experts with one aligned read each, no move, CRCs checked. A flipped byte in an expert passes the header check but fails the deep check and the cache's CRC check (`wait` false, not cached). A damaged header, a short file, a missing group and a wrong expert count are refused. |
| `test_sim` | Trace save and load; one miss per distinct expert with a cache holding all; LRU against count-kept behaviour; zero stall when warm; cold stall equal to 40 x read_ms(6); a step's union looked up once; guesses shortening the wait and not the SSD time. |
| `test_store` | Run twice: with the packed copy (`experts from packed ...`) and with `STBL_MAC_EXPERTS_PACK=0` (`experts from shards ...`). On the real checkpoint with core's context and reader: the GPU lookup's miss list (12 entries, 10 distinct, in order); `resolve` / `wait` giving slots whose bytes at `slot * expert_bytes` in `pool()` equal the named tensors; the same route giving all hits with the same slots and nothing to wait for; guesses for layer 4 landing and then hitting on the GPU (`prefetch_stats` 3 issued, 3 hit); a pinned layer surviving 210 further reads into a 160-slot cache; evicted experts being -1 in the device table; the drafter's group 41 (mtp.1, top 3 of 128); `keys`; `warm` into a new store followed by a GPU hit. |

Times measured in the tests, on a machine loaded by other agents:

- 6 experts (112.8 MB) from cold: 4.7 to 31 ms.
- Moves: 0.5 to 0.7 ms per expert.

Tools:

- `stbl/build/mac/experts/ssd_bench run FILE`: the matrix above. Also `make FILE GiB` and `one ...`.
- `expert_sim [--trace F] --gib ...`, and `--calibrate`.
- `pack [--out DIR] [--groups A-B] [--threads N] [--rev R]`, and `pack --check [--deep]`.
- `cache_replay --slots N --readers R --piece MiB [--packed] [--latency REPS] [--guess-oracle P] [--gpu-ms-layer MS]`. It uses N x 18.8 MB of
  memory, so keep N at or below 1,000 for under 20 GB.

## 6. Not done

- **Real route traces.** Everything in section 4 rests on calibrated synthetic routes. When `ref` or `engine` writes
  traces, rerun `expert_sim --trace`.
- **The lone miss's last 0.3 to 0.5 ms** (1.9 ms in the cache against 1.65 ms for one bare read): not found yet.
- **Dropping the experts from the checkpoint** (section 2): described, not run, as asked.
- **The stall-time lookahead** (CUDA `STBL_SPEC`, `guess_front.cu`): running il + 1's front early on a second queue only
  to pick reads. That belongs to the engine and block; the store already settles such guesses.
- **Accept-heat** (`accept_heat.h`, off by default upstream): subtracting counts of experts routed only by rejected
  draft positions. The policy has no hook for it yet.
- **The prefetch queue's depth** is not capped by count. Guesses yield to demand pieces and are dropped when their
  layer routes, but a burst of 32 guesses queues 32 x 5 pieces.
- **Timings with the GPU running the model alongside.** The SSD's reads and the GPU's memory traffic share the memory
  system. This was not measured.

## 7. Requests to other modules

- **engine.**
  - Call `experts::hold(x, true)` right before `engram::begin` queues a token's rows, and `hold(x, false)` at
    `rows_ready`.
  - Read `experts::io_stats` for `stbl_io_bytes`, `stbl_read_wait` and `stbl_blocking`.
  - Both functions are in `experts.h` but not in the expected header yet.
  - Write route traces (`<token> <layer> <ids...>`) from a run, for the simulator.
- **linear.**
  - `routed` reads slot s at `s * expert_bytes(x, group)` in `pool(x)`, with the six tensors at `SlotOffsets::`
    (`layout.h`; s1 is at 17,711,104, not right after w3).
  - All tensors are 16 KiB-aligned (w1, s1) or at least 16-byte aligned.
- **ref.** Route traces from the official implementation on a few bench prompts (40 layers x top-6 ids per token), to
  replace the synthetic routes.
- **dspark.** Its experts are groups 40..42 of the store (`mtp.0..2`, 128 experts, top 3). It needs the same handshake
  (`lookup`, `resolve`, `wait`, `release`). The measured acceptance per verify step would replace the 2.2 assumed
  above.
