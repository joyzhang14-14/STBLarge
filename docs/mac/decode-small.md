# Decode with a smaller expert cache (branch `decode-small`)

With the ANE prefill on (`STBL_MAC_ANE=1`) the ANE models take about 15 GiB of the 90 GiB cap, and the expert cache
drops from 75.5 to 60.4 GiB in the bench and from 62.4 to 47.3 GiB under `serve`. Decode then reads more routed experts
from the SSD. This note is what was measured and changed on the decode side for those cache sizes.

Method: `scripts/bench_suite.py` samples run one per process (cold), `STBL_MEM_CAP_GIB=90`, the cache bounded with
`STBL_CACHE_MAX_GIB`; screens use short decodes (`--tokens 256`) and one run per setting, since the run-to-run spread is
about 2% (more when another agent's GPU job runs beside, which happened once and is left out). Peak footprints are
`/usr/bin/time -l`'s "peak memory footprint".

## 1. Where the time goes at 47 GiB

Chat, full decode (462 tokens), one run each (`~/mk-runs/decode-small/base`):

| cache | tok/s | misses/token | tokens/pass | host read wait ms/token |
|---|---:|---:|---:|---:|
| 75.6 GiB | 19.7 | 15.7 | 1.83 | 8.0 |
| 60 GiB | 18.6 | 20.8 | | |
| 47 GiB | 16.0 | 26.5 | 1.75 | 16.5 |

- At 75.6 GiB the read wait is 16% of a token's 50.7 ms; at 47 GiB it is 26% of 62.3 ms. The rest of the 11.6 ms
  difference is the drafter drafting fewer positions (its verify cost model sees costlier passes).
- Layer 0 waits most (0.59 s of 7.6 s of read wait on chat at 47 GiB): no layer before it guesses its experts. Its
  experts are poorly predicted by the previous forward's (12-27% of them, against 43-52% at layer 20).

## 2. Eviction at 47 and 60 GiB (simulator, the 12 bench route logs)

`expert_sim --log` on the route logs of a 90 GiB bench run (`~/mk-runs/dsv41-bench-cap90-0106`), mean misses per token
of the 12 samples (the simulator counts prompt-pass resolves too, so only the comparison matters):

| policy | 47 GiB | 60 GiB |
|---|---:|---:|
| default (half-life 128, tail 0.5) | 53.32 | 46.07 |
| half-life 64 / 256 / 512 | 53.73 / 53.46 / 53.75 | 46.68 / 46.05 / 46.24 |
| tail 0.25 / 0.75 / 1.0 | 54.01 / 53.79 / 54.27 | 46.57 / 46.22 / 46.52 |
| half-life 512, tail 0.75 | 54.69 | 46.78 |

The default is still the best at the smaller sizes, as it was at 67.7-75 GiB (b3fb365). Belady's optimum on chat is
19.4 misses/token at 47 GiB against 29.2 for the default, so there is room in principle, but no online rule tried
(here or in b3fb365) gets near it.

## 3. Guesses at 47 GiB (screen, `--tokens 256`)

| setting | chat tok/s | en-story tok/s |
|---|---:|---:|
| default | 16.88 | 15.33 |
| `STBL_MAC_LOOKAHEAD=2` (fewer misses: 26.3 against 28.4) | 16.41 | 15.20 |
| `STBL_PREFETCH=7` | 16.06 | 13.00 |

Deeper or wider guessing reads more and is slower at 47 GiB as at 75 GiB: the defaults stay.

A second screen on another run, with `STBL_MAC_GUESS_STATS=1` (counts at exit):

| setting | chat tok/s | en-story tok/s |
|---|---:|---:|
| default | 15.83 | 14.85 |
| guessed reads in 2 MiB pieces (`STBL_MAC_GUESS_PIECE_KIB=2048`, new) | 15.89 | 14.61 |
| guesses on 2 of the 4 readers (`STBL_MAC_GUESS_READERS=2`) | 15.81 | 14.54 |

(The default ran 1 tok/s slower than in the screen above: the spread between blocks is larger than within one.)

What the counts say about the reads at 47 GiB (chat, 256 tokens):

- The SSD is busy: 153 GiB read in 16.1 s, 9.5 GiB/s against its 12.8 GiB/s (13.7 GB/s). The misses alone need
  0.54 GB a token, about 39 ms of SSD time against about 42 ms of GPU time per token, so at this size the two are about
  equal and only better overlap or fewer misses help.
- Router guesses are right but late: of 8,801 issued, 4,993 were routed, and 4,179 of those were still reading when
  their layer routed (half read on average). 957 not routed had started (12.8 GB wasted), 2,851 were cancelled unread.
- Demand read latency (new: `STBL_MAC_GUESS_STATS` prints it by guess pieces in flight and demand pieces queued ahead):
  a lone miss with nothing else in flight takes 1.79 ms; a routed guess promoted half read, 1.2-1.3 ms more; a miss
  behind 6 or more queued demand pieces (the verify passes' multi-miss layers), 9.6-11.7 ms. Smaller guess pieces or
  fewer guess readers do not change these.

## 4. Serve's expert cache: 13 GiB smaller than the bench's at the same cap (changed)

At a 90 GiB cap without the ANE, the bench's cache is 75.5 GiB and serve's was 62.4 GiB. The 13.1 GiB were:

- `--mode agent`'s reserve, serve's default: 10.75 GiB at ctx 65,536 (15 GiB "left free in all" less the engine's own
  headroom). That is upstream's way to leave memory to other programs on a machine with no cap. On the Mac the cap
  (`--mem-cap`, `STBL_MEM_CAP_GIB`) already does that: it bounds the engine's whole footprint and leaves the rest of
  the 128 GB to macOS and other programs. So the reserve sat inside the cap and only shrank the cache.
- The sessions' host memory, `--session-budget-gib` (2 GiB), kept out by `STBL_CACHE_RESERVE_GIB`. Needed.
- A larger context (65,536 against the bench's prompt-sized one): attention caches and 4 KiB a position of headroom,
  about 0.4 GiB. Needed.

Change: on macOS serve's default reserve is 0 (`--mode turbo`'s); elsewhere it stays agent's, and `--reserve` /
`--mode` still set it. The cache under serve at the 90 GiB cap goes from 62.4 to 73.2 GiB (and with the ANE's 15.1 GiB
counted, from 47.3 to about 58 GiB).

Measured (`serve.py` at its defaults, ctx 65,536, under `/usr/bin/time -l`; 8 conversations of about 4,100 tokens each,
saved to host memory between turns, one 25,977-token prompt, then 4 second turns that restore saved sessions): peak
footprint **87.6 GiB**, under the 90 GiB cap. Idle after load it is 84.5 GiB (cache 73.2 + fixed 10.6 + 0.7).
(Measured before the vision tower: its 0.90 GiB now comes off the expert cache at load, engine.md section 8b.)

## 5. The first token after idle time

After the GPU has idled for about a second, a forward's first use of the expert pool waits 0.6-0.8 s (7395e67). Serve,
6 short chats 3 s apart (streaming, time to the first content token), median of 6:

| | TTFT |
|---|---:|
| default | 1.94 s |
| `STBL_MAC_POOL_RESIDENT_MS=100` (the pool in a residency set, kept resident by a thread) | 1.34 s |

Decode with it on, full cache, `--tokens 256`: chat 18.28 -> 17.63, en-story 16.00 -> 16.33 tok/s (within the spread
between runs; no values change). The other wait 7395e67 saw (now and then, about 0.03 s into the first decode forward
after a short prompt pass) is not removed by it. Change: serve sets `STBL_MAC_POOL_RESIDENT_MS=100` by default on macOS
(the environment still overrides it; 0 turns it off), and the variable is not part of a saved state's fingerprint
(`session_files.NOT_STATE`), so prefix snapshots made without it still load. The terminal (`stblarge run`) and the
bench do not set it.

## 6. What serve's larger cache is worth

One block, `--tokens 256`, the cache set to serve's sizes before and after section 4's change (load average about 18
from other agents' CPU work during it, so the tok/s are noisy; misses per token are not):

| cache | case | chat tok/s | en-story tok/s | mean | misses/token (chat, en-story) |
|---|---|---:|---:|---:|---|
| 47.3 GiB | serve with the ANE, before | 15.53 | 12.53 | 14.03 | 28.1, 29.3 |
| 58 GiB | serve with the ANE, after | 16.72 | 15.37 | 16.05 (+14%) | 22.4, 24.1 |
| 62.4 GiB | serve without the ANE, before | 17.07 | 13.43 | 15.25 | 21.4, 21.9 |
| 73.2 GiB | serve without the ANE, after | 16.05 | 15.58 | 15.82 (+4%) | 17.7, 19.6 |

## 7. Not done

- **The engine's 4 GiB headroom.** At a full cache the bench's peak footprint is 86.7 GiB on short prompts (3.3 GiB of
  the headroom unused), and serve's idle footprint is 84.5 GiB against its 87.6 GiB peak with a 26K-token prompt. The
  prompt pass's own scratch is under 1 GiB (its residual streams already live in borrowed cache slots), so what else
  takes the other 2-3 GiB on long prompts is not known yet. If it could be borrowed from the cache too, the headroom
  could drop to about 1.5 GiB: 2-3 GiB more cache for every run.
- **Earlier guesses.** At 47 GiB the SSD and the GPU each need about 40 ms a token; the guesses are right but land
  late, and guessing deeper (lookahead 2) or wider reads too much more. Layer 0, the one layer with no guess, waits most;
  a guess for it from the drafter's time would save at most about 1% (its share of the read wait).
