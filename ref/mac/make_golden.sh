#!/usr/bin/env bash
# The golden data of ~/mk-ref/dsv41-1214 (docs/mac/ref.md), from the official implementation on this Mac's CPU.
# Runs one job at a time (each up to ~25 GB resident). Usage: ref/mac/make_golden.sh [STEP...]
#   steps: golden (3 prompts, batched prefill, DSpark, activations), stepwise (the same prompts one token at a time),
#          compare (the self-comparison), routes (a route trace of 600 generated tokens), readme. Default: all.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/.venv/bin/python"
OUT="${GOLDEN_DIR:-$HOME/mk-ref/dsv41-1214}"
SYSTEM="You are a helpful assistant"
prompt() {  # the user turns of scripts/bench_suite.py's samples of the same names (same system prompt, chat mode)
  case "$1" in
    en-story) echo "Write a short story about a lighthouse keeper who finds a message in a bottle from the future." ;;
    chat) echo "我最近总是熬夜，第二天上课很困，有什么实际可行的办法帮我调整作息？" ;;
    c-hashtable) echo "Write a complete C hash table implementation with string keys, insert, find, delete, and a test main. Output only C code." ;;
  esac
}
STEPS=("$@")
[ ${#STEPS[@]} -gt 0 ] || STEPS=(golden stepwise compare routes readme)
mkdir -p "$OUT/stepwise" "$OUT/routes"
for step in "${STEPS[@]}"; do
  for name in en-story chat c-hashtable; do
    case "$step" in
      golden)
        "$PY" "$HERE/run_ref_mac.py" "$OUT/$name" --system "$SYSTEM" --prompt "$(prompt "$name")" --tokens 16 \
          --dspark --golden --streams --calls 0,1,2,3,4,5 --no-eos-stop 2>&1 | tee "$OUT/$name.log" ;;
      stepwise)
        "$PY" "$HERE/run_ref_mac.py" "$OUT/stepwise/$name" --system "$SYSTEM" --prompt "$(prompt "$name")" --tokens 16 \
          --stepwise --streams --no-eos-stop 2>&1 | tee "$OUT/stepwise/$name.log" ;;
      compare)
        "$PY" "$HERE/selfcompare.py" "$OUT/$name" "$OUT/stepwise/$name" --json "$OUT/selfcompare-$name.json" \
          | tee "$OUT/selfcompare-$name.txt"
        "$PY" "$(dirname "$(dirname "$HERE")")/scripts/compare.py" "$OUT/$name/run.npz" "$OUT/stepwise/$name/run.npz" \
          | tee -a "$OUT/selfcompare-$name.txt" ;;
      routes)  # also the golden of the last decode step (position 635: the window has wrapped, and the ratio-1
               # layers' indexer picks 512 of 636 compressed positions) and of its DSpark call
        [ "$name" = c-hashtable ] || continue
        n=${ROUTE_TOKENS:-600}
        "$PY" "$HERE/run_ref_mac.py" "$OUT/routes/$name" --system "$SYSTEM" --prompt "$(prompt "$name")" \
          --tokens "$n" --ctx 1024 --dspark --no-eos-stop --golden --calls "$((2 * n - 2)),$((2 * n - 1))" \
          2>&1 | tee "$OUT/routes/$name.log" ;;
      readme)
        [ "$name" = c-hashtable ] || continue
        "$PY" "$HERE/selfcompare.py" --pool "$OUT"/selfcompare-{en-story,chat,c-hashtable}.json --json "$OUT/selfcompare-pooled.json" \
          | tee "$OUT/selfcompare-pooled.txt"
        "$PY" "$HERE/golden_readme.py" "$OUT" ;;
    esac
  done
done
