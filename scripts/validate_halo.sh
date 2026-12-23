#!/usr/bin/env bash
# Strix Halo validation run: HIP build, doctor, the gfx1151 kernel tests, checks 1 to 3 of
# CONTRIBUTING.md on this branch, a serve smoke, the GPU unit tests, and an optional Docker smoke.
# A failed build or a failed first generation skips the steps that need it; every other step runs
# even if an earlier one failed. The results to attach to the pull request are packed into one
# archive, OUT.tar.gz. Run the same command again after an interruption: finished runs are kept.
#
# Usage: scripts/validate_halo.sh [options]
#   --model DIR        checkpoint directory
#                      (default: $STBL_OFFICIAL or ~/models/DeepSeek-V4.1-Flash-1214)
#   --out DIR          output directory (default: validation-<commit>)
#   --prompt TEXT      token-comparison prompt (default: check 1's prompt)
#   --tokens N         generated tokens for the comparison (default: 256)
#   --bench-tokens N   short check's per-turn token cap (default: 512)
#   --port N           serve smoke port (default: 8008)
#   --system           use python3/stblarge from PATH (no .venv creation)
#   --skip-build       reuse the existing library
#   --skip-compare     skip check 1
#   --skip-bench       skip checks 2 and 3
#   --skip-full        skip check 3 (the 13 samples)
#   --skip-serve       skip the serve smoke
#   --docker           also build Dockerfile.hip and smoke its entrypoint
#   --dry-run          print every command that would run, execute none of them
#                      (the machine block is still collected)
# STBL_CACHE_HEADROOM_GIB: memory kept out of the expert cache (default here: 20, which is the
# engine's own 4 GiB plus the --reserve 16 that a 128 GB Strix Halo machine needed).
# Exit status: 0 = every executed step passed, 1 = a step failed, 2 = preflight failed.
set -u

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT" || exit 2

# HIP prefill runs the exact GEMV path unless the operator forces layerwise
# (which throws from the stub); pin the default so an inherited environment
# cannot silently change what the comparison measures.
export STBL_PREFILL_LAYERWISE=0
export STBL_CACHE_HEADROOM_GIB=${STBL_CACHE_HEADROOM_GIB:-20}

MODEL=${STBL_OFFICIAL:-$HOME/models/DeepSeek-V4.1-Flash-1214}
OUT=""
PROMPT="Write a short story about a lighthouse keeper who finds a message in a bottle from the future."
TOKENS=256
BENCH_TOKENS=512
PORT=8008
SYSTEM=0
DRY=0
DOCKER_STEP=0
SKIP_BUILD=0
SKIP_COMPARE=0
SKIP_BENCH=0
SKIP_FULL=0
SKIP_SERVE=0

usage() { sed -n '2,27p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODEL=${2:?--model needs a value}; shift 2 ;;
        --out) OUT=${2:?--out needs a value}; shift 2 ;;
        --prompt) PROMPT=${2:?--prompt needs a value}; shift 2 ;;
        --tokens) TOKENS=${2:?--tokens needs a value}; shift 2 ;;
        --bench-tokens) BENCH_TOKENS=${2:?--bench-tokens needs a value}; shift 2 ;;
        --port) PORT=${2:?--port needs a value}; shift 2 ;;
        --system) SYSTEM=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --docker) DOCKER_STEP=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --skip-compare) SKIP_COMPARE=1; shift ;;
        --skip-bench) SKIP_BENCH=1; shift ;;
        --skip-full) SKIP_FULL=1; shift ;;
        --skip-serve) SKIP_SERVE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[ -n "$OUT" ] || OUT="validation-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT/logs" || exit 2
REPORT="$OUT/report.md"
PLAN="$OUT/plan.txt"
SERVE_PID=""
LINKED=0
DONE=""
FAIL=0
BUILD_OK=1
DECODE_OK=1
LIB=stbl/libstbl-hip.so
SOFT=0
: > "$REPORT"
: > "$PLAN"

cleanup() {
    if [ -n "$SERVE_PID" ]; then
        kill "$SERVE_PID" 2>/dev/null
        i=0
        while kill -0 "$SERVE_PID" 2>/dev/null && [ $i -lt 25 ]; do sleep 0.2; i=$((i + 1)); done
        kill -9 "$SERVE_PID" 2>/dev/null
        wait "$SERVE_PID" 2>/dev/null
        SERVE_PID=""
    fi
    [ "$LINKED" = 1 ] && rm -f stbl/libstbl.so
    LINKED=0
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

log() { printf '%s\n' "$*" | tee -a "$REPORT"; }

# cmdline CMD... — the command rendered with shell quoting, for report/plan.
cmdline() {
    _cl=$(printf '%q ' "$@")
    printf '%s' "${_cl% }"
}

# run_step NAME CMD... — run one command, record PASS/FAIL, keep the full log,
# and quote the tail of the log in the report. With SOFT=1 (see run_step_soft)
# a failure is recorded but does not poison the script exit status: used for
# steps whose non-zero exit is a reportable condition, not a port failure
# (doctor warnings, make clean before a successful build, bench input build).
# With DONE=FILE (see run_step_once) a step whose output FILE exists is not run again.
run_step() {
    name=$1; shift
    logf="$OUT/logs/$name.log"
    log "## $name"
    log '```bash'
    log "$(cmdline "$@")"
    log '```'
    if [ "$DRY" = 1 ]; then
        cmdline "$@" >> "$PLAN"
        printf '\n' >> "$PLAN"
        log "_dry run: not executed_"
        log ""
        return 0
    fi
    if [ -n "$DONE" ] && [ -s "$DONE" ]; then
        log "Result: PASS (from an earlier run; full log: logs/$name.log)"
        result=0
    elif "$@" > "$logf" 2>&1; then
        log "Result: PASS (full log: logs/$name.log)"
        result=0
    else
        log "Result: FAIL (full log: logs/$name.log)"
        result=1
        [ "$SOFT" = 0 ] && FAIL=1
    fi
    log '```'
    tail -n 25 "$logf" >> "$REPORT" 2>/dev/null
    log '```'
    log ""
    return $result
}

run_step_soft() {
    _soft_save=$SOFT
    SOFT=1
    run_step "$@"
    _r=$?
    SOFT=$_soft_save
    return $_r
}

run_step_once() {
    DONE=$1; shift
    run_step "$@"
    _r=$?
    DONE=""
    return $_r
}

skip_step() {
    log "## $1"
    log "_Skipped: $2_"
    log ""
}

hipcc_bin() {
    if command -v hipcc >/dev/null 2>&1; then command -v hipcc
    elif [ -x "${ROCM_HOME:-/opt/rocm}/bin/hipcc" ]; then printf '%s\n' "${ROCM_HOME:-/opt/rocm}/bin/hipcc"
    else return 1; fi
}
rocminfo_bin() {
    if command -v rocminfo >/dev/null 2>&1; then command -v rocminfo
    elif [ -n "${ROCM_HOME:-}" ] && [ -x "$ROCM_HOME/bin/rocminfo" ]; then printf '%s\n' "$ROCM_HOME/bin/rocminfo"
    elif [ -x "${ROCM_HOME:-/opt/rocm}/bin/rocminfo" ]; then printf '%s\n' "${ROCM_HOME:-/opt/rocm}/bin/rocminfo"
    else return 1; fi
}

# ---- machine block ----
log "# Strix Halo validation run"
log ""
log "- Date (UTC): $(date -u '+%Y-%m-%d %H:%M:%S')"
log "- Commit: $(git rev-parse HEAD 2>/dev/null)"
log "- Kernel: $(uname -r 2>/dev/null) ($(uname -s 2>/dev/null))"
log "- Page size: $(getconf PAGESIZE 2>/dev/null)"
if [ -r /proc/meminfo ]; then
    log "- MemAvailable: $(grep '^MemAvailable:' /proc/meminfo 2>/dev/null)"
fi
for f in /sys/class/drm/card*/device/mem_info_gtt_total /sys/class/drm/card*/device/mem_info_vram_total; do
    [ -r "$f" ] && log "- ${f##*/}: $(cat "$f") bytes"
done
log "- amdgpu driver: $(cat /sys/module/amdgpu/version 2>/dev/null || echo "the kernel's own")"
log "- STBL_CACHE_HEADROOM_GIB: $STBL_CACHE_HEADROOM_GIB"
if [ -e /dev/kfd ]; then log "- /dev/kfd: present"; else log "- /dev/kfd: absent"; fi
HIPCC=$(hipcc_bin 2>/dev/null || true)
if [ -n "$HIPCC" ]; then
    log "- hipcc: $HIPCC"
    log '```'
    "$HIPCC" --version 2>/dev/null | head -n 3 >> "$REPORT"
    log '```'
else
    log "- hipcc: NOT FOUND"
fi
for vfile in "${ROCM_HOME:-/opt/rocm}/.info/version" /opt/rocm/.info/version; do
    if [ -r "$vfile" ]; then log "- ROCm version ($vfile): $(cat "$vfile")"; break; fi
done
ROCINFO=$(rocminfo_bin 2>/dev/null || true)
if [ -n "$ROCINFO" ]; then
    arch=$("$ROCINFO" 2>/dev/null | grep -oE 'gfx[0-9]+[a-z]*' | head -n 1)
    log "- GPU arch (rocminfo): ${arch:-unknown}"
    log ""
    log '```'
    "$ROCINFO" 2>/dev/null | grep -iE '^(Agent|  Name|  Marketing Name|Kernel|    Name|Device Type|Compute Unit|Wavefront Size|Max Wavefront)' | head -n 40 >> "$REPORT"
    log '```'
else
    log "- rocminfo: NOT FOUND; GPU arch unknown"
fi
log ""
log "Model: $MODEL"
log ""

# ---- preflight ----
if [ ! -f "$MODEL/config.json" ] && [ "$DRY" = 0 ] && [ "$SKIP_COMPARE$SKIP_BENCH$SKIP_SERVE" != 111 ]; then
    log "## preflight"
    log "Result: FAIL: no checkpoint in $MODEL (config.json missing). Pass --model DIR."
    exit 2
fi
if [ "$SKIP_BUILD" = 0 ]; then
    if [ -z "$HIPCC" ]; then
        if [ "$DRY" = 1 ]; then
            log "_Preflight warning: hipcc not found; a real run stops here (exit 2)._"
            log ""
        else
            log "## preflight"
            log "Result: FAIL — hipcc not found on PATH or in ${ROCM_HOME:-/opt/rocm}/bin. Install ROCm for gfx1151, then re-run."
            exit 2
        fi
    fi
fi

# ---- 1. build ----
if [ "$SKIP_BUILD" = 1 ]; then
    skip_step build "--skip-build given"
    BUILD_OK=1
else
    if [ ! -s "$OUT/lib.sha256" ] || ! sha256sum -c "$OUT/lib.sha256" >/dev/null 2>&1; then
        rm -f "$OUT/lib.sha256"
        run_step_soft build-clean make -C stbl GPU_BACKEND=hip clean || true
    fi
    if run_step_once "$OUT/lib.sha256" build-lib make -C stbl GPU_BACKEND=hip; then
        [ "$DRY" = 1 ] || sha256sum "$LIB" > "$OUT/lib.sha256" || { BUILD_OK=0; FAIL=1; }
    else
        BUILD_OK=0
    fi
fi

# ---- python environment ----
PY=python3
STBLARGE=stblarge
if [ "$SYSTEM" = 0 ]; then
    if [ -x .venv/bin/python3 ] && [ -x .venv/bin/stblarge ]; then
        PY=.venv/bin/python3
        STBLARGE=.venv/bin/stblarge
    elif [ "$BUILD_OK" = 1 ]; then
        if run_step venv bash -c 'python3 -m venv .venv && .venv/bin/pip install -e .'; then
            PY=.venv/bin/python3
            STBLARGE=.venv/bin/stblarge
        fi
    else
        skip_step venv "build failed"
    fi
fi
# the reference and the GPU unit tests need PyTorch's ROCm build; pip's default wheel is the CUDA one
if [ "$SYSTEM" = 0 ] && [ "$BUILD_OK" = 1 ] && ! "$PY" -c 'import torch, transformers; assert torch.version.hip' 2>/dev/null; then
    run_step torch-rocm "$PY" -m pip install --force-reinstall "torch>=2.14.0,<3" --index-url https://download.pytorch.org/whl/rocm7.2 || true
    run_step torch-dev "$PY" -m pip install -e ".[dev]" || true
fi
log "python: $PY"
log "stblarge: $STBLARGE"
log ""

needs_build() {
    if [ "$BUILD_OK" = 0 ]; then
        skip_step "$1" "build failed; see logs/build-lib.log"
        return 1
    fi
    if [ "$DECODE_OK" = 0 ]; then
        skip_step "$1" "the first generation failed; see logs/compare-branch.log"
        return 1
    fi
    return 0
}

# ---- 2. doctor (soft: a warnings verdict exits 1 but is report data, not a port failure) ----
if needs_build doctor; then
    run_step_soft doctor "$STBLARGE" doctor || true
    run_step_soft doctor-json "$STBLARGE" doctor "$MODEL" --json || true
fi

# ---- 3. gfx1151 kernel tests ----
if needs_build gfx1151; then
    run_step gfx1151-products "$PY" tests/gfx1151/product_rounding.py "${HIPCC:-hipcc}" || true
    run_step gfx1151-mhc env LD_LIBRARY_PATH="${ROCM_HOME:-/opt/rocm}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$PY" tests/gfx1151/mhc_rounding.py "$LIB" || true
    if run_step gfx1151-mxfp4-build "${HIPCC:-hipcc}" -O2 -std=c++17 --offload-arch=gfx1151 tests/gfx1151/mxfp4.cpp \
        -Lstbl -l:libstbl-hip.so "-Wl,-rpath,$ROOT/stbl" -o "$OUT/mxfp4"; then
        run_step gfx1151-mxfp4 "$OUT/mxfp4" || true
    fi
fi

# ---- 4. check 1: branch vs official, and official vs itself in another order (prefill token by token) ----
# The runs are not expected to match exactly (CONTRIBUTING.md): compare.py's output is the result.
if [ "$SKIP_COMPARE" = 1 ]; then
    skip_step compare "--skip-compare given"
elif needs_build compare; then
    if run_step_once "$OUT/branch.npz" compare-branch "$PY" stbl/run.py "$OUT/branch.npz" --prompt "$PROMPT" --tokens "$TOKENS" --model "$MODEL"; then
        run_step_once "$OUT/official.pt" compare-official env STBL_OFFICIAL="$MODEL" "$PY" ref/run_ref.py "$OUT/official.pt" --prompt "$PROMPT" --tokens "$TOKENS" || true
        run_step_once "$OUT/official2.pt" compare-official2 env STBL_OFFICIAL="$MODEL" "$PY" ref/run_ref.py "$OUT/official2.pt" --stepwise --prompt "$PROMPT" --tokens "$TOKENS" || true
        run_step compare-branch-vs-official "$PY" scripts/compare.py "$OUT/official.pt" "$OUT/branch.npz" || true
        run_step compare-official-vs-itself "$PY" scripts/compare.py "$OUT/official.pt" "$OUT/official2.pt" || true
    else
        DECODE_OK=0
    fi
fi

# ---- 5. checks 2 and 3: two samples at the cap, twice, then all 13 ----
BENCH=bench/$(basename "$MODEL")
bench_run() {  # STEP OUTDIR SAMPLE [option...]
    _step=$1; _dir=$2; _sample=$3; shift 3
    run_step_once "$_dir/$_sample.json" "$_step-$_sample" "$PY" scripts/bench_suite.py run "$_dir" "$_sample" --bench "$BENCH" --model "$MODEL" "$@" || true
}
if [ "$SKIP_BENCH" = 1 ]; then
    skip_step bench "--skip-bench given"
elif needs_build bench; then
    if run_step bench-fetch "$PY" scripts/bench_suite.py fetch --bench "$BENCH" \
        && run_step bench-build "$PY" scripts/bench_suite.py build --bench "$BENCH" --model "$MODEL"; then
        for run_no in 1 2; do
            for sample in c-hashtable en-story; do
                bench_run "short$run_no" "$OUT/out-branch-$run_no" "$sample" --tokens "$BENCH_TOKENS"
            done
        done
        if [ "$SKIP_FULL" = 1 ]; then
            skip_step full "--skip-full given"
        else
            for sample in c-hashtable py-lru en-story zh-essay chat bfcl-simple_python_0 bfcl-multiple_0 bfcl-parallel_0 \
                tau-airline-113 lbv2-66f39aa7 lbv2-66fcf2f2 lbw-en-98 lbw-zh-95; do
                bench_run full "$OUT/out-branch" "$sample"
            done
            run_step full-summary "$PY" scripts/bench_suite.py summary "$OUT/out-branch" || true
        fi
    else
        skip_step bench-runs "the samples could not be prepared"
    fi
fi

# ---- 6. serve smoke ----
serve_smoke() {
    log "## serve-smoke"
    log '```bash'
    log "$STBLARGE serve $MODEL --port $PORT  (background), then:"
    log "curl http://127.0.0.1:$PORT/health"
    log "curl -X POST http://127.0.0.1:$PORT/v1/chat/completions -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"max_tokens\":4,\"stream\":false}'"
    log '```'
    if [ "$DRY" = 1 ]; then
        printf '%s\n' "serve-smoke (background server, health and chat curls)" >> "$PLAN"
        log "_dry run: not executed_"
        log ""
        return 0
    fi
    slog="$OUT/logs/serve.log"
    "$STBLARGE" serve "$MODEL" --port "$PORT" > "$slog" 2>&1 &
    SERVE_PID=$!
    ok=0
    i=0
    while [ $i -lt 150 ]; do
        if curl -sf --max-time 10 "http://127.0.0.1:$PORT/health" >> "$slog" 2>&1; then ok=1; break; fi
        kill -0 "$SERVE_PID" 2>/dev/null || break
        sleep 2
        i=$((i + 1))
    done
    chat_ok=0
    if [ "$ok" = 1 ]; then
        curl -sf --max-time 600 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
            -d '{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":4,"stream":false}' >> "$slog" 2>&1 && chat_ok=1
    fi
    cleanup
    if [ "$ok" = 1 ] && [ "$chat_ok" = 1 ]; then
        log "Result: PASS (full log: logs/serve.log)"
    else
        log "Result: FAIL (health ok=$ok, chat ok=$chat_ok; full log: logs/serve.log)"
        FAIL=1
    fi
    log '```'
    tail -n 25 "$slog" >> "$REPORT" 2>/dev/null
    log '```'
    log ""
}
if [ "$SKIP_SERVE" = 1 ]; then
    skip_step serve-smoke "--skip-serve given"
elif needs_build serve-smoke; then
    serve_smoke
fi

# ---- 7. GPU unit tests ----
# They open stbl/libstbl.so: a link to the HIP library stands in for it while they run.
if needs_build unit-tests; then
    if [ "$DRY" = 0 ] && [ ! -e stbl/libstbl.so ]; then ln -s libstbl-hip.so stbl/libstbl.so && LINKED=1; fi
    # STBL_TEST_HIP=1 makes test_qwen_nvfp4.py count the HIP load gate instead of only reporting it.
    for t in test_kernels test_layers test_qwen_ops test_qwen_nvfp4 test_glm_ops test_hy4_ops; do
        run_step "$t" env STBL_TEST_HIP=1 STBL_OFFICIAL="$MODEL" "$PY" "stbl/$t.py" || true
    done
    cleanup
fi

# ---- 8. Docker smoke (opt-in) ----
if [ "$DOCKER_STEP" = 1 ]; then
    run_step docker-build docker build -f Dockerfile.hip -t stblarge-hip . || true
    run_step docker-entrypoint docker run --rm --device=/dev/kfd --device=/dev/dri stblarge-hip --help || true
    log "Serve smoke inside Docker (manual, per docs/docker.md): build the image, run it"
    log "with --device=/dev/kfd --device=/dev/dri and a model mount, then curl /health."
    log ""
fi

log "## Summary"
if [ "$DRY" = 1 ]; then
    log "Dry run only. Planned commands: $PLAN"
    exit 0
fi
log "Failed steps: $(awk '/^## /{n = $2} /^Result: FAIL/{printf "%s ", n}' "$REPORT")"

# ---- the archive: everything but the logits (.npz, .pt) and the test binary, without the home directory and the host name ----
PACK=$(mktemp -d)
tar -C "$OUT" --exclude='*.npz' --exclude='*.pt' --exclude='./mxfp4' -cf - . | tar -C "$PACK" -xf -
grep -rlF "$HOME" "$PACK" | xargs -r sed -i "s#$HOME#~#g"
HOST=$(uname -n)
grep -rlwF "$HOST" "$PACK" | xargs -r sed -i "s#\b$HOST\b#HOST#g"
tar -C "$PACK" -czf "$OUT.tar.gz" . && echo "Attach this file to the pull request: $OUT.tar.gz ($(du -h "$OUT.tar.gz" | cut -f1))"
rm -rf "$PACK"
exit "$FAIL"
