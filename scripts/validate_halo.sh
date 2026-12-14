#!/usr/bin/env bash
# Strix Halo validation run (issue #10 of this repository): clean HIP build, doctor,
# kernel and layer tests, token comparison against the official implementation,
# bench short check, serve smoke, and an optional Docker smoke. Every step runs
# even if an earlier one failed (a failed build skips the rest with a note), and
# the full output lands in logs/ under the output directory. Paste report.md,
# plus the raw files it names, on issue #10. Updating docs/strix-halo.md with
# the measured numbers stays a manual step after this run.
#
# Usage: scripts/validate_halo.sh [options]
#   --model DIR        checkpoint directory
#                      (default: $STBL_OFFICIAL or ~/models/DeepSeek-V4.1-Flash-1017)
#   --out DIR          output directory (default: validation-<timestamp>)
#   --prompt TEXT      token-comparison prompt (default: "The capital of France is")
#   --tokens N         generated tokens for the comparison (default: 32)
#   --bench-tokens N   bench per-turn token cap (default: 512)
#   --port N           serve smoke port (default: 8008)
#   --system           use python3/stblarge from PATH (no .venv creation)
#   --skip-build       reuse the existing library and venv
#   --skip-compare     skip the token comparison step
#   --skip-bench       skip the bench short check
#   --skip-serve       skip the serve smoke
#   --docker           also build Dockerfile.hip and smoke its entrypoint
#   --dry-run          print every command that would run, execute none of them
#                      (the machine block is still collected)
# Exit status: 0 = every executed step passed, 1 = a step failed, 2 = preflight failed.
set -u

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT" || exit 2

# HIP prefill runs the exact GEMV path unless the operator forces layerwise
# (which throws from the stub); pin the default so an inherited environment
# cannot silently change what the comparison measures.
export STBL_PREFILL_LAYERWISE=${STBL_PREFILL_LAYERWISE:-0}

MODEL=${STBL_OFFICIAL:-$HOME/models/DeepSeek-V4.1-Flash-1017}
OUT=""
PROMPT="The capital of France is"
TOKENS=32
BENCH_TOKENS=512
PORT=8008
SYSTEM=0
DRY=0
DOCKER_STEP=0
SKIP_BUILD=0
SKIP_COMPARE=0
SKIP_BENCH=0
SKIP_SERVE=0

usage() { sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; }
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
        --skip-serve) SKIP_SERVE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[ -n "$OUT" ] || OUT="validation-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT/logs" || exit 2
REPORT="$OUT/report.md"
PLAN="$OUT/plan.txt"
SERVE_PID=""
FAIL=0
BUILD_OK=1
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
    if "$@" > "$logf" 2>&1; then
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

skip_step() {
    log "## $1"
    log "_Skipped: $2_"
    log ""
}

hipcc_bin() {
    if command -v hipcc >/dev/null 2>&1; then command -v hipcc
    elif [ -n "${ROCM_HOME:-}" ] && [ -x "$ROCM_HOME/bin/hipcc" ]; then printf '%s\n' "$ROCM_HOME/bin/hipcc"
    else return 1; fi
}
rocminfo_bin() {
    if command -v rocminfo >/dev/null 2>&1; then command -v rocminfo
    elif [ -n "${ROCM_HOME:-}" ] && [ -x "$ROCM_HOME/bin/rocminfo" ]; then printf '%s\n' "$ROCM_HOME/bin/rocminfo"
    elif [ -x "${ROCM_HOME:-/opt/rocm}/bin/rocminfo" ]; then printf '%s\n' "${ROCM_HOME:-/opt/rocm}/bin/rocminfo"
    else return 1; fi
}

# ---- machine block (issue #10 asks for it with every result) ----
log "# Strix Halo validation run"
log ""
log "- Date (UTC): $(date -u '+%Y-%m-%d %H:%M:%S')"
log "- Host: $(hostname 2>/dev/null)"
log "- Kernel: $(uname -r 2>/dev/null) ($(uname -s 2>/dev/null))"
log "- Page size: $(getconf PAGESIZE 2>/dev/null)"
if [ -r /proc/meminfo ]; then
    log "- MemAvailable: $(grep '^MemAvailable:' /proc/meminfo 2>/dev/null)"
fi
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
log "Note: the python steps need a ROCm torch build (it reports device \"cuda\" under HIP)."
log "The default pip torch wheel is a CUDA build and will fail on gfx1151; install torch"
log "from the ROCm wheel index for your ROCm version (into .venv, or re-run with --system)."
log ""

# ---- preflight ----
if [ "$SKIP_BUILD" = 0 ]; then
    if [ -z "$HIPCC" ]; then
        if [ "$DRY" = 1 ]; then
            log "_Preflight warning: hipcc not found; a real run stops here (exit 2)._"
            log ""
        else
            log "## preflight"
            log "Result: FAIL — hipcc not found on PATH or in \$ROCM_HOME/bin. Install ROCm for gfx1151, then re-run."
            exit 2
        fi
    fi
fi

# ---- 1. build ----
if [ "$SKIP_BUILD" = 1 ]; then
    skip_step build "--skip-build given"
    BUILD_OK=1
else
    run_step_soft build-clean make -C stbl GPU_BACKEND=hip clean || true
    if run_step build-lib make -C stbl GPU_BACKEND=hip; then
        BUILD_OK=1
    else
        BUILD_OK=0
    fi
    if [ "$BUILD_OK" = 1 ] && [ "$DRY" = 0 ] && [ ! -f stbl/libstbl.so ]; then
        log "_Build reported success but stbl/libstbl.so is missing._"
        BUILD_OK=0
        FAIL=1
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
        if run_step venv bash -c 'python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"'; then
            PY=.venv/bin/python3
            STBLARGE=.venv/bin/stblarge
        fi
    else
        skip_step venv "build failed"
    fi
fi
log "python: $PY"
log "stblarge: $STBLARGE"
log ""

needs_build() {
    if [ "$BUILD_OK" = 0 ]; then
        skip_step "$1" "build failed; fix the build-lib log first"
        return 1
    fi
    return 0
}

# ---- 2. doctor (soft: a warnings verdict exits 1 but is report data, not a port failure) ----
if needs_build doctor; then
    run_step_soft doctor "$STBLARGE" doctor || true
    run_step_soft doctor-json "$STBLARGE" doctor "$MODEL" --json || true
fi

# ---- 3. kernel and layer tests ----
# STBL_TEST_HIP=1 makes test_qwen_nvfp4.py count the HIP load gate instead of
# only reporting it; STBL_OFFICIAL points the checkpoint-reading tests at --model.
for t in test_kernels test_layers test_qwen_ops test_qwen_nvfp4 test_glm_ops test_hy4_ops; do
    if needs_build "$t"; then
        run_step "$t" env STBL_TEST_HIP=1 STBL_OFFICIAL="$MODEL" "$PY" "stbl/$t.py" || true
    fi
done

# ---- 4. token comparison: branch vs official, official self-comparison ----
if [ "$SKIP_COMPARE" = 1 ]; then
    skip_step compare "--skip-compare given"
elif needs_build compare; then
    run_step compare-branch "$PY" stbl/run.py "$OUT/branch.npz" --prompt "$PROMPT" --tokens "$TOKENS" --model "$MODEL" || true
    run_step compare-ref-a env STBL_OFFICIAL="$MODEL" "$PY" ref/run_ref.py "$OUT/ref-a.pt" --prompt "$PROMPT" --tokens "$TOKENS" || true
    run_step compare-ref-b env STBL_OFFICIAL="$MODEL" "$PY" ref/run_ref.py "$OUT/ref-b.pt" --prompt "$PROMPT" --tokens "$TOKENS" || true
    run_step compare-self "$PY" scripts/compare.py "$OUT/ref-a.pt" "$OUT/ref-b.pt" || true
    run_step compare-branch-vs-ref "$PY" scripts/compare.py "$OUT/ref-a.pt" "$OUT/branch.npz" || true
    # compare.py exits 0 even when tokens diverge (it prints the first
    # difference); promote a divergence to a failed step so the exit status
    # and the summary cannot claim a pass over different tokens.
    for cstep in compare-self compare-branch-vs-ref; do
        if grep -q "first difference at token" "$OUT/logs/$cstep.log" 2>/dev/null; then
            log "Result override for $cstep: FAIL — tokens diverge (see logs/$cstep.log)."
            FAIL=1
        fi
    done
fi

# ---- 5. bench short check: two samples at the cap, twice ----
if [ "$SKIP_BENCH" = 1 ]; then
    skip_step bench "--skip-bench given"
elif needs_build bench; then
    if run_step bench-fetch "$PY" scripts/bench_suite.py fetch; then
        run_step_soft bench-build "$PY" scripts/bench_suite.py build --model "$MODEL" || true
        for run_no in 1 2; do
            for sample in c-hashtable en-story; do
                run_step "bench${run_no}-$sample" "$PY" scripts/bench_suite.py run --tokens "$BENCH_TOKENS" --model "$MODEL" "$OUT/bench$run_no" "$sample" || true
            done
            run_step "bench${run_no}-summary" "$PY" scripts/bench_suite.py summary "$OUT/bench$run_no" || true
        done
    else
        skip_step bench-runs "bench-fetch failed (samples could not be prepared)"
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

# ---- 7. Docker smoke (opt-in) ----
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
elif [ "$FAIL" = 0 ]; then
    log "All executed steps passed. Paste this report on issue #10, then update"
    log "docs/strix-halo.md (Validation status) with the measured numbers."
else
    log "One or more steps failed; see the Result lines above and logs/. Paste this"
    log "report on issue #10 with the first differing element for each failure."
fi
log "Outputs: $OUT (report.md, logs/, branch.npz, ref-a.pt, ref-b.pt, bench1/, bench2/)"
exit "$FAIL"

