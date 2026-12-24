#!/bin/bash
# Starts / stops this worktree's server for tests/mac/serve/stress.py (the caller holds /tmp/dsv41-engine.lock).
#   server.sh start [PORT] [extra serve.py options...]   prints the server's PID once /health answers 200
#   server.sh stop PID                                    SIGTERM, then waits for the process to exit
# Environment: STBL_DSPARK (default 0: drafting off), STBL_MEM_CAP_GIB (default 90), LOG (default $TMPDIR/stbl-serve-PORT.log),
# STATE_DIR (default $TMPDIR/stbl-serve-state).
set -u
HERE=$(cd "$(dirname "$0")/../../.." && pwd)
cmd=$1
shift
case $cmd in
start)
    port=${1:-8123}
    shift || true
    log=${LOG:-${TMPDIR:-/tmp}/stbl-serve-$port.log}
    state=${STATE_DIR:-${TMPDIR:-/tmp}/stbl-serve-state}
    mkdir -p "$state"
    STBL_DSPARK=${STBL_DSPARK:-0} STBL_MEM_CAP_GIB=${STBL_MEM_CAP_GIB:-90} nohup "$HERE/.venv/bin/python" "$HERE/stbl/serve.py" \
        --model "$HOME/models/DeepSeek-V4.1-Flash-1214" --lib "${LIB:-$HERE/stbl/libstbl.dylib}" --port "$port" --state-dir "$state" \
        ${NO_WARM---no-warm} "$@" >"$log" 2>&1 &
    pid=$!
    for _ in $(seq 1 900); do
        if ! kill -0 $pid 2>/dev/null; then
            echo "server exited; see $log" >&2
            exit 1
        fi
        if curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health" 2>/dev/null | grep -q 200; then
            echo $pid
            exit 0
        fi
        sleep 1
    done
    echo "server not up after 900 s" >&2
    kill -TERM $pid
    exit 1
    ;;
stop)
    pid=$1
    kill -TERM "$pid" 2>/dev/null
    for _ in $(seq 1 300); do
        kill -0 "$pid" 2>/dev/null || exit 0
        sleep 1
    done
    echo "server $pid still running 300 s after SIGTERM" >&2
    exit 1
    ;;
esac
