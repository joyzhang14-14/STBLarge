#!/bin/bash
# STBLarge on two machines: a head (the server; it holds the checkpoint) and an expert worker. Run it on the worker
# machine, which must reach the head by ssh with key authentication.
#
#   cluster.sh start     file server + worker + head server; waits until the API answers
#   cluster.sh stop      stops all three and reports both machines' memory
#   cluster.sh status    what runs, memory on both machines, the API's health
#   cluster.sh resplit   rebuild the worker's expert share from the usage recorded while serving (takes effect at the next start)
#
# Required (environment, or a file named by CLUSTER_ENV that sets them):
#   HEAD              the head's ssh name
#   HEAD_ADDR         the head's address(es) on the fast link, comma separated (the file server listens on each)
#   WORKER_ADDR       this machine's address on the fast link
#   HEAD_MODEL_DIR    the checkpoint's directory on the head
#   WORKER_MODEL_DIR  the checkpoint here: a full copy, or a skeleton (make_skeleton.py) when the experts come over the link
# Optional: MODEL (the id the server answers to, deepseek-ai/DeepSeek-V4.1-Flash-1017), HEAD_REPO (this checkout's path, on
# the head), HEAD_STATE (~/.stblarge-cluster on the head), WORK (~/.stblarge-cluster here: the split's lists), CTX (262144),
# PORT (8008), API_HOST (127.0.0.1: the address the server listens on; 0.0.0.0 opens it to every network the head is on, so
# set API_KEY with it), API_KEY (none: the key every request must carry), SESSION_GIB (6), WORKER_HEADROOM (20 GiB left free here), SHARE (0.45: the worker's share of expert uses, for
# resplit), PF_FAST (0: exact, the default; 2: fast dense prefill, not bit for bit), PREFILL_MAX (32768: the most prompt tokens prefilled in
# one pass; 16384 is the engine's default).
[ -n "$CLUSTER_ENV" ] && . "$CLUSTER_ENV"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
for v in HEAD HEAD_ADDR WORKER_ADDR HEAD_MODEL_DIR WORKER_MODEL_DIR; do [ -n "${!v}" ] || { echo "cluster.sh: set $v (see the header)"; exit 2; }; done
HEAD_REPO=${HEAD_REPO:-$REPO}; HEAD_STATE=${HEAD_STATE:-'$HOME/.stblarge-cluster'}; WORK=${WORK:-$HOME/.stblarge-cluster}
CTX=${CTX:-262144}; PORT=${PORT:-8008}; SESSION_GIB=${SESSION_GIB:-6}; API_HOST=${API_HOST:-127.0.0.1}
PREFILL_MAX=${PREFILL_MAX:-32768}; PF_SLOTS=$((260 * PREFILL_MAX / 16384))  # both machines must agree; the worker frees slots for the pass's buffers
MODEL=${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}
NET=$(echo "$HEAD_ADDR" | sed 's/,/:18800,/g'):18800
head() { ssh -o BatchMode=yes -o ConnectTimeout=10 $HEAD "$@"; }
mem() { free -g | awk 'NR==2{print $7}'; }

stop() {
  head 'systemctl --user stop stbl-serve.service 2>/dev/null; systemctl --user stop stbl-expertd.service 2>/dev/null; systemctl --user reset-failed "stbl-*" 2>/dev/null; true'
  systemctl --user stop stbl-worker.service 2>/dev/null; systemctl --user reset-failed 'stbl-*' 2>/dev/null
  sleep 3
}
status() {
  echo "worker: $(systemctl --user is-active stbl-worker.service 2>/dev/null); $(mem) GiB available; GPU processes $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  head "echo \"head:   server \$(systemctl --user is-active stbl-serve.service 2>/dev/null), file server \$(systemctl --user is-active stbl-expertd.service 2>/dev/null); \$(free -g | awk 'NR==2{print \$7}') GiB available; GPU processes \$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)\"; echo \"API:    \$(curl -s -m 3 localhost:$PORT/health || echo 'not answering') (http://$HEAD:$PORT/v1, model $MODEL)\""
}
case "${1:-status}" in
start)
  if head "curl -sf -m 3 localhost:$PORT/health >/dev/null"; then echo "already serving on $HEAD:$PORT (cluster.sh stop first)"; exit 1; fi
  stop
  cmp <(md5sum < $REPO/stbl/libstbl.so) <(head "md5sum < $HEAD_REPO/stbl/libstbl.so") >/dev/null || { echo "the two machines hold different engine libraries: build or copy $REPO/stbl/libstbl.so on both"; exit 1; }
  head "systemd-run --user --quiet --unit=stbl-expertd --description='STBLarge expert file server' -p LimitNOFILE=65536 $HEAD_REPO/scripts/cluster/expertd $HEAD_MODEL_DIR ${NET//,/ }" || exit 1
  sleep 1
  K=$WORK/worker_keys.json
  t0=$(date "+%Y-%m-%d %H:%M:%S")  # only this start's log lines count below
  systemd-run --user --quiet --unit=stbl-worker --description="STBLarge expert worker" -p LimitMEMLOCK=infinity \
    --setenv=WORKER_NET=$NET --setenv=STBL_CACHE_HEADROOM_GIB=${WORKER_HEADROOM:-20} --setenv=STBL_PREFILL_MAX=$PREFILL_MAX --setenv=WORKER_PF_SLOTS=$PF_SLOTS $([ -f $K ] && echo --setenv=WORKER_KEYS=$K) \
    -p WorkingDirectory=$REPO $REPO/.venv/bin/python scripts/cluster/worker.py $WORKER_MODEL_DIR $REPO/stbl/libstbl.so $WORKER_ADDR 18700 || exit 1
  for i in $(seq 180); do journalctl --user -u stbl-worker.service --no-pager --since "$t0" | grep -q "listening on" && break; systemctl --user is-active -q stbl-worker.service || break; sleep 1; done
  journalctl --user -u stbl-worker.service --no-pager --since "$t0" | grep -E "worker: [0-9]|listening|rror|worker: .*(failed|stopped)" | sed 's/^.*python\[[0-9]*\]: /  /'
  systemctl --user is-active -q stbl-worker.service || { echo "the worker did not start"; stop; exit 1; }
  # the head's cache: its last run's manifest, or (first run after a split) the split's own list of its most used experts
  head "mkdir -p $HEAD_STATE"
  [ -f $WORK/head_warm.json ] && scp -q $WORK/head_warm.json $HEAD:$(head "echo $HEAD_STATE")/head_warm.json
  head "cd $HEAD_STATE; if [ ! -f cache-manifest.json ] && [ -f head_warm.json ]; then python3 -I -c 'import json,sys; json.dump({\"model\": sys.argv[1], \"time\": 0, \"keys\": json.load(open(\"head_warm.json\"))}, open(\"cache-manifest.json\", \"w\"))' $MODEL; fi
    systemd-run --user --quiet --unit=stbl-serve --description='STBLarge head server' -p LimitMEMLOCK=infinity --setenv=STBL_CLUSTER_WORKER=$WORKER_ADDR:18700 --setenv=STBL_PF_FAST=${PF_FAST:-0} --setenv=STBL_PREFILL_MAX=$PREFILL_MAX --setenv=STBL_USAGE_FILE=$HEAD_STATE/usage.bin -p WorkingDirectory=$HEAD_REPO $HEAD_REPO/.venv/bin/stblarge serve $MODEL --no-download --host $API_HOST ${API_KEY:+--api-key $API_KEY} --port $PORT --ctx $CTX --session-budget-gib $SESSION_GIB --state-dir $HEAD_STATE" || { stop; exit 1; }
  for i in $(seq 120); do head "curl -sf -m 3 localhost:$PORT/health >/dev/null" && break; sleep 2; done
  head "journalctl --user -u stbl-serve.service --no-pager --since '$t0' | grep -E 'expert cache|cluster:|listening|rror' | sed 's/^.*stblarge\[[0-9]*\]: /  /' | cut -c1-200"
  status ;;
stop)
  stop; status ;;
status)
  status ;;
resplit)
  mkdir -p $WORK && scp -q $HEAD:$(head "echo $HEAD_STATE")/usage.bin $WORK/usage-served.bin || { echo "no usage recorded yet (it is written when the server stops)"; exit 1; }
  python3 -I $REPO/scripts/cluster/split.py $WORK $WORK/usage-served.bin --model $WORKER_MODEL_DIR --share ${SHARE:-0.45} && head "rm -f $HEAD_STATE/cache-manifest.json" && echo "new split written; it takes effect at the next: cluster.sh start" ;;
*) echo "usage: cluster.sh start|stop|status|resplit" ;;
esac
