#!/bin/bash
# One command to set up and run DeepSeek-V4.1-Flash-1214 on an Apple silicon Mac with 128 GB of memory:
#
#   curl -fsSL https://raw.githubusercontent.com/joyzhang14-14/STBLarge/main/scripts/mac-setup.sh | bash
#
# It checks the Mac, installs uv if it is missing, clones and builds the engine, downloads the checkpoint (510 GB,
# resumes if cut off), writes the packed copy of the experts (296 GB), and starts a chat. Every step is skipped
# when it is already done, so after an interruption run the same command again.
#
# Settings (environment variables):
#   STBL_DIR        where the code goes            (default: this checkout, if run from one; else ~/STBLarge)
#   STBL_MODEL_DIR  where the checkpoint goes      (default: ~/models/DeepSeek-V4.1-Flash-1214)
#   STBL_NO_RUN=1   set up only, do not start the chat
#   STBL_DRY_RUN=1  check the Mac and say what would be downloaded and written; change nothing
#   STBL_REPO, STBL_BRANCH  what is cloned (default: this repository's main)
set -euo pipefail

REPO=${STBL_REPO:-https://github.com/joyzhang14-14/STBLarge.git}
BRANCH=${STBL_BRANCH:-main}
MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214
REV=1589ebaad349c28fa53ee02584ff0b48c1728522
MODEL_DIR=${STBL_MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214}
PACK_DIR=$MODEL_DIR.mac-experts
PACK_GB=296
NGROUPS=43
DRY=${STBL_DRY_RUN:-0}

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[31mSetup stopped: %s\033[0m\n' "$*" >&2; exit 1; }
free_gb() { local d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; df -k "$d" | awk 'NR==2 {printf "%d", $4 / 1e6}'; }

# ---- 1. the Mac --------------------------------------------------------------------------------------------------
say "Checking this Mac"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || fail "this needs a Mac with Apple silicon (M1 or later)."
mem_gb=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
[ "$mem_gb" -ge 120 ] || fail "this needs 128 GB of memory; this Mac has $mem_gb GB."
echo "Apple silicon, $mem_gb GB of memory: OK"
xcode-select -p >/dev/null 2>&1 || fail "the Xcode command line tools are missing. Install Xcode 26 from the App Store, open it once, then run this again."
if ! echo 'int main(){return 0;}' | xcrun clang++ -x c++ - -o /dev/null >/dev/null 2>&1; then
  if xcodebuild -license check >/dev/null 2>&1; then fail "the C++ compiler does not work (xcrun clang++). Check that Xcode 26 is installed."
  else fail "the Xcode licence is not accepted. Run: sudo xcodebuild -license accept"; fi
fi
echo "Xcode compiler: OK"
command -v git >/dev/null || fail "git is missing. Install Xcode 26, then run this again."

# ---- 2. uv ---------------------------------------------------------------------------------------------------------
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null; then
  say "Installing uv (the Python package manager)"
  [ "$DRY" = 1 ] && echo "(dry run: would install uv from astral.sh)" || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# ---- 3. the code ---------------------------------------------------------------------------------------------------
here=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." 2>/dev/null && pwd || true)
if [ -z "${STBL_DIR:-}" ] && [ -n "$here" ] && [ -f "$here/stbl/mac/Makefile" ]; then STBL_DIR=$here; fi
STBL_DIR=${STBL_DIR:-$HOME/STBLarge}
if [ ! -f "$STBL_DIR/stbl/mac/Makefile" ]; then
  say "Downloading the code to $STBL_DIR"
  [ "$DRY" = 1 ] && echo "(dry run: would clone $REPO, branch $BRANCH)" || git clone --branch "$BRANCH" "$REPO" "$STBL_DIR"
fi

# ---- 4. disk space -------------------------------------------------------------------------------------------------
say "Checking disk space"
# packed already? Checked by the pack tool once it is built (step 7); here, before the build, all group files present counts
pack_check() { [ -d "$PACK_DIR" ] && "$STBL_DIR/stbl/build/mac/experts/pack" --check --out "$PACK_DIR" 2>/dev/null | grep -q "^$NGROUPS group files, 0 bad"; }
pack_seen=0
if [ -x "$STBL_DIR/stbl/build/mac/experts/pack" ]; then pack_check && pack_seen=1
elif [ "$(ls "$PACK_DIR"/group-*.bin 2>/dev/null | wc -l | tr -d ' ')" = "$NGROUPS" ]; then pack_seen=1; fi
need_pack_gb=$(( pack_seen ? 0 : PACK_GB ))
# the download's size in MB: what is not on disk yet (needs the Python environment; before it exists, assume all of it).
# With files already there this checks their hashes, about a minute.
dl_size() {
  [ -x "$STBL_DIR/.venv/bin/python" ] && [ -d "$MODEL_DIR" ] || { echo 510000; return; }
  echo "Checking which checkpoint files are already on disk (about a minute)" >&2
  "$STBL_DIR/.venv/bin/python" - "$MODEL" "$REV" "$MODEL_DIR" <<'EOF' 2>/dev/null || echo 510000
import sys
from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars
disable_progress_bars()
files = snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], dry_run=True)
print(int(sum(f.file_size for f in files if f.will_download) / 1e6 + 0.999))
EOF
}
dl_left_mb=$(dl_size)
dl_left_gb=$(( (dl_left_mb + 999) / 1000 ))
need_gb=$(( dl_left_gb + need_pack_gb + 10 ))
have_gb=$(free_gb "$MODEL_DIR")
echo "To download: $dl_left_mb MB. Packed experts to write: $need_pack_gb GB. Free on that disk: $have_gb GB."
[ "$have_gb" -ge "$need_gb" ] || fail "not enough free disk space: this needs $need_gb GB free where the model goes ($MODEL_DIR), and there is $have_gb GB. Free some space, or set STBL_MODEL_DIR to a disk with more room (an external SSD will be slow)."

if [ "$DRY" = 1 ]; then say "Dry run: the Mac is ready; nothing was changed"; exit 0; fi

# ---- 5. build ------------------------------------------------------------------------------------------------------
cd "$STBL_DIR"
say "Setting up Python and building the engine (a few minutes the first time)"
[ -x .venv/bin/python ] || uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -q -e .
make -C stbl/mac -j"$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 8)" >/dev/null || make -C stbl/mac
make -C stbl/mac/experts pack >/dev/null
echo "Built stbl/libstbl.dylib"

# ---- 6. the checkpoint ---------------------------------------------------------------------------------------------
dl_left_mb=$(dl_size); dl_left_gb=$(( (dl_left_mb + 999) / 1000 ))  # now with the Python environment
if [ "$dl_left_mb" -gt 0 ]; then
  if [ "$dl_left_mb" -gt 10000 ]; then say "Downloading the checkpoint to $MODEL_DIR ($dl_left_gb GB; this takes hours, and resumes if cut off)"
  else say "Downloading the checkpoint's missing small files ($dl_left_mb MB)"; fi
  mkdir -p "$MODEL_DIR"
  .venv/bin/python - "$MODEL" "$REV" "$MODEL_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])
EOF
else
  say "The checkpoint is already downloaded"
fi

# ---- 7. the packed experts -----------------------------------------------------------------------------------------
if pack_check; then
  say "The packed experts are already written"
else
  say "Writing the packed experts to $PACK_DIR ($PACK_GB GB, a few minutes)"
  stbl/build/mac/experts/pack --dir "$MODEL_DIR" --out "$PACK_DIR" --rev "$REV"
  stbl/build/mac/experts/pack --check --out "$PACK_DIR" | tail -1 | grep -q "^$NGROUPS group files, 0 bad" ||
    fail "the packed experts did not check out. Delete $PACK_DIR and run this again."
fi

# ---- 8. run --------------------------------------------------------------------------------------------------------
say "Ready"
cat <<EOF
Chat in the terminal:   cd $STBL_DIR && .venv/bin/stblarge run $MODEL_DIR
HTTP API on port 8008:  cd $STBL_DIR && .venv/bin/stblarge serve $MODEL_DIR
Close other large apps first: the model uses about 90 GiB of memory.
EOF
[ "${STBL_NO_RUN:-0}" = 1 ] && exit 0
say "Starting a chat (the first answer takes a while as the cache fills; /? lists commands, Ctrl-D quits)"
exec .venv/bin/stblarge run "$MODEL_DIR" </dev/tty
