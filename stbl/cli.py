"""stblarge: one command for the server and for chatting in the terminal (installed by `pip install -e .`).

  stblarge serve [MODEL] [--host H] [--port P] [--reserve GIB] [--ctx N] [other serve.py options]
  stblarge run   [MODEL] [-p PROMPT] [-n N] [--reserve GIB] [--ctx N] [--system TEXT] [--think]
  stblarge convert [MODEL] [--revision REV]
  stblarge ent-convert [MODEL] [--out DIR] [--threads N] [--min-free-gb G]
  stblarge f12-convert [MODEL] [--out DIR] [--threads N] [--min-free-gb G]
  stblarge entx-convert [MODEL] [--src DIR] [--out DIR] [--threads N] [--min-free-gb G]

MODEL is a local checkpoint directory or a Hugging Face repo id (downloaded into the Hugging Face cache on first use, as
`vllm serve` does); without it, STBL_OFFICIAL or the default model's directory (model_registry.py: ~/models/DeepSeek-V4.1-Flash-1017). `run` without -p is an interactive
chat (/quit or Ctrl+D ends it). `serve` and `run` use the engine as serve.py does: greedy, with the DSpark draft head. `convert` makes,
once, every copy the model's recipe lists (its model.json, "convert"), beside the checkpoint where the engine looks for them.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def resolve(model, revision=None):
    """(checkpoint directory, served name): a local directory as is; a repo id is fetched into the Hugging Face cache."""
    import run
    if model is None:
        return run.CKPT, None
    path = os.path.expanduser(model)
    if os.path.isdir(path) or model.startswith((".", "/", "~")) or model.count("/") != 1:
        return path, None
    from huggingface_hub import errors, snapshot_download
    import model_registry
    repos = [v["repo"] for v in model_registry.MODELS.values()]
    offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE")
    try:
        if model not in repos:  # another repo: its config.json says whether it runs here, before its weights are fetched
            from huggingface_hub import hf_hub_download
            model_registry.model_type(os.path.dirname(hf_hub_download(model, "config.json", revision=revision)))
        try:
            have = snapshot_download(model, revision=revision, local_files_only=True)
        except (errors.LocalEntryNotFoundError, errors.HFValidationError):
            have = None
        if have:
            print(f"stblarge: using the local copy of {model} at {have}", file=sys.stderr, flush=True)
        elif not offline:
            size = next((v["download"] for v in model_registry.MODELS.values() if v["repo"] == model), "all of its weights")
            print(f"stblarge: fetching {model} from Hugging Face ({size} the first time; a rerun resumes)", file=sys.stderr, flush=True)
        return snapshot_download(model, revision=revision), model
    except KeyboardInterrupt:
        print(f"\nstblarge: stopped (Ctrl+C); the same command again resumes the download of {model}", file=sys.stderr)
        sys.exit(130)
    except Exception as e:  # noqa: BLE001  (huggingface_hub's errors, said in one line)
        if isinstance(e, errors.HFValidationError):
            why = "is neither a directory here nor a valid Hugging Face repo id"
        elif isinstance(e, errors.GatedRepoError):
            why = "is a gated repo on Hugging Face: ask for access on its page and log in (hf auth login)"
        elif isinstance(e, errors.RepositoryNotFoundError):
            why = "is not a repo on Hugging Face (check the name)"
        elif isinstance(e, errors.RevisionNotFoundError):
            why = f"has no revision {revision!r} on Hugging Face"
        elif isinstance(e, errors.LocalEntryNotFoundError):
            part = isinstance(e, getattr(errors, "IncompleteSnapshotError", ()))  # a download that stopped part of the way
            why = (f"is {'only partly' if part else 'not'} in the local Hugging Face cache, and "
                   + ("HF_HUB_OFFLINE is set" if offline else "Hugging Face cannot be reached (check the network)"))
            if model not in repos:
                why += f"; it is also not one of the models here ({', '.join(repos)}): check the name"
        elif isinstance(e, errors.EntryNotFoundError):
            why = "has no config.json on Hugging Face: it is not a model this engine runs"
        else:
            why = f"could not be fetched from Hugging Face ({type(e).__name__}: {(str(e).strip().splitlines() or [''])[0]})"
        sys.exit(f"stblarge: {model} {why}")


def serve(argv):
    ap = argparse.ArgumentParser(prog="stblarge serve", add_help=False)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--revision")
    a, rest = ap.parse_known_args(argv)
    import serve as srv
    if "-h" in rest or "--help" in rest:  # before resolve: no download, no load
        print("usage: stblarge serve [MODEL] [--revision REV] [the serve.py options below]\n")
        sys.argv = ["stblarge serve", *rest]
        return srv.main()
    path, name = resolve(a.model, a.revision)
    if os.path.isfile(os.path.join(path, "config.json")):
        warn_copies(path, a.model, a.revision)
    sys.argv = ["stblarge serve", "--model", path, *(["--served-model-name", name] if name else []), *rest]
    srv.main()


CONVERTERS = {  # the derived expert stores (core/derived_store.cu): converter, directory suffix, switch, what it holds
    "f12": ("f12conv", ".f12", "STBL_F12", "The f12 form of a checkpoint's BF16 routed experts (stbl/f12conv.cpp)"),
    "ent": ("entconv", ".ent", "STBL_ENT", "The entropy-coded form of a checkpoint's FP8 routed experts (stbl/entconv.cpp)"),
}


def convert(kind, argv):
    exe_name, ext, sw, what = CONVERTERS[kind]
    prog = f"stblarge {kind}-convert"
    ap = argparse.ArgumentParser(prog=prog, description=f"{what} ({sw}), in a directory beside it by default.")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--out", help=f"output directory (default: the checkpoint directory + {ext}, what {sw}=1 reads and a load without {sw} looks for, on the recipes that default to it)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--min-free-gb", type=float, default=100, help="free space to keep besides the output (default 100)")
    a = ap.parse_args(argv)
    path, _ = resolve(a.model)
    import model_registry
    import run
    t = model_registry.model_type(run.use_model(path))
    pats = model_registry.MODELS[t].get("expert_tensors")
    if not pats:
        raise SystemExit(f"{prog}: {t} declares no expert_tensors in its model.json")
    exe = os.path.join(HERE, exe_name)
    if not os.path.isfile(exe):
        raise SystemExit(f"{prog}: {exe} is not built: make -C {HERE} {exe_name}")
    import subprocess
    tag = subprocess.run(["git", "-C", HERE, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = a.out or os.path.abspath(path).rstrip("/") + ext
    os.execv(exe, [exe, "--threads", str(a.threads), "--min-free-gb", str(a.min_free_gb), "--tag", tag or "unknown", "--model-type", t,
                   path, out, *pats])


def entx_convert(argv):
    ap = argparse.ArgumentParser(prog="stblarge entx-convert", description="The x64 layout of a checkpoint's STBL_ENT directory "
                                 "(stbl/entxconv.cpp), which STBL_GDEC and STBL_GDEC_P7 read; in a directory beside it by default.")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--src", help="the STBL_ENT directory it converts (default: the checkpoint directory + .ent, ent-convert's)")
    ap.add_argument("--out", help="output directory (default: the checkpoint directory + .entx64, what a GLM-5.3-Flash load without STBL_ENT looks for first)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--min-free-gb", type=float, default=100, help="free space to keep besides the output (default 100)")
    a = ap.parse_args(argv)
    path, _ = resolve(a.model)
    exe = os.path.join(HERE, "entxconv")
    if not os.path.isfile(exe):
        raise SystemExit(f"stblarge entx-convert: {exe} is not built: make -C {HERE} entxconv")
    base = os.path.abspath(path).rstrip("/")
    dest = a.out or base + ".entx64"
    cmd = [exe, "--layout", "x64", "--threads", str(a.threads), "--min-free-gb", str(a.min_free_gb), a.src or base + ".ent", dest]
    if os.environ.get("STBL_P7C_LAYOUT") == "10":
        import subprocess
        subprocess.run(cmd, check=True)
        index = [sys.executable, "-B", os.path.join(HERE,"kc10_index.py"), "--ckpt", base, "--x64", dest]
        if os.environ.get("STBL_P7C_INDEX_DIR"):
            index += ["--index-dir",os.environ["STBL_P7C_INDEX_DIR"]]
        os.execv(sys.executable,index)
    os.execv(exe,cmd)


def chat(argv):
    import run
    ap = argparse.ArgumentParser(prog="stblarge run")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--revision")
    ap.add_argument("-p", "--prompt", help="one prompt, print the answer and exit (default: interactive chat)")
    ap.add_argument("-n", "--max-tokens", type=int, default=4096, help="tokens per answer at most")
    mem = ap.add_mutually_exclusive_group()
    mem.add_argument("--reserve", type=run.reserve_arg, metavar="GIB",
                     help="GiB of memory left to other programs beyond the engine's own headroom (default 0: the largest expert cache)")
    mem.add_argument("--mode", choices=["turbo", "agent"], help="older form of --reserve: turbo = 0, agent = 11 less 4 KiB per position of ctx")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--system", default="", help="system prompt")
    ap.add_argument("--think", action="store_true", help="thinking mode (the reasoning is printed too)")
    ap.add_argument("--lib", default=os.path.join(HERE, "libstbl.so"))
    ap.add_argument("--state-dir", default=os.path.expanduser("~/.cache/stblarge"))
    a = ap.parse_args(argv)
    path, _ = resolve(a.model, a.revision)
    import serve as srv
    srv.CKPT = run.use_model(path)
    warn_copies(srv.CKPT, a.model, a.revision)
    srv.MODEL = os.path.basename(srv.CKPT.rstrip("/"))
    run.apply_reserve(a.reserve, a.mode, a.ctx)
    if a.prompt is None:  # the chat keeps its session between turns (2 GiB of host memory set aside); one prompt (-p) has no next turn
        os.environ.setdefault("STBL_CACHE_RESERVE_GIB", "2")
    eng = srv.Engine(argparse.Namespace(lib=a.lib, ctx=a.ctx, state_dir=a.state_dir, session_budget_gib=2.0,
                                        max_prefixes=8, prefix_min=64))
    think = "thinking" if a.think else "chat"
    msgs = [{"role": "system", "content": a.system}] if a.system else []

    def answer(text):
        msgs.append({"role": "user", "content": text})
        sm, shown = srv.Streamer(eng, think), set()

        def emit(out):
            for k, v in sm.deltas(out):
                if k == "reasoning_content" and k not in shown:
                    shown.add(k)
                    print("[thinking] ", end="")
                if k == "content" and "reasoning_content" in shown and k not in shown:
                    shown.add(k)
                    print("\n[answer] ", end="")
                print(v, end="", flush=True)
        out, st = eng.chat({"messages": msgs, "max_tokens": a.max_tokens, "thinking_mode": think}, "cli", emit)
        emit(out + ([] if out[-1] in eng.eos_ids else [eng.eos]))
        msg = eng.parse(out, think)
        print(flush=True)
        print(f"stblarge: {st['gen_tokens']} tokens, {st['decode_tok_s'] or 0} tok/s, prefill {st['prefill_tokens']} tokens "
              f"{st['prefill_s']} s", file=sys.stderr, flush=True)
        msgs.append({"role": "assistant", "content": msg.get("content") or "", **({"reasoning_content": msg["reasoning_content"]}
                                                                                  if msg.get("reasoning_content") else {})})

    if a.prompt is not None:
        answer(a.prompt)
    else:
        print("stblarge: chat (/quit or Ctrl+D to end)", file=sys.stderr)
        while True:
            try:
                text = input("> ")
            except EOFError:
                print()
                break
            if text.strip() == "/quit":
                break
            if text.strip():
                answer(text)
    eng.lib.stbl_close(eng.m)


# stblarge convert makes a model's copies from its recipe: model.json's "convert", the steps in order. A step:
#   name     what the messages call it
#   copy     its directory's suffix: <checkpoint directory><copy>, beside the checkpoint, where the engine looks for it
#   done     the manifest its converter writes last into that directory (the converter's own mark of a finished copy), or
#   check    a command that exits 0 when the copy is finished (and makes nothing)
#   format   the manifest's first line as this version's converter writes it
#   run      the command that makes it ({python}: this Python, {stbl}: this directory, {ckpt}: the checkpoint directory); run
#            again after a stop, it goes on from where it stopped
#   make     the stbl/Makefile targets it needs
#   gb       what the copy takes on the drive; need_gb: the free space its converter requires when it starts (what it will write
#            and the 100 GB its --min-free-gb keeps free)
#   switch   the environment variable(s) that point the engine elsewhere: set to anything but "1" (= the copy beside the
#            checkpoint), stblarge run / serve do not look for this copy and stblarge convert says the engine will not read it
#   until    an intermediate copy, needed only until the step of that name is done (then it can be deleted)
# A copy with a manifest counts as made only when it fits: its format line, the checkpoint's shard sizes its manifest names, and
# the sizes of the files it lists (stat only). One that does not is stale: convert names it and stops, and does not delete it.
def _fill(args, ckpt):
    return [x.replace("{python}", sys.executable).replace("{stbl}", HERE).replace("{ckpt}", ckpt) for x in args]


def _child_env():
    """The environment for the converters: STBL_P7C_LAYOUT=10 would make entx-convert build the kc10 index too (a later step)."""
    return {k: v for k, v in os.environ.items() if k != "STBL_P7C_LAYOUT"}


def _switches(step):
    sw = step.get("switch") or []
    return [sw] if isinstance(sw, str) else list(sw)


def _elsewhere(step):
    """The switches of the step set in this environment to something other than "1" (the copy beside the checkpoint)."""
    return [(v, os.environ[v]) for v in _switches(step) if os.environ.get(v) and os.environ[v] != "1"]


def _stale(step, ckpt):
    """Why the finished copy (its manifest there) does not fit this checkpoint or this version's format; None when it does."""
    d = ckpt + step["copy"]
    try:
        lines = open(os.path.join(d, step["done"]), errors="replace").read().splitlines()
    except OSError as e:
        return f"{step['done']}: {e.strerror}"

    def size(p):
        try:
            return os.stat(p).st_size
        except OSError:
            return None
    if step.get("format") and (not lines or lines[0] != step["format"]):
        return f"made in another format ({lines[0] if lines else 'an empty manifest'!r}; this version writes {step['format']!r})"
    kv, layers, shards = {}, [], []
    for ln in lines:
        w = ln.split()
        if len(w) >= 3 and w[0] == "shard":
            shards.append((w[1], w[2]))
        elif len(w) >= 3 and w[0] == "layer":
            layers.append(w[2])
        elif len(w) >= 2:
            kv.setdefault(w[0], w[1:])
    try:
        for name, n in shards:
            if size(os.path.join(ckpt, name)) != int(n):
                return f"made from another {name} than this checkpoint's (its size)"
        kind, total, want = lines[0].split()[0], kv.get("total", []), {}
        if kind == "stbl-f12":
            e, xb = int(kv["experts"][0]), int(kv["expert_bytes"][0])
            want = {**{f: e * xb for f in layers}, "exc.bin": 2 * int(total[2]), "index.bin": len(layers) * e * int(kv["blocks"][0]) * 16}
        elif kind in ("stbl-ent", "stbl-entx"):
            e, st = int(kv["experts"][0]), int(kv["expert_stride"][0])
            want = {**{f: e * st for f in layers}, "index.bin": len(layers) * e * int(kv["pieces"][0]) * 16,
                    "tables.bin": len(layers) * int(kv["segs"][0]) * 16}
        elif kind == "stbl-f12res":
            want = {"res.bin": int(total[2])}
    except (KeyError, IndexError, ValueError):
        return f"{step['done']} unreadable"
    for f, n in want.items():
        got = size(os.path.join(d, f))
        if got != n:
            return f"{f} {'missing' if got is None else f'is {got} bytes, its manifest says {n}'}"
    return None


def copy_state(step, ckpt):
    """("done" | "to do" | "stale", why)."""
    if "check" in step:
        import subprocess
        r = subprocess.run(_fill(step["check"], ckpt), capture_output=True, text=True, env=_child_env())
        return ("done", "") if r.returncode == 0 else ("to do", ((r.stdout + r.stderr).strip().splitlines() or [""])[0])
    if not os.path.isfile(os.path.join(ckpt + step["copy"], step["done"])):
        return "to do", ""
    why = _stale(step, ckpt)
    return ("stale", why) if why else ("done", "")


def copies_state(ckpt, steps):
    """[(step, state, why)], state "done", "to do", "stale" or "not needed" (an intermediate copy whose later step is done)."""
    st = {s["name"]: copy_state(s, ckpt) for s in steps}
    return [(s, "not needed", "") if st.get(s.get("until"), ("",))[0] == "done" else (s, *st[s["name"]]) for s in steps]


def disk_bytes(path):
    """What the files under path take on the drive (the blocks allocated, as du counts a sparse file)."""
    n = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_blocks * 512
            except OSError:
                pass
    return n


def space_gb(todo):
    """(free space needed, what the copies take): each converter's requirement when it starts, after the copies before it."""
    need = made = 0.0
    for s in todo:
        need, made = max(need, made + s["need_gb"]), made + s["gb"]
    return need, made


def again(sub, model, revision):
    import shlex
    return " ".join(["stblarge", sub, *([shlex.quote(model)] if model else []), *(["--revision", shlex.quote(revision)] if revision else [])])


STALE_HINT = "this is an old or incomplete copy: move that directory away (or delete it), and stblarge convert makes it again"


def warn_copies(path, model, revision):
    """Before a load: a box on stderr naming each copy of the model's recipe that is not made or is stale (the engine then reads the
    checkpoint's own weights, more slowly, or refuses the stale copy) and the command that makes them."""
    import model_registry
    steps = model_registry.MODELS[model_registry.model_type(path)].get("convert") or []
    ckpt = os.path.abspath(path).rstrip("/")
    bad = [(s, st, why) for s, st, why in copies_state(ckpt, steps) if st in ("to do", "stale") and not s.get("until") and not _elsewhere(s)]
    if bad:
        bar = "!" * 100
        print("\n".join([bar, "stblarge: this model has copies that make it faster, and these are not made yet or not usable:",
                         *[f"  {ckpt}{s['copy']} ({s['name']})" + (f": {why}; {STALE_HINT}" if st == "stale" else "") for s, st, why in bad],
                         "It runs from the checkpoint's own weights instead, more slowly. To make the copies (once):",
                         f"  {again('convert', model, revision)}", bar]), file=sys.stderr, flush=True)


def convert_model(argv):
    import fcntl
    import shlex
    import subprocess
    import model_registry
    ap = argparse.ArgumentParser(prog="stblarge convert", description="Makes every copy the model's recipe (stbl/models/<model_type>/"
                                 "model.json, \"convert\") lists, beside the checkpoint, where stblarge run finds them. A copy "
                                 "already made is skipped; a step that stopped goes on from where it stopped.")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id (as stblarge run takes it)")
    ap.add_argument("--revision")
    a = ap.parse_args(argv)

    def say(text):
        print(f"stblarge convert: {text}", flush=True)

    t = next((k for k, v in model_registry.MODELS.items() if v.get("repo") == a.model), None)
    if t and not model_registry.MODELS[t].get("convert"):  # a repo id with nothing to make: no download
        return say(f"{a.model} needs no copies: {again('run', a.model, a.revision)} reads its checkpoint as is")
    if t:  # a repo id: what the copies will need, before a download
        need, made = space_gb(model_registry.MODELS[t]["convert"])
        temp = sum(s["gb"] for s in model_registry.MODELS[t]["convert"] if s.get("until"))  # intermediate copies, deletable afterwards
        say(f"{a.model}: its copies take about {made - temp:.0f} GB beside the download"
            + (f" (and an intermediate copy of about {temp:.0f} GB that can be deleted afterwards)" if temp else "")
            + f" and need about {need:.0f} GB free while they are made")
    path, _ = resolve(a.model, a.revision)
    import run
    t = model_registry.model_type(run.use_model(path))  # a directory without config.json: the same hint as run and serve
    steps = model_registry.MODELS[t].get("convert")
    if not steps:
        return say(f"{t} needs no copies: {again('run', a.model, a.revision)} reads its checkpoint as is")
    ckpt = os.path.abspath(path).rstrip("/")
    lock = os.open(ckpt, os.O_RDONLY)  # held until the process ends; two converts of one model would write over each other
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        say(f"another stblarge convert is making this model's copies ({ckpt}): when it has finished, run {again('convert', a.model, a.revision)} again")
        sys.exit(8)
    state = copies_state(ckpt, steps)
    for s, st, why in state:
        say(f"{s['name']} ({ckpt}{s['copy']}): {st}" + (f": {why}" if st == "stale" else ""))
    stale = [(s, why) for s, st, why in state if st == "stale"]
    if stale:
        for s, why in stale:
            say(f"{ckpt}{s['copy']}: {STALE_HINT}")
        sys.exit(9)
    seen = set()
    for s, _, _ in state:
        for v, val in _elsewhere(s):
            if v not in seen:
                seen.add(v)
                say(f"{v}={val} is set here: with it the engine does not read the {s['name']} copy made beside the checkpoint")
    todo = [s for s, st, _ in state if st == "to do"]
    try:
        if todo:  # free space: the converters' requirements, less what is already written of the copies still to make
            kept = {ckpt + s["copy"] for s, st, _ in state if st != "to do"}
            have = sum(disk_bytes(d) for d in {ckpt + s["copy"] for s in todo} - kept) / 1e9
            need, made = space_gb(todo)
            sv = os.statvfs(os.path.dirname(ckpt))
            free = sv.f_bavail * sv.f_frsize / 1e9
            if free < need - have:
                say(f"needs about {need - have:.0f} GB free in {os.path.dirname(ckpt)} (the copies still to make take about "
                    f"{max(made - have, 0):.0f} GB, and the converters keep 100 GB free); {free:.0f} GB is free")
                sys.exit(3)
            say(f"{free:.0f} GB free, about {max(need - have, 0):.0f} GB needed")
            targets = list(dict.fromkeys(m for s in todo for m in s.get("make", [])))
            if targets and subprocess.run(["make", "-C", HERE, *targets]).returncode:
                say(f"make -C {HERE} {' '.join(targets)} failed")
                sys.exit(2)
            for s in todo:
                cmd, d = _fill(s["run"], ckpt), ckpt + s["copy"]
                say(f"{s['name']}: {shlex.join(cmd)}")
                rc = subprocess.run(cmd, env=_child_env()).returncode
                rc = 128 - rc if rc < 0 else rc  # killed by a signal: 128 + its number, as a shell reports it
                st, why = copy_state(s, ckpt)
                if rc == 0 and st == "done":
                    continue
                if rc == 0:
                    say(f"{s['name']} exited 0, but its copy does not check out ({st}{': ' + str(why) if why else ''})")
                elif rc == 3:
                    say(f"{s['name']}: not enough free space (its line above says how much it needs)")
                elif rc == 8:
                    say(f"{s['name']}: another run is converting into {d}: when it has finished, run {again('convert', a.model, a.revision)} again")
                else:
                    say(f"{s['name']} stopped (exit {rc}; the lines above say why). Running {again('convert', a.model, a.revision)} again skips "
                        f"the finished copies and goes on with this one from where it stopped; if it stops the same way again, move {d} away "
                        "(or delete it) and run it again: this copy is then made from the start")
                sys.exit(rc or 1)
    except KeyboardInterrupt:
        say(f"stopped (Ctrl+C). Running {again('convert', a.model, a.revision)} again goes on: the large copies from where they "
            "stopped, the small ones (a few GB) from the start")
        sys.exit(130)
    shown = set()
    for s, st, _ in copies_state(ckpt, steps):
        d = ckpt + s["copy"]
        if d in shown or not os.path.isdir(d):
            continue
        shown.add(d)
        size = f"{disk_bytes(d) / 1e9:.1f} GB"
        if st == "not needed":
            later = next(x for x in steps if x["name"] == s["until"])
            say(f"{d}: {size}; no longer read (the engine reads {ckpt}{later['copy']}): it can be deleted")
        else:
            say(f"{d}: {size}")
    say(f"all copies made: {again('run', a.model, a.revision)}")


def main():
    cmds = {"serve": serve, "run": chat, "convert": convert_model, "f12-convert": lambda a: convert("f12", a), "ent-convert": lambda a: convert("ent", a),
            "entx-convert": entx_convert}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        if len(sys.argv) > 1 and sys.argv[1] not in ("-h", "--help"):
            print(f"stblarge: no command {sys.argv[1]!r}: the commands are run, serve and convert", file=sys.stderr)
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    try:
        cmds[sys.argv[1]](sys.argv[2:])
    except KeyboardInterrupt:  # Ctrl+C outside the places that say more (a chat, a load): no traceback
        print(file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
