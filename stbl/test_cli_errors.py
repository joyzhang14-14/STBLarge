"""The stblarge command's error paths and messages, without a GPU, the engine or a network (python3 stbl/test_cli_errors.py).

Each case runs `python stbl/cli.py ...` (what the stblarge entry point runs) in a fresh process, in a temporary directory, with
HF_HUB_CACHE pointing at an empty or a small fake Hugging Face cache. An error must exit non-zero with one readable line on
stderr and no Python traceback. huggingface_hub's offline paths use the installed package when there is one (HF_HUB_OFFLINE=1,
or an endpoint on a closed local port); the answers only the Hub gives (a repo that does not exist, a gated repo, a missing
revision) and a download come from a stand-in package put first on PYTHONPATH (STUB_HF says what it does).
"""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CLI = os.path.join(HERE, "cli.py")
DS, HY, GLM = "deepseek-ai/DeepSeek-V4.1-Flash-1017", "tencent/Hy4-flash", "zai-org/GLM-5.3-Flash"
TMP = os.path.realpath(tempfile.mkdtemp(prefix="stbl-cli-"))  # left in place
FAILED = []

STUB = '''
import os, time
from . import errors
def snapshot_download(repo_id, revision=None, local_files_only=False, **kw):
    mode = os.environ.get("STUB_HF", "")
    if local_files_only:
        raise errors.LocalEntryNotFoundError("not cached")
    if mode == "sleep":
        time.sleep(60)
    if mode == "download":
        d = os.environ["STUB_HF_DIR"]
        os.makedirs(d, exist_ok=True)
        return d
    raise {"notfound": errors.RepositoryNotFoundError, "gated": errors.GatedRepoError,
           "revision": errors.RevisionNotFoundError}[mode]("from the stand-in Hub")
def hf_hub_download(repo_id, filename, revision=None, **kw):
    mode = os.environ.get("STUB_HF", "")
    if mode == "download":
        return os.path.join(os.environ["STUB_HF_DIR"], filename)
    raise {"notfound": errors.RepositoryNotFoundError, "gated": errors.GatedRepoError,
           "revision": errors.RevisionNotFoundError}[mode]("from the stand-in Hub")
'''
STUB_ERRORS = '''
class HfHubHTTPError(OSError): pass
class RepositoryNotFoundError(HfHubHTTPError): pass
class GatedRepoError(RepositoryNotFoundError): pass
class RevisionNotFoundError(HfHubHTTPError): pass
class EntryNotFoundError(Exception): pass
class LocalEntryNotFoundError(FileNotFoundError, EntryNotFoundError): pass
class HFValidationError(ValueError): pass
'''


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def model_dir(name, model_type):
    d = os.path.join(TMP, "models", name)
    write(os.path.join(d, "config.json"), json.dumps({"model_type": model_type}))
    return d


def fake_cache(root, repo, model_type):
    """A Hugging Face cache holding repo's snapshot (config.json only), as snapshot_download leaves it."""
    rev = "0123456789abcdef0123456789abcdef01234567"
    base = os.path.join(root, "models--" + repo.replace("/", "--"))
    write(os.path.join(base, "refs", "main"), rev)
    write(os.path.join(base, "snapshots", rev, "config.json"), json.dumps({"model_type": model_type}))
    return os.path.join(base, "snapshots", rev)


def busy_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s, s.getsockname()[1]


def stblarge(args, env=None, stub=None, timeout=120, interrupt_after=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "STBL_", "STUB_HF"))}
    e.update({"HF_HUB_CACHE": os.path.join(TMP, "hub-empty"), "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1", **(env or {})})
    if stub:
        e["PYTHONPATH"] = os.path.join(TMP, "stub")
        e["STUB_HF"] = stub
    p = subprocess.Popen([sys.executable, CLI, *args], cwd=TMP, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         stdin=subprocess.DEVNULL)
    if interrupt_after:
        time.sleep(interrupt_after)
        p.send_signal(signal.SIGINT)  # this child's own PID
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()  # by its PID
        out, err = p.communicate()
        err += "\n(timed out)"
    return p.returncode, out, err


def case(name, args, want_rc="nonzero", has=(), lacks=(), **kw):
    rc, out, err = stblarge(args, **kw)
    both = out + err
    problems = []
    if want_rc == "nonzero" and rc == 0 or want_rc != "nonzero" and rc != want_rc:
        problems.append(f"exit {rc} (want {want_rc})")
    if "Traceback" in both:
        problems.append("a traceback")
    lines = [ln for ln in err.splitlines() if ln.strip()]
    if want_rc == "nonzero" and not lines:
        problems.append("nothing on stderr")
    for s in has:
        if not re.search(s, both):
            problems.append(f"no {s!r}")
    for s in lacks:
        if re.search(s, both):
            problems.append(f"has {s!r}")
    print(f"{'ok  ' if not problems else 'FAIL'} {name}: exit {rc}; {lines[-1] if lines else ''}")
    if problems:
        FAILED.append(name)
        print("     " + "; ".join(problems) + "\n     stdout: " + out[-600:] + "\n     stderr: " + err[-1500:])


def readme_checks():
    """README (both languages), model.json and pyproject.toml agree."""
    en, zh = (open(os.path.join(ROOT, f)).read() for f in ("README.md", "README.zh-CN.md"))
    import model_registry
    for t, v in model_registry.MODELS.items():
        gb = re.fullmatch(r"about (\d+) GB", v["download"])
        name = v["repo"].split("/")[1]
        named = rf"\*\*(?:\[{re.escape(name)}\]\([^)]*\)|{re.escape(name)})\*\*"  # the name, linked to its page or not
        ok = bool(gb) and bool(re.search(named + rf" \({gb[1]} GB download[;)]", en)) and bool(re.search(named + rf"（下载 {gb[1]} GB[；）]", zh))
        print(f"{'ok  ' if ok else 'FAIL'} 5 download size of {t}: model.json {v['download']!r} in both READMEs")
        if not ok:
            FAILED.append(f"5 {t}")
    py = open(os.path.join(ROOT, "pyproject.toml")).read()
    desc = re.search(r'^description = "(.*)"', py, re.M)[1]
    ok = all(w in desc for w in ("DeepSeek-V4.1-Flash-1017", "Hy4-flash", "GLM-5.3-Flash", "DGX Spark", "SSD"))
    print(f"{'ok  ' if ok else 'FAIL'} 11 pyproject description names the three models: {desc!r}")
    if not ok:
        FAILED.append("11")
    for n, en_s, zh_s in [("7", "Hugging Face cache", "Hugging Face 缓存"), ("9", "made again", "重做"), ("12", "/quit", "/quit")]:
        ok = en_s in en and zh_s in zh
        print(f"{'ok  ' if ok else 'FAIL'} {n} README sentence in both languages ({en_s!r} / {zh_s!r})")
        if not ok:
            FAILED.append(n)


def main():
    sys.path.insert(0, HERE)
    write(os.path.join(TMP, "stub", "huggingface_hub", "__init__.py"), STUB)
    write(os.path.join(TMP, "stub", "huggingface_hub", "errors.py"), STUB_ERRORS)
    try:
        import huggingface_hub  # noqa: F401
        real_hub = True
    except ImportError:
        real_hub = False
    print(f"{TMP}; huggingface_hub installed: {real_hub}")
    missing = os.path.join(TMP, "no-such", "Hy4-flash")
    off = {"HF_HUB_OFFLINE": "1"}
    hub = None if real_hub else "notfound"  # without the package the offline cases cannot run as they would
    ds_dir = model_dir("DeepSeek-V4.1-Flash-1017", "deepseek_v41")
    sock, port = busy_port()

    # 1, 4: a directory that is not there (named like Hy4's: the hint names Hy4's repo, not DeepSeek's)
    hint = dict(has=[r'no model in .*Hy4-flash', r'README, "Use it"', HY], lacks=[r"Quick start", r"--model", DS, r"hf download"])
    case("1 convert DIR (missing)", ["convert", missing], **hint)
    case("4 run DIR (missing)", ["run", missing], **hint)
    case("4 serve DIR (missing)", ["serve", missing], **hint)
    case("4 run ./other (missing, unknown name: the three repos)", ["run", "./other"], has=[DS, HY, GLM], lacks=[r"Quick start", r"--model"])
    case("1 f12-convert DIR (missing)", ["f12-convert", missing], has=[r"no model in"])

    # 2: a repo id that is not cached, offline or with the Hub unreachable (the installed huggingface_hub)
    if real_hub:
        for sub in ("run", "serve", "convert"):
            case(f"2 {sub} misspelled repo, HF_HUB_OFFLINE=1", [sub, "tencent/Hy4-flsh"], env=off,
                 has=[r"HF_HUB_OFFLINE is set", r"not one of the models here", r"check the name"], lacks=[r"fetching"])
        case("2 run known repo, HF_HUB_OFFLINE=1, not cached", ["run", HY], env=off,
             has=[r"not in the local Hugging Face cache, and HF_HUB_OFFLINE"], lacks=[r"not one of the models"])
        case("2 run known repo, Hub unreachable, not cached", ["run", HY], env={"HF_ENDPOINT": "http://127.0.0.1:9"},
             has=[r"Hugging Face cannot be reached"], timeout=180)
    # 2: what only the Hub answers (the stand-in package)
    case("2 run repo that does not exist (Hub)", ["run", "tencent/Hy4-flsh"], stub="notfound", has=[r"is not a repo on Hugging Face"])
    case("2 convert repo that does not exist (Hub)", ["convert", "tencent/Hy4-flsh"], stub="notfound", has=[r"is not a repo on Hugging Face"])
    case("2 serve gated repo (Hub)", ["serve", "someone/gated"], stub="gated", has=[r"gated repo"])
    case("2 run --revision that does not exist (Hub)", ["run", HY, "--revision", "v9"], stub="revision", has=[r"has no revision 'v9'"])
    case("2 run Ctrl+C during a download", ["run", HY], stub="sleep", interrupt_after=3, want_rc=130,
         has=[r"stopped \(Ctrl\+C\)"], timeout=60)

    # 3: a port in use
    case("3 serve DIR on a port in use", ["serve", ds_dir, "--port", str(port)], has=[rf"cannot listen on 127.0.0.1:{port}: the port is in use",
                                                                                     r"--port N"])

    # 6: a repo already in the cache: no "fetching"; one that is not: "fetching" (then, here, the port in use stops it)
    if real_hub:
        cache = os.path.join(TMP, "hub-ds")
        snap = fake_cache(cache, DS, "deepseek_v41")
        for extra, name in (({}, "online"), (off, "HF_HUB_OFFLINE=1")):
            case(f"6 serve cached repo ({name}): local copy, no fetching", ["serve", DS, "--port", str(port)],
                 env={"HF_HUB_CACHE": cache, **extra, **({} if extra else {"HF_ENDPOINT": "http://127.0.0.1:9"})},
                 has=[re.escape(f"using the local copy of {DS} at {snap}"), r"port is in use"], lacks=[r"fetching"], timeout=180)
    case("6 serve repo not cached: fetching", ["serve", DS, "--port", str(port)], stub="download",
         env={"STUB_HF_DIR": ds_dir}, has=[r"fetching .* from Hugging Face \(about 510 GB", r"port is in use"], lacks=[r"local copy"])

    # 10: --help of a repo that is not cached: no download, no error
    case("10 serve REPO --help (not cached, offline)", ["serve", HY, "--help"], want_rc=0, env=off, stub=hub,
         has=[r"usage: stblarge serve", r"--port"], lacks=[r"fetching", r"local copy", r"not in the local"])
    case("10 run REPO --help", ["run", HY, "--help"], want_rc=0, env=off, stub=hub, has=[r"usage: stblarge run"], lacks=[r"fetching"])
    case("10 convert REPO --help", ["convert", HY, "--help"], want_rc=0, env=off, stub=hub, has=[r"usage: stblarge convert"],
         lacks=[r"fetching"])

    # others: a model this engine does not run, --reserve -1, an unknown command
    other = model_dir("Llama", "llama")
    case("other: run DIR of an unsupported model", ["run", other], has=[r"has no chat format here; supported"])
    case("other: convert DIR of an unsupported model", ["convert", other], has=[r"has no chat format here; supported"])
    case("other: run REPO of an unsupported model: said before its weights are fetched", ["run", "someone/llama"], stub="download",
         env={"STUB_HF_DIR": other}, has=[r"has no chat format here; supported"], lacks=[r"fetching"])
    case("other: serve REPO of a supported model under another name: fetched", ["serve", "someone/ds-copy", "--port", str(port)],
         stub="download", env={"STUB_HF_DIR": ds_dir}, has=[r"fetching someone/ds-copy from Hugging Face \(all of its weights", r"port is in use"])
    case("other: run --reserve -1", ["run", ds_dir, "--reserve", "-1"], has=[r"is not a number of GiB >= 0"])
    case("other: unknown command", ["chat"], has=[r"no command .chat.", r"stblarge serve"])
    sock.close()

    readme_checks()
    print(f"{len(FAILED)} failed" + (": " + ", ".join(FAILED) if FAILED else ""))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
