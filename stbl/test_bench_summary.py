"""scripts/bench_suite.py summary on the host: no GPU, no model. Stand-in results of the 13 samples (the json `run` writes, the
fields summary reads):
  - all with a decode rate: the table and the means are, character for character, those of summary before samples without a
    rate were handled (kept here verbatim);
  - one sample without a rate (decode_tok_s null: a run of one token a turn, or whose first token was the end): summary and the
    command `bench_suite.py summary` finish (exit 0), the row shows no rate, the means leave the sample out and count the
    samples they average, and a line names it. The summary before the fix fails on it (TypeError), as the counter-example.
usage: python3 stbl/test_bench_summary.py   (exit 0 when all hold)"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
sys.path.insert(0, SCRIPTS)
import bench_suite  # noqa: E402

FAILS = []


def check(ok, what):
    print(("ok " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def old_summary(out):
    """bench_suite.summary before samples without a decode rate were handled, verbatim."""
    SUITE, CATS = bench_suite.SUITE, bench_suite.CATS
    rows = [json.load(open(f"{out}/{s['name']}.json")) for s in SUITE if os.path.exists(f"{out}/{s['name']}.json")]
    lines = ["| Sample | Category | Turns | Prefill tokens | Prefill s | Prefill tok/s | Generated tokens | Decode tok/s | Tokens/pass | Misses/token |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['cat']} | {len(r['turns'])} | {r['prefill_tokens']} | {r['prefill_s']} | "
                     f"{r['prefill_tok_s']} | {r['gen_tokens']} | {r['decode_tok_s']:.2f} | {r['tokens_per_pass']} | {r['misses_per_token']} |")
    lines.append("")
    for c, label in CATS.items():
        v = [r["decode_tok_s"] for r in rows if r["cat"] == c]
        if v:
            lines.append(f"{label}: {len(v)} samples, mean {sum(v) / len(v):.2f} tok/s")
    v = [r["decode_tok_s"] for r in rows]
    lines.append(f"Combined mean ({len(v)}/{len(SUITE)} samples, one vote each): {sum(v) / max(len(v), 1):.2f} tok/s")
    return "\n".join(lines)


def write(out, rates):
    os.makedirs(out)
    for i, s in enumerate(bench_suite.SUITE):
        r = rates.get(s["name"], 20.0 + 3.37 * i)
        json.dump({"name": s["name"], "cat": s["cat"], "turns": [{}] * (3 if s["cat"] == "agent" else 1), "prefill_tokens": 100 + 7 * i,
                   "prefill_s": round(0.5 + 0.1 * i, 1), "prefill_tok_s": round(200.0 + i, 2), "gen_tokens": 1 if r is None else 300 + i,
                   "decode_tok_s": r, "tokens_per_pass": 1.0 if r is None else 2.5, "misses_per_token": 0.0 if r is None else 3.1},
                  open(os.path.join(out, s["name"] + ".json"), "w"))


def cli(out):
    return subprocess.run([sys.executable, "-B", os.path.join(SCRIPTS, "bench_suite.py"), "summary", out], capture_output=True, text=True,
                          timeout=120)


def main():
    root = tempfile.mkdtemp(prefix="stbl-bench-summary-")
    print(f"work: {root}", flush=True)
    full = os.path.join(root, "full")
    write(full, {})
    new = bench_suite.summary(full)
    check(new == old_summary(full), "13 samples with a rate: the summary is the one before, character for character")
    r = cli(full)
    check(r.returncode == 0 and r.stdout.rstrip("\n") == new, f"bench_suite.py summary on them: exit {r.returncode}, its output the same")

    name = "en-story"
    one = os.path.join(root, "one")
    write(one, {name: None})
    try:
        text = bench_suite.summary(one)
    except Exception as e:  # noqa: BLE001
        text = None
        check(False, f"one sample without a rate: summary raised {type(e).__name__}: {e}")
    if text is not None:
        rows = {ln.split(" | ")[0][2:]: ln for ln in text.splitlines() if ln.startswith("| ") and not ln.startswith("| Sample")}
        check(" | — | " in rows.get(name, ""), f"its row shows no rate: {rows.get(name)!r}")
        rates = [json.load(open(os.path.join(one, s["name"] + ".json")))["decode_tok_s"] for s in bench_suite.SUITE]
        v = [x for x in rates if x is not None]
        want = f"Combined mean ({len(v)}/{len(bench_suite.SUITE)} samples, one vote each): {sum(v) / len(v):.2f} tok/s"
        check(want in text.splitlines(), f"the combined mean leaves it out: {want!r}")
        orig = [json.load(open(os.path.join(one, s["name"] + ".json")))["decode_tok_s"] for s in bench_suite.SUITE if s["cat"] == "orig"]
        o = [x for x in orig if x is not None]
        want = f"{bench_suite.CATS['orig']}: {len(o)} samples, mean {sum(o) / len(o):.2f} tok/s"
        check(want in text.splitlines(), f"its category's mean leaves it out: {want!r}")
        check(text.splitlines()[-1].startswith("No decode rate") and text.splitlines()[-1].endswith(name), f"a line names it: {text.splitlines()[-1]!r}")
    r = cli(one)
    check(r.returncode == 0, f"bench_suite.py summary on them: exit {r.returncode} {r.stderr.strip()[-300:]}")
    try:
        old_summary(one)
        check(False, "counter-example: the summary before the fix did not fail on a sample without a rate")
    except TypeError:
        check(True, "counter-example: the summary before the fix fails on a sample without a rate (TypeError)")
    if FAILS:
        sys.exit(f"test_bench_summary: {len(FAILS)} failed")
    print("test_bench_summary: all hold")


if __name__ == "__main__":
    main()
