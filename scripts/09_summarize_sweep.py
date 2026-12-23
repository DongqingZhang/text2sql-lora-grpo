"""Step 9 - tables for the seed sweep (scripts/run_seed_sweep.sh).

Prints and writes results/<prefix>sweep_summary.md:
  1. mean +/- sample SD over seeds for each setting
  2. every run on its own
  3. training-log averages (first / last 25 steps)

"Empty, gold not" is the reward-hacking check for the emptygold arm: the share of dev
questions (greedy) where the model's query runs but returns nothing although the gold
result is not empty. The saved SQL is re-executed for this (CPU only) and cached.

Usage: python scripts/09_summarize_sweep.py [--prefix grpo_]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2sql.data import load_processed  # noqa: E402
from t2sql.sql_exec import execute_sql, run_many  # noqa: E402

CONFIGS = ["kl0", "kl001", "emptygold"]
DS = ["spider_dev", "bird_dev"]


def empty_stats(tag):
    d = ROOT / "results" / tag
    files = [d / f"zs_think_greedy__{ds}.jsonl" for ds in DS]
    cache = d / "empty_pred.json"
    if cache.exists() and cache.stat().st_mtime > max(f.stat().st_mtime for f in files):
        return json.load(open(cache))
    out = {}
    for ds, f in zip(DS, files):
        path = {e["id"]: e["db_path"] for e in load_processed(ds)}
        recs = [json.loads(l) for l in open(f)]
        todo = [r for r in recs if r["gold_nrows"] > 0]

        def is_empty(r):
            s = r["samples"][0]
            if not s["valid"]:
                return False
            res = execute_sql(path[r["id"]], s["pred_sql"])
            return res.ok and not res.rows
        out[ds] = float(np.mean(run_many(is_empty, todo))) if todo else float("nan")
        eg = [r["samples"][0]["correct"] for r in recs if r["gold_nrows"] == 0]
        if eg:
            out[f"{ds}_emptygold_acc"] = float(np.mean(eg))
    json.dump(out, open(cache, "w"), indent=1)
    return out


def metrics(tag):
    """Dev + regression metrics of one run, in percent (tokens as is); None if not evaluated."""
    d = ROOT / "results" / tag
    if not (d / "summary.json").exists():
        return None
    s, m = json.load(open(d / "summary.json")), {}
    for ds, n in zip(DS, ["Spider", "BIRD"]):
        k8, g = s.get(f"zs_think_sample8/{ds}"), s.get(f"zs_think_greedy/{ds}")
        if not k8 or not g:
            return None
        m[f"{n} pass@1"] = 100 * k8["pass@1"]
        m[f"{n} pass@8"] = 100 * k8["pass@8"]
        m[f"{n} greedy"] = 100 * g["pass@1"]
        m[f"{n} tokens"] = k8["mean_tokens"]
    if (d / "regression.json").exists():
        r = json.load(open(d / "regression.json"))
        m.update({n: 100 * r[k] for n, k in [("MMLU", "mmlu_1000"), ("GSM8K", "gsm8k")] if k in r})
    e = empty_stats(tag)
    m["Spider empty, gold not"], m["BIRD empty, gold not"] = 100 * e["spider_dev"], 100 * e["bird_dev"]
    if "spider_dev_emptygold_acc" in e:
        m["Spider acc. on empty-gold (n=49)"] = 100 * e["spider_dev_emptygold_acc"]
    return m


def train_metrics(tag):
    p = ROOT / "outputs" / tag / "log_history.json"
    if not p.exists():
        return None
    h = [x for x in json.load(open(p)) if "reward" in x]
    out = {"steps": len(h)}
    for name, key in [("exec match", "rewards/exec_match/mean"), ("tokens", "completions/mean_length"),
                      ("hit cap", "completions/clipped_ratio"), ("no-signal groups", "frac_reward_zero_std"),
                      ("KL", "kl")]:        # the trainer does not log KL when beta = 0
        for part, w in [("first 25", h[:25]), ("last 25", h[-25:])]:
            v = [float(x[key]) for x in w if key in x]
            out[f"{name}, {part}"] = float(np.mean(v)) if v else None
    return out


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="grpo_")
    args = ap.parse_args()

    runs = {}       # config -> {seed: (dev metrics, training metrics)}
    for c in CONFIGS:
        pat = re.compile(re.escape(f"{args.prefix}{c}_s") + r"(\d+)$")
        found = {int(m.group(1)) for p in (ROOT / "outputs").iterdir() if (m := pat.match(p.name))}
        runs[c] = {s: (metrics(f"{args.prefix}{c}_s{s}"), train_metrics(f"{args.prefix}{c}_s{s}"))
                   for s in sorted(found)}

    cols = []
    for c in CONFIGS:
        for m, _ in runs[c].values():
            cols += [k for k in (m or {}) if k not in cols]
    agg, single, train, tcols = [], [], [], None
    for c in CONFIGS:
        ms = [m for m, _ in runs[c].values() if m]
        cells = []
        for k in cols:
            v = [m[k] for m in ms if k in m]
            cells.append("-" if not v else f"{np.mean(v):.1f}" if len(v) == 1
                         else f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}")
        agg.append([c, str(len(ms))] + cells)
        for s, (m, t) in runs[c].items():
            if m:
                single.append([c, str(s)] + [f"{m[k]:.1f}" if k in m else "-" for k in cols])
            if t:
                tcols = list(t)
                train.append([c, str(s)] + ["-" if v is None else str(v) if k == "steps" else f"{v:.3f}"
                                            if v < 10 else f"{v:.0f}" for k, v in t.items()])
    text = "# GRPO seed sweep\n\nAccuracy in %. pass@1 is the 8-sample average.\n\n"
    text += "## Mean ± SD over seeds\n\n" + table(["setting", "seeds"] + cols, agg) + "\n\n"
    text += "## Each run\n\n" + table(["setting", "seed"] + cols, single) + "\n\n"
    if tcols:
        text += "## Training log\n\n" + table(["setting", "seed"] + tcols, train) + "\n"
    out = ROOT / "results" / f"{args.prefix}sweep_summary.md"
    out.write_text(text)
    print(text + f"\nwritten to {out}")
