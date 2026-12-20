"""Step 1 - turn raw Spider/BIRD into data/processed/*.jsonl.

For every example we (a) attach the serialized schema and (b) *execute the gold SQL*.
Gold queries that fail, time out, or return nothing get flagged:

  gold_ok     False -> the reference itself is broken. Dropped from train (no reward can
                       ever be earned), kept in dev (so dev size stays standard).
  gold_nrows  0     -> gold returns an empty result. Kept, but flagged: these are the
                       classic reward-hacking target, because *any* query that returns
                       nothing "matches". The audit in the RL stage looks at them.

Usage:  python scripts/01_prepare_data.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t2sql.data import PROCESSED, load_raw, serialize_schema, write_jsonl  # noqa: E402
from t2sql.sql_exec import execute_sql, run_many  # noqa: E402


def process(source, split):
    exs = load_raw(source, split)

    def one(ex):
        ex["schema"] = serialize_schema(ex["db_path"])
        r = execute_sql(ex["db_path"], ex["sql"], timeout_s=30.0, sandbox=False)
        ex["gold_ok"] = r.ok
        ex["gold_nrows"] = len(r.rows) if r.ok else -1
        return ex

    exs = run_many(one, exs, workers=16)
    stats = Counter()
    stats["total"] = len(exs)
    stats["gold_broken"] = sum(not e["gold_ok"] for e in exs)
    stats["gold_empty"] = sum(e["gold_nrows"] == 0 for e in exs)
    if split == "train":
        exs = [e for e in exs if e["gold_ok"]]
    stats["kept"] = len(exs)
    stats["n_databases"] = len({e["db_id"] for e in exs})
    write_jsonl(str(PROCESSED / f"{source}_{split}.jsonl"), exs)
    print(f"{source}_{split}: {dict(stats)}")


if __name__ == "__main__":
    targets = sys.argv[1:] or ["spider_dev", "bird_dev", "spider_train", "bird_train"]
    for t in targets:
        process(*t.split("_"))
