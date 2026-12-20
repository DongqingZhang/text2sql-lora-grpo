"""Step 2 - execution-accuracy evaluation (base model or base + LoRA adapter).

One model load, several "settings" evaluated in a row. A setting is
    <zs|fs>_<think|nothink>_<greedy|sampleK>
      zs / fs          zero-shot / few-shot (3 fixed demos from the train splits)
      think / nothink  Qwen3 reasoning on / off
      greedy           temperature 0, one sample           -> pass@1
      sampleK          temperature 0.7, K samples           -> expected pass@1 and pass@K

Examples:
  python scripts/02_eval.py --tag base --settings zs_nothink_greedy zs_think_greedy fs_think_greedy
  python scripts/02_eval.py --tag sft  --lora outputs/sft_lora --settings zs_think_greedy zs_think_sample8

Writes results/<tag>/<setting>__<dataset>.jsonl (every completion, for audits) and
results/<tag>/summary.json (metrics).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2sql.data import load_processed, write_jsonl  # noqa: E402
from t2sql.gen import BASE_MODEL, load_llm, rollout_and_score, summarize  # noqa: E402


def pick_fewshot() -> list[dict]:
    """3 fixed demonstrations with short schemas: a join, an aggregation, and a BIRD
    example that uses a hint. Train-split databases only, so no dev leakage."""
    rng = random.Random(0)
    sp = [e for e in load_processed("spider_train") if len(e["schema"]) < 1200]
    bd = [e for e in load_processed("bird_train") if len(e["schema"]) < 2500 and e["evidence"]]
    rng.shuffle(sp), rng.shuffle(bd)
    join = next(e for e in sp if " join " in e["sql"].lower())
    agg = next(e for e in sp if "group by" in e["sql"].lower() and e["db_id"] != join["db_id"])
    return [join, agg, bd[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--lora", default=None, help="path to a PEFT LoRA adapter")
    ap.add_argument("--datasets", nargs="+", default=["spider_dev", "bird_dev"])
    ap.add_argument("--settings", nargs="+", default=["zs_think_greedy"])
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N (debug)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = load_llm(args.model, lora=args.lora is not None)
    out_dir = ROOT / "results" / args.tag
    os.makedirs(out_dir, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary = json.load(open(summary_path)) if summary_path.exists() else {}
    fewshot = None

    for setting in args.settings:
        shots, think, decode = setting.split("_")
        if shots == "fs" and fewshot is None:
            fewshot = pick_fewshot()
        n = 1 if decode == "greedy" else int(decode.replace("sample", ""))
        for ds in args.datasets:
            exs = load_processed(ds)
            if args.limit:
                exs = exs[:args.limit]
            recs = rollout_and_score(
                llm, tok, exs, fewshot=fewshot if shots == "fs" else None,
                thinking=(think == "think"), n=n,
                temperature=0.0 if decode == "greedy" else args.temperature,
                max_tokens=args.max_tokens, lora_path=args.lora)
            m = summarize(recs)
            summary[f"{setting}/{ds}"] = m
            write_jsonl(str(out_dir / f"{setting}__{ds}.jsonl"), recs)
            json.dump(summary, open(summary_path, "w"), indent=1)
            print(f"### {args.tag} {setting} {ds}: " + " ".join(
                f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))


if __name__ == "__main__":
    main()
