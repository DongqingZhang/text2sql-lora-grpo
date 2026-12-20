"""Step 3 - build the SFT warm-start set by *rejection sampling the base model*.

Problem: the gold data is (question -> SQL) with no reasoning, but the format we want
to reinforce later is <think>reasoning</think> + ```sql```. Training directly on gold
SQL would teach the model to skip reasoning altogether.

Solution (self-distillation / "rejection-sampling fine-tuning"):
  1. Sample K completions per training question from the base model, reasoning on.
  2. Execute every one. Keep only completions that are (a) execution-correct,
     (b) format-compliant, (c) not truncated.
  3. Of the survivors keep the *shortest* -> biases the SFT set toward concise
     reasoning, which makes RL rollouts cheaper and fixes the base model's habit of
     thinking in circles until it runs out of tokens.

The same rollouts give, for free, each example's base pass rate = the difficulty
signal for the GRPO curriculum ("easy to hard by baseline pass rate"). It is written
to data/processed/train_pool.jsonl.

Caveat (be honest about it): this SFT set contains only questions the base model can
already solve at least once in K tries, so it teaches *consistency and format*, not
new SQL skills. Pushing into the unsolved questions is the job of the RL stage.

Usage: python scripts/03_build_sft_data.py [--per-source 3000] [--k 4]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2sql.data import PROCESSED, load_processed, write_jsonl  # noqa: E402
from t2sql.gen import BASE_MODEL, load_llm, rollout_and_score, summarize  # noqa: E402
from t2sql.prompts import build_messages, render_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=3000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-prompt-tokens", type=int, default=3072)
    ap.add_argument("--max-sft-tokens", type=int, default=600,
                    help="drop traces longer than this from the SFT set")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    rng = random.Random(0)

    pool = []
    for name in ["spider_train", "bird_train"]:
        exs = load_processed(name)
        # Long prompts cost quadratic-ish memory in training; drop the widest schemas.
        exs = [e for e in exs
               if len(tok(render_prompt(tok, e)).input_ids) <= args.max_prompt_tokens]
        rng.shuffle(exs)
        pool += exs[:args.per_source]
        print(f"{name}: {len(exs)} usable, taking {min(len(exs), args.per_source)}")

    llm = load_llm(BASE_MODEL)
    recs = rollout_and_score(llm, tok, pool, thinking=True, n=args.k,
                             temperature=args.temperature, max_tokens=args.max_tokens)
    print("rollout metrics:", json.dumps(summarize(recs), indent=1))

    sft, n_empty_skipped = [], 0
    for ex, rec in zip(pool, recs):
        ss = rec["samples"]
        ex["base_pass_rate"] = float(np.mean([s["correct"] for s in ss]))
        good = [s for s in ss if s["correct"] and s["format"] and not s["truncated"]
                and s["n_tokens"] <= args.max_sft_tokens]
        if not good:
            continue
        if ex["gold_nrows"] == 0:
            # "Correct" against an empty gold result is weak evidence (many wrong queries
            # also return nothing) -> do not imitate these.
            n_empty_skipped += 1
            continue
        best = min(good, key=lambda s: s["n_tokens"])
        sft.append(dict(id=ex["id"], source=ex["source"], n_tokens=best["n_tokens"],
                        messages=build_messages(ex) + [{"role": "assistant", "content": best["text"]}]))

    write_jsonl(str(PROCESSED / "train_pool.jsonl"), pool)
    rng.shuffle(sft)
    n_val = 200
    write_jsonl(str(ROOT / "data" / "sft" / "val.jsonl"), sft[:n_val])
    write_jsonl(str(ROOT / "data" / "sft" / "train.jsonl"), sft[n_val:])

    pr = np.array([e["base_pass_rate"] for e in pool])
    stats = dict(pool=len(pool), sft_total=len(sft), sft_train=len(sft) - n_val, sft_val=n_val,
                 skipped_empty_gold=n_empty_skipped,
                 by_source={s: sum(x["source"] == s for x in sft) for s in ("spider", "bird")},
                 sft_mean_tokens=float(np.mean([x["n_tokens"] for x in sft])),
                 pool_never_solved=float((pr == 0).mean()), pool_always_solved=float((pr == 1).mean()),
                 rollout=summarize(recs))
    json.dump(stats, open(ROOT / "data" / "sft" / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
