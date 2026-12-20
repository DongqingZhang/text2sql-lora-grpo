"""Step 7 - regression checks: did SQL training cost general ability?

Lightweight re-implementations (not the official harnesses - compare numbers only
between models evaluated with *this* script):

  MMLU   1000 random test questions, 4-way multiple choice, reasoning off, reply prefilled
         with "Answer:" so the next token is the letter.                        -> knowledge
  GSM8K  full test set (1319), reasoning on, answer = last number in the reply.
                                                       -> multi-step arithmetic reasoning

IFEval (instruction following) is not implemented here; it needs Google's rule
checkers. See docs/04_next_steps_rl.md for how to add it.

Usage:
  python scripts/07_regression_eval.py --tag base
  python scripts/07_regression_eval.py --tag sft --lora outputs/sft_lora
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2sql.gen import BASE_MODEL, generate, load_llm  # noqa: E402
from t2sql.prompts import split_think  # noqa: E402


def chat(tok, user, thinking):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)


def mmlu(llm, tok, lora, n=1000):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = random.Random(0).sample(range(len(ds)), n)
    rows = [ds[i] for i in idx]
    # Prefill the reply with "Answer:" so the very next token is the letter. Without it
    # the model writes "The correct answer is: **C**" or starts explaining, and a short
    # token budget cuts the letter off (first version of this script scored 36% that way).
    prompts = [chat(tok, f"{r['question']}\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
                    + "\n\nAnswer with a single letter (A, B, C or D).", thinking=False) + "Answer:"
               for r in rows]
    outs = generate(llm, prompts, max_tokens=3, lora_path=lora)
    ok = 0
    for r, o in zip(rows, outs):
        m = re.search(r"[ABCD]", o[0]["text"])
        ok += bool(m) and m.group(0) == "ABCD"[r["answer"]]
    return ok / n


def gsm8k(llm, tok, lora):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    prompts = [chat(tok, r["question"] + "\n\nGive the final answer as a number on the last line.",
                    thinking=True) for r in ds]
    outs = generate(llm, prompts, max_tokens=2048, lora_path=lora)
    ok = 0
    for r, o in zip(ds, outs):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        _, ans = split_think(o[0]["text"])
        nums = re.findall(r"-?\d[\d,]*\.?\d*", ans)
        try:
            ok += bool(nums) and abs(float(nums[-1].replace(",", "").rstrip(".")) - gold) < 1e-4
        except ValueError:
            pass
    return ok / len(ds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--tasks", nargs="+", default=["mmlu", "gsm8k"])
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = load_llm(args.model, lora=args.lora is not None)
    os.makedirs(ROOT / "results" / args.tag, exist_ok=True)
    path = ROOT / "results" / args.tag / "regression.json"
    res = json.load(open(path)) if path.exists() else {}
    if "mmlu" in args.tasks:
        res["mmlu_1000"] = mmlu(llm, tok, args.lora)
    if "gsm8k" in args.tasks:
        res["gsm8k"] = gsm8k(llm, tok, args.lora)
    json.dump(res, open(path, "w"), indent=1)
    print(f"### regression {args.tag}: {res}")
