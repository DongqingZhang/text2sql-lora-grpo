"""Step 3b - SFT set v2: self-distilled traces + *rationalised gold* for unsolved questions.

v1 (03_build_sft_data.py) only contains questions the base model already solves, and
training on it changed accuracy by ~nothing (docs/03). The gold SQL of the questions
the model could NOT solve - the examples with the most to teach - was unused.

v2 adds them. The missing piece is the reasoning: gold data has SQL but no <think>
text. So we ask the base model to write it *after the fact*:

    "Here is the question, the schema and the correct query. Write the short reasoning
     that leads to this query, as if you were solving it yourself."

and train on   <think> rationale </think> + ```sql GOLD ```.

  solved by base (>=1 of K samples correct)  -> its own shortest correct trace   (as in v1)
  not solved                                 -> rationalised gold                (new)

Known weakness, stated up front: a post-hoc rationale is a justification, not a real
derivation - the model saw the answer first. It can be glib. We filter the obvious
leaks ("the given query ...") and rely on RL afterwards, where reasoning only survives
if it actually produces correct SQL.

Usage: python scripts/03b_build_sft_data_v2.py      (needs train_pool.jsonl + data/sft from step 3)
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2sql.data import load_processed, write_jsonl  # noqa: E402
from t2sql.gen import BASE_MODEL, generate, load_llm  # noqa: E402
from t2sql.prompts import assistant_answer, build_messages, user_prompt  # noqa: E402

RATIONALE_SYSTEM = (
    "You are an expert data analyst. You will be shown a database schema, a question and "
    "the correct SQLite query that answers it. Write the brief step-by-step reasoning "
    "(3-6 sentences) that leads from the question to this query: which tables and columns "
    "are needed, how they are joined, which filters, grouping or ordering apply and why. "
    "Write it in the first person as if you were working out the query yourself. "
    "Do NOT mention that you were given the query, and do not write the SQL itself."
)
LEAK = re.compile(r"\b(given|provided|correct|above|reference|gold)\s+(sql|query)\b|```|\bSELECT\b.*\bFROM\b",
                  re.IGNORECASE | re.DOTALL)

if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    pool = load_processed("train_pool")
    v1 = [json.loads(l) for f in ("train", "val") for l in open(ROOT / "data" / "sft" / f"{f}.jsonl")]
    have = {x["id"] for x in v1}
    todo = [e for e in pool if e["id"] not in have]
    print(f"pool={len(pool)}  self-distilled traces={len(v1)}  to rationalise={len(todo)}")

    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": RATIONALE_SYSTEM},
         {"role": "user", "content": user_prompt(e["schema"], e["question"], e["evidence"])
          + f"\n\nCorrect query:\n{e['sql']}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for e in todo]
    llm = load_llm(BASE_MODEL)
    outs = generate(llm, prompts, max_tokens=300)

    new, dropped = [], 0
    for e, o in zip(todo, outs):
        text = o[0]["text"].strip()
        if o[0]["truncated"] or len(text) < 80 or LEAK.search(text):
            dropped += 1
            continue
        new.append(dict(id=e["id"], source=e["source"], n_tokens=o[0]["n_tokens"], kind="rationalised_gold",
                        messages=build_messages(e) + [
                            {"role": "assistant", "content": assistant_answer(e["sql"], reasoning=text)}]))
    for x in v1:
        x["kind"] = "self_distilled"
    allx = v1 + new
    random.Random(0).shuffle(allx)
    n_val = 200
    out = ROOT / "data" / "sft_v2"
    write_jsonl(str(out / "val.jsonl"), allx[:n_val])
    write_jsonl(str(out / "train.jsonl"), allx[n_val:])
    stats = dict(total=len(allx), train=len(allx) - n_val, val=n_val, self_distilled=len(v1),
                 rationalised_gold=len(new), rationales_dropped=dropped,
                 rationale_mean_tokens=float(np.mean([x["n_tokens"] for x in new])),
                 by_source={s: sum(x["source"] == s for x in allx) for s in ("spider", "bird")})
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))
    print("---- example rationale ----\n", new[0]["messages"][-1]["content"])
