# 02 — Baseline: what can Qwen3-1.7B do before any training?

Run with:

```bash
python scripts/02_eval.py --tag base --max-tokens 2048 \
  --settings zs_nothink_greedy zs_think_greedy fs_nothink_greedy fs_think_greedy zs_think_sample8
```

All numbers are **execution accuracy** with this project's (strict) matcher — see `docs/01`.
Full per-sample outputs are in `results/base/*.jsonl`, metrics in `results/base/summary.json`.

## Results

| Setting | Spider dev (1,034) | BIRD dev (1,534) | Avg. output tokens (Spider / BIRD) |
|---|---|---|---|
| zero-shot, no reasoning, greedy | 55.2% | 25.5% | 48 / 61 |
| few-shot (3), no reasoning, greedy | 57.4% | 23.3% | 37 / 53 |
| **zero-shot, reasoning, greedy** | **64.5%** | **38.6%** | 619 / 888 |
| few-shot (3), reasoning, greedy | 62.5% | 35.9% | 584 / 812 |
| zero-shot, reasoning, 8 samples @ T=0.7 — pass@1 | 64.9% | 39.2% | 632 / 900 |
| zero-shot, reasoning, 8 samples @ T=0.7 — **pass@8** | **79.0%** | **56.0%** | |

BIRD by difficulty (zero-shot, reasoning, greedy): simple 45.7% · moderate 29.3% · challenging 22.8%.

## What to take from this

**1. Reasoning is worth ~10 points on Spider and ~13 on BIRD.** That settles the output
format for the rest of the project: reasoning on. It costs 10–15× the tokens, which is
what makes rollouts the expensive part of RL.

**2. Few-shot does not help.** With reasoning it is slightly *worse* (−2 to −3 points).
The demos come from other databases, add ~1k prompt tokens, and show answers without
reasoning. For a small model, three unrelated examples are more distraction than help.
Zero-shot is therefore the reference prompt everywhere else.

**3. pass@8 ≫ pass@1: this is the opportunity for RL.** On 79% of Spider questions (56% of
BIRD) at least one of 8 samples is right, but a single sample is right only 65% (39%) of
the time. GRPO works by making the good samples in a group more likely — it can only
reinforce a correct answer that sampling *finds*. The 14–17 point gap is roughly the
ceiling for what RL can extract cheaply; beyond that the model must discover new
behaviour. Each question gets about 3.8 (Spider) / 4.8 (BIRD) distinct queries out of 8
samples — remember this number, RL will shrink it.

**4. How it fails** (zero-shot, reasoning, greedy):

| Outcome | Spider dev | BIRD dev |
|---|---|---|
| correct | 64.5% | 38.6% |
| runs, wrong result | 27.1% | 36.2% |
| error: no such column | 3.0% | 11.7% |
| **ran out of tokens while thinking** | 4.3% | 9.1% |
| other errors / syntax | 0.9% | 3.3% |
| timeout / too many rows | 0.3% | 1.1% |

* The biggest bucket is *valid SQL, wrong answer* — typically an unnecessary join, a
  missing `DISTINCT`, the wrong column of two similar ones. This is semantic and is where
  the +1 execution reward has to do its work.
* *No such column* on BIRD (12%) is schema hallucination: BIRD column names are messy
  (`"Free Meal Count (K-12)"`). The +0.1 "valid SQL" partial credit targets exactly this.
* *Ran out of tokens*: even with 2,048 tokens, 4–9% of answers never finish. The model
  talks itself in circles ("But wait, …"). Wrong answers average ~850–1,060 tokens, correct
  ones ~490–610: long reasoning is a symptom of being lost, not of being careful. The
  truncation penalty in the reward addresses this.

**5. Run-to-run noise is about ±1–2 points.** vLLM batches requests dynamically and bf16
arithmetic is not associative, so even "greedy" decoding is not bit-reproducible across
runs; with 600-token reasoning chains small differences snowball. The same adapter
evaluated twice gave 65.4 / 64.5 on Spider and 37.7 / 39.9 on BIRD. **Do not read
anything into differences under ~2 points** — for the ablations, use the 8-sample pass@1
(it averages 8× more samples) or repeat runs.

## Regression baselines (general ability)

`python scripts/07_regression_eval.py --tag base` → `results/base/regression.json`

| Check | Base model |
|---|---|
| MMLU (1,000 random test questions, reasoning off) | 53.5% |
| GSM8K (1,319 test, reasoning on) | 70.1% |

These are simplified harnesses; only compare them against other runs of the same script.
