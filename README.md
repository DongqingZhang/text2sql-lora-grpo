# RL with verifiable rewards for text-to-SQL

Improve a small open model (**Qwen3-1.7B**) at text-to-SQL with GRPO, using *execution of
the generated SQL* as the reward. Project brief: `instructions.txt`.

## Status

| Stage | State |
|---|---|
| Environment, data (Spider + BIRD), SQL sandbox, reward function | ✅ done |
| Baseline evaluation (zero/few-shot, reasoning on/off, pass@1 and pass@8) | ✅ done |
| **SFT warm start with LoRA** | ✅ done — two adapters trained and evaluated |
| Regression baselines (MMLU, GSM8K) | ✅ done · IFEval ❌ not implemented |
| GRPO main run (150 steps) | ✅ done and evaluated — `docs/05_grpo_results.md` |
| Reward-hacking audit | 🟡 first pass clean; more samples should be read |
| Ablations | 🟡 done: no warm start (150 steps: +3 Spider, +1 BIRD, about 3 below the warm-started run), 400 shuffled steps (worse: collapses to short answers), KL off (about 1 point lower, shorter answers), zero-result questions in training (no visible reward hacking) · not run: reward shaping, group size |

## Results so far

Execution accuracy, zero-shot with reasoning. Run-to-run noise is about ±1–2 points.

| Model | Spider dev pass@1 | Spider pass@8 | BIRD dev pass@1 | BIRD pass@8 | Tokens / answer |
|---|---|---|---|---|---|
| Qwen3-1.7B, no reasoning | 55.2 | – | 25.5 | – | ~50 |
| **Qwen3-1.7B (base)** | **64.5** | 79.0 | **38.6** | 56.0 | 619 / 888 |
| + SFT LoRA v1 (self-distillation) | 65.4, 64.5 (two runs) | – | 37.7, 39.9 | – | 580 / 850 |
| + SFT LoRA v2 (+ rationalised gold SQL) | 61.6 | **83.2** | 33.3 | **58.4** | **275 / 401** |
| + GRPO from base, no SFT (50 steps) | 64.1 | 80.0 | 38.5 | 56.5 | 646 / 899 |
| + GRPO from base, no SFT (150 steps) | 67.9 | 79.9 | 40.5 | 57.0 | 470 / 654 |
| + SFT v2 + GRPO, 400 steps shuffled (two runs) | 67.6, 69.0 | **84.8**, 83.9 | 34.7, 35.3 | 56.5, 56.5 | 157 / 197 |
| + SFT v2 + GRPO, KL off (mean of 2 seeds) | 69.5 | 80.0 | 42.3 | 58.2 | 314 / 439 |
| + SFT v2 + GRPO, zero-result questions kept (mean of 2 seeds) | 70.9 | 82.2 | 42.5 | 58.6 | 443 / 637 |
| + SFT v2 + GRPO, default settings (mean of 2 new seeds) | 71.6 | 82.2 | 42.5 | 59.1 | 459 / 680 |
| **+ SFT v2 + GRPO (150 steps)** | **70.3** | 82.4 | **42.7** | **59.7** | 494 / 736 |

**Neither SFT adapter improves single-sample accuracy.** v1 is a no-op. v2 is 3–5 points
worse per sample, but it is half the length, almost never breaks format or runs out of
tokens, and finds a correct answer among 8 samples more often. v2 is merged into
`outputs/sft_merged` as the default starting point for RL because it is ~2.3× cheaper to
roll out and gives GRPO more mixed-outcome groups to learn from. That choice is a
prediction, not a tested result — `docs/03_sft_lora.md` has the full reasoning and the
one-line command to start from v1 or the base model instead.

**GRPO then gained about 11 points on both benchmarks**, ending 4–7 points above the base
model (8-sample pass@1: Spider 71.5, BIRD 43.0). Details in `docs/05_grpo_results.md`.

General ability: MMLU 53.5 → 54.4 → 54.1, GSM8K 70.1 → 74.6 → 79.9 (base → v2 → GRPO). No regression.

## Read in this order

1. [`docs/01_setup_and_data.md`](docs/01_setup_and_data.md) — environment, datasets, the SQL sandbox, the reward, and why 19% of Spider-train gold results being empty matters
2. [`docs/02_baseline.md`](docs/02_baseline.md) — what the base model can do and how it fails
3. [`docs/03_sft_lora.md`](docs/03_sft_lora.md) — LoRA, the two SFT attempts, why they came out as they did
4. [`docs/04_next_steps_rl.md`](docs/04_next_steps_rl.md) — GRPO explained, how to run it, what to watch, ablations, audit procedure
5. [`docs/05_grpo_results.md`](docs/05_grpo_results.md) — the GRPO run: +11 points over SFT, +4 to +7 over base, and what changed

Every script starts with a docstring explaining the *why* of that step.

## Layout

```
src/t2sql/
  sql_exec.py   sandboxed SQLite execution (read-only, authorizer, timeout, row cap) + result comparison
  reward.py     the reward: +1 exec match, +0.1 valid, +0.1 format, -0.2 timeout/truncation
  prompts.py    one prompt format for everything; SQL extraction; strict format check
  data.py       Spider/BIRD -> unified records; schema text with example values
  gen.py        vLLM generation + scoring + metrics (pass@1, pass@k, diversity)
scripts/
  01_prepare_data.py          build data/processed/*.jsonl, execute every gold query
  02_eval.py                  execution accuracy for base model or any LoRA adapter
  03_build_sft_data.py        SFT set v1: rejection-sample the base model; also writes curriculum difficulty
  03b_build_sft_data_v2.py    SFT set v2: v1 + rationalised gold SQL
  04_sft_lora.py              LoRA fine-tuning
  05_merge_lora.py            fold an adapter into the weights
  06_grpo.py                  GRPO (TRL + colocated vLLM), every ablation is a flag
  07_regression_eval.py       MMLU + GSM8K
  08_plot_training_curves.py  loss / reward curves -> docs/figures/*.png
  09_summarize_sweep.py       tables for the seed sweep -> results/grpo_sweep_summary.md
  run_seed_sweep.sh           KL off / default / zero-result questions x 2 seeds, train + all evals
data/raw/        downloads (52 GB, mostly BIRD train databases)
data/processed/  unified JSONL + train_pool.jsonl (6,000 RL/SFT questions with base_pass_rate)
data/sft, data/sft_v2   SFT training sets
outputs/sft_lora        adapter v1        outputs/sft_lora_v2   adapter v2
outputs/sft_merged      base + v2, merged (RL start point and KL reference)
results/<tag>/   summary.json + every completion with its score (base, sft = v1, sft_v2)
logs/            raw logs of every run
```

## Reproduce

```bash
source .venv/bin/activate          # or prefix commands with .venv/bin/python
python scripts/01_prepare_data.py
python scripts/02_eval.py --tag base --max-tokens 2048 \
    --settings zs_nothink_greedy zs_think_greedy fs_nothink_greedy fs_think_greedy zs_think_sample8
python scripts/03_build_sft_data.py
python scripts/03b_build_sft_data_v2.py
python scripts/04_sft_lora.py --data data/sft_v2 --out outputs/sft_lora_v2
python scripts/02_eval.py --tag sft_v2 --lora outputs/sft_lora_v2 --max-tokens 2048 \
    --settings zs_think_greedy zs_think_sample8
python scripts/05_merge_lora.py
python scripts/07_regression_eval.py --tag base
# next: RL
python scripts/06_grpo.py --run-name grpo_main --max-steps 150 --skip-solved
```

## GPU time spent (one RTX PRO 6000, 96 GB)

| Job | Time |
|---|---|
| LoRA training v1 (318 steps) + v2 (686 steps) | 22 + 28 min |
| Rollouts to build the SFT set (24,000 samples) | ~20 min |
| Evaluations (base, v1, v2; the 8-sample runs dominate) | ~90 min |
| GRPO smoke test | ~2 min |

Estimated cost of the RL stage: ~25 s per step with defaults → about 65 min per 150-step
run, plus ~15 min to evaluate it with 8 samples.

## Things that are easy to get wrong (found the hard way)

* **vLLM on this machine** needs the Triton attention backend and a uv-managed Python — see `docs/01`.
* **Greedy decoding is not reproducible** across vLLM runs to better than ~1–2 points.
* **Training memory is ≈4.6 MB per token**; long schemas, not batch size, are what blow it up.
* **An answer parser can silently halve a benchmark.** The first MMLU harness scored 36%
  because replies like "The correct answer is **C**" were cut off before the letter;
  prefilling "Answer:" gives 53.5%.
* **Numbers here are not leaderboard numbers.** The matcher is stricter than the official
  Spider/BIRD scripts (multiset rows, column order, row order under `ORDER BY`).
