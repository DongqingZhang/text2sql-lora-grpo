# 03 — SFT warm start with LoRA: two attempts, and what they taught

**Short version.** Two LoRA adapters were trained. Neither beats the base model on
single-sample accuracy. v1 is indistinguishable from the base model; v2 is 3–5 points
*worse* per sample but answers in half the tokens, almost never breaks format, and has
higher pass@8. v2 is the one merged into `outputs/sft_merged` as the default RL starting
point — a judgment call explained at the end, and easy to reverse.

## LoRA in one paragraph

Each chosen weight matrix `W` is frozen and gets a trainable low-rank correction:
`W + (α/r)·B·A`, with `A` of shape `r × d_in` and `B` of shape `d_out × r`. `B` starts at
zero, so step 0 is exactly the base model. Here `r = 32`, `α = 64`, on all attention and
MLP projections (`q,k,v,o,gate,up,down`): 34.9M trainable parameters, **1.99%** of the
model, saved as a 140 MB adapter that vLLM can attach at inference (`LoRARequest`).

Training setup (`scripts/04_sft_lora.py`), same for both runs:

| | |
|---|---|
| Epochs | 2 |
| Effective batch | 16 (micro-batch 2 × 8 accumulation steps) |
| Learning rate | 2e-4, cosine decay, 16 warm-up steps |
| Loss | cross-entropy on the **assistant tokens only** (prompt labels = −100) |
| Precision | bf16 |

Two implementation points worth remembering:

* **Mask the prompt.** A prompt here is 600–3,000 tokens of schema; the answer is ~300.
  Without masking, most of the gradient would be spent learning to predict `CREATE TABLE` text.
* **Memory is per token, not per example.** Measured: ≈4.6 MB per token of sequence
  (activations for backprop + logits over a 151k vocabulary at every position). One
  3,600-token example costs ~20 GB. That is why the micro-batch is 2 even on a 96 GB card,
  and why the RL script caps prompt length.

![SFT training and validation loss](figures/sft_loss.png)

## Attempt 1 — self-distillation (`data/sft`, `outputs/sft_lora`)

Idea (`scripts/03_build_sft_data.py`): gold data has no reasoning, so sample the base
model 4× on 6,000 train questions (3,000 Spider + 3,000 BIRD), execute everything, and keep
the *shortest* sample that is execution-correct and well-formatted.

| Rollout stats on the 6,000 train questions | |
|---|---|
| pass@1 / pass@4 | 51.5% / 64.3% |
| never solved in 4 tries / always solved | 35.7% / 37.6% |
| truncated at 1,024 tokens | 20.8% |
| → usable SFT traces | 2,741 (1,562 Spider, 1,179 BIRD), mean 351 tokens |
| skipped because gold result is empty | 408 |

The per-question pass rate is saved to `data/processed/train_pool.jsonl` as
`base_pass_rate` — the RL curriculum signal.

**Training:** 318 steps, 22 min. Validation loss 0.115 → 0.103.

That loss curve already tells the story: the model assigned high probability to these
targets before training (they are its own outputs), so there was almost nothing to learn.

**Result: no measurable change.** Evaluated twice (same adapter, two runs):

| | Spider dev | BIRD dev |
|---|---|---|
| base | 64.5 | 38.6 |
| SFT v1, run 1 | 65.4 | 37.7 |
| SFT v1, run 2 | 64.5 | 39.9 |

On Spider, 53 questions flipped right→wrong and 62 wrong→right: noise in both directions.
Outputs are barely shorter (median 439 vs 467 tokens).

*Lesson:* training a model on a filtered subset of its own samples is a weak signal. It
contains no information the model does not already have; only the *selection* carries
anything, and "shortest of ≤4 correct" is not much selection.

## Attempt 2 — add rationalised gold (`data/sft_v2`, `outputs/sft_lora_v2`)

The 36% of questions the model never solved were not in v1 at all, although their gold SQL
is where the new information is. `scripts/03b_build_sft_data_v2.py` adds them: the base
model is shown *question + schema + gold SQL* and asked to write the short reasoning that
leads there; the target becomes `<think>rationale</think>` + gold SQL.

| v2 training set | |
|---|---|
| self-distilled traces (from v1) | 2,741 |
| rationalised gold | 2,935 (324 dropped: leaked "the given query", truncated, or too short) |
| total / train / val | 5,676 / 5,476 / 200 |
| mean rationale length | 130 tokens |

**Training:** 686 steps, 28 min. Validation loss 0.260 → 0.190 — this time there was
something to learn.

**Result:**

| | Spider dev | | BIRD dev | | Output tokens | Format OK | Truncated |
|---|---|---|---|---|---|---|---|
| | pass@1 (greedy) | pass@8 | pass@1 (greedy) | pass@8 | Spider / BIRD | Spider / BIRD | Spider / BIRD |
| base | **64.5** | 79.0 | **38.6** | 56.0 | 619 / 888 | 95.7 / 90.7 | 4.3 / 9.1 |
| SFT v2 | 61.6 | **83.2** | 33.3 | **58.4** | **275 / 401** | **99.3 / 98.2** | **0.7 / 1.8** |

Sampled pass@1 (8 samples, T=0.7): base 64.9 / 39.2, v2 60.2 / 31.4.
Distinct queries per 8 samples: base 3.8 / 4.8, v2 5.4 / 6.4.
BIRD by difficulty (v2): simple 41.8, moderate 22.8, challenging 12.4 (base: 45.7 / 29.3 / 22.8).

So v2 moved the model a lot, in mixed directions:

* ✅ answers in **less than half the tokens**, format nearly perfect, truncation almost gone
* ✅ **more diverse**, and pass@8 is up (+4.2 Spider, +2.4 BIRD)
* ❌ **single-sample accuracy is down** (−2.9 Spider, −5.3 BIRD; the BIRD drop is beyond the noise band)

**Why accuracy dropped** — the failure breakdown is unambiguous:

| Outcome (greedy) | Spider base → v2 | BIRD base → v2 |
|---|---|---|
| correct | 64.5 → 61.6 | 38.6 → 33.3 |
| runs, wrong result | 27.1 → 25.0 | 36.2 → 38.1 |
| **error: no such column** | 3.0 → **11.3** | 11.7 → **21.3** |
| ran out of tokens | 4.3 → 0.7 | 9.1 → 1.8 |

The model picked up the *style* of gold SQL (`T1`/`T2` aliases, terse joins) without the
care: it now attaches columns to the wrong alias and forgets to quote names containing
spaces. A real v2 output:

```sql
SELECT T1.Phone FROM frpm AS T1 INNER JOIN schools AS T2 ON T1.CDSCode = T2.CDSCode
WHERE T1.Charter School (Y/N) = 1 AND ...      -- Phone is in schools; column not quoted
```

And the reasoning it learned is the post-hoc kind — confident, three sentences, written by
something that already knew the answer. It no longer checks column names against the
schema the way the base model's longer (if rambling) reasoning does. The rationalisation
weakness flagged in the script's docstring turned out to be the dominant effect.

*Lessons:*

1. **Post-hoc rationales teach the model to sound sure, not to derive.** The reasoning
   the SFT data shows is the reasoning you get.
2. **Shorter thinking costs accuracy for this model** (no reasoning 55% → short 62% → long 65% on Spider).
3. **pass@1 and pass@k can move in opposite directions.** v2 is a worse single-shot model
   and a better *sampler*.

## Regression checks (general ability)

| | MMLU (1,000 q) | GSM8K (1,319 q) |
|---|---|---|
| base | 53.5 | 70.1 |
| SFT v2 | 54.4 | 74.6 |

No regression. The GSM8K gain is most likely the same brevity effect (fewer answers lost
to the 2,048-token limit), not better arithmetic — I did not verify that. v1 was not run
through the regression checks.

## Which adapter goes into RL?

`outputs/sft_merged` currently holds **v2**. Reasons:

* **Cost.** RL cost is proportional to tokens generated and back-propagated. v2 needs ~2.3×
  fewer. The base/v1 style has ~20% of samples over 1,024 tokens; under the 768-token RL
  cap, RL would spend its first phase just learning to be brief.
* **Signal.** GRPO learns only from groups with mixed outcomes. v2 has higher pass@k and
  more diversity, so more groups contain both a right and a wrong answer.
* **Its main defect is the kind RL fixes easily.** "No such column" is caught by the
  executor on every sample — a dense, unambiguous signal (the +0.1 valid-SQL credit exists
  for it).

Against: it starts 3–5 points behind, and nothing here proves RL recovers that. This is a
prediction, not a result. To start from v1 or from the base model instead:

```bash
python scripts/05_merge_lora.py --lora outputs/sft_lora --out outputs/sft_merged_v1
python scripts/06_grpo.py --model outputs/sft_merged_v1 --max-completion-tokens 1024 ...
python scripts/06_grpo.py --model Qwen/Qwen3-1.7B     --max-completion-tokens 1024 ...   # no warm start
```

"SFT warm start vs none" is one of the ablations in the brief, so running both is on plan.

## If you want a better SFT (not done — would need more training runs)

* Train on gold SQL but **normalise its style first** (strip `T1`/`T2` aliases, quote
  identifiers) so the model does not inherit Spider's annotation habits.
* Have the rationale **cite schema lines** ("`Phone` is in `schools`") rather than narrate.
* Lower the dose: 1 epoch, or lr 5e-5 — v2's validation loss was still falling, but the
  behaviour change was already large.
* Or skip SFT: the base model's format compliance is already 91–96%.
