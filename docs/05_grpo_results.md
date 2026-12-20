# 05 — GRPO results (`grpo_main`)

Run: `06_grpo.py --run-name grpo_main --max-steps 150` from `outputs/sft_merged` (SFT v2),
defaults otherwise (group 8, 8 prompts/step, β = 0.01, lr 2e-5, shaped reward, curriculum).
The exact command line was not recorded; the low share of no-signal groups in the first
steps (8%, vs 62% in the smoke test) suggests `--skip-solved` was on.
150 steps = 9,600 rollouts over 1,200 training questions, 79 minutes.

![GRPO training curves](figures/grpo_curves.png)

## Headline

Zero-shot with reasoning. "pass@1" is the 8-sample average at T = 0.7 (the low-noise
number); greedy in brackets.

| Model | Spider pass@1 | Spider pass@8 | BIRD pass@1 | BIRD pass@8 | Distinct SQL / 8 (Spider, BIRD) | Tokens (Spider, BIRD) |
|---|---|---|---|---|---|---|
| base | 64.9 (64.5) | 79.0 | 39.2 (38.6) | 56.0 | 3.8, 4.8 | 632, 900 |
| SFT v2 | 60.2 (61.6) | 83.2 | 31.4 (33.3) | 58.4 | 5.4, 6.4 | 327, 464 |
| **SFT v2 + GRPO** | **71.5 (70.3)** | 82.4 | **43.0 (42.7)** | **59.7** | 3.5, 4.7 | 498, 726 |
| checkpoint-50 (greedy only) | (69.4) | – | (41.7) | – | | 498, 733 |

* **+11.3 / +11.6 points over the SFT model, +6.6 / +3.8 over the base model.** Far outside the ±1–2 noise band.
* BIRD by difficulty (base → GRPO): simple 47.3 → 51.1, moderate 28.9 → 32.7, challenging 20.8 → 24.5.
* **Most of the gain arrived in the first 50 steps** (69.4 / 41.7 greedy at step 50 vs 70.3 / 42.7 at 150).
  The last 100 steps bought about one point — within noise.

Regression: MMLU 53.5 → 54.4 → 54.1, GSM8K 70.1 → 74.6 → **79.9** (base → SFT → GRPO). No loss
of general ability; the GSM8K rise was not investigated.

## What RL actually changed

| Outcome (all 8 samples) | Spider: base / SFT / GRPO | BIRD: base / SFT / GRPO |
|---|---|---|
| correct | 64.9 / 60.2 / **71.5** | 39.2 / 31.4 / **43.0** |
| runs, wrong result | 27.3 / 25.3 / 23.5 | 35.6 / 35.6 / 37.1 |
| error: no such column | 2.8 / 11.9 / **2.8** | 11.0 / 24.7 / **10.3** |
| ran out of tokens | 3.9 / 0.9 / 1.4 | 9.5 / 2.7 / 4.5 |

1. **It undid the damage SFT v2 did.** The "no such column" errors that SFT introduced are
   back at base level. Reading the outputs, the policy dropped the `T1`/`T2` alias habit
   and writes `member.last_name` style queries again. This was the bet made in docs/03 —
   execution errors are a dense signal — and it paid off.
2. **It re-learned to think longer.** Reasoning went from 214 → 340 words (Spider) and
   288 → 473 (BIRD), although the reward *penalises* hitting the length cap. The rise in
   completion length seen in the training log was this, not rambling: truncation on dev is
   only 1.4% / 4.5%. The policy found the length where reasoning pays for itself — longer
   than the SFT model, ~20% shorter than base.
3. **Consistency improved; coverage did not.** Questions solved 8/8: 314 → 585 (Spider),
   125 → 364 (BIRD). Questions solved 0/8: 174 → 182 and 638 → 618 — unchanged. pass@8
   barely moved. GRPO converted "sometimes right" into "reliably right"; it did not learn
   to solve questions it could never solve. That is the expected signature (docs/02 point
   3) and it means the remaining headroom is ~11 (Spider) / ~17 (BIRD) points of pass@8 − pass@1.
4. **Diversity collapsed as predicted**: distinct queries per 8 samples 5.4 → 3.5 and 6.4 → 4.7.

## Reward-hacking audit (first pass, automated + 4 samples read)

| Check | Finding |
|---|---|
| Empty-gold questions (49 in Spider dev) | 88.8% vs 70.7% on the rest — but base shows the same gap (85.2 vs 63.9). They are easier questions, not exploited ones |
| Always-false filters (`1=0`, `LIMIT 0`, `WHERE false`) among correct answers | 0 |
| Query shape | SQL length 119 → 110 chars (Spider), 166 → 150 (BIRD); joins per query back to base level. No drift toward degenerate queries |
| Empty or boilerplate reasoning (< 15 words) | 0% |
| Newly correct on BIRD greedy | 231 gained, 87 lost. The 4 read at random were real fixes: right table, right join key, dropped an extra column, `AVG` on the right column |

Nothing suspicious found. This is not a full audit: four hand-read samples is thin, and
hard-coded literals were not checked. Read ~30 more from
`results/grpo_main/zs_think_greedy__bird_dev.jsonl` before trusting it. Note also that
empty-gold questions were *excluded from RL training*, so this run could not have learned
that hack; `--keep-empty-gold` is the experiment that tests it.

## Ablation 1 — no SFT warm start (`grpo_nosft`)

Run: `06_grpo.py --run-name grpo_nosft --model Qwen/Qwen3-1.7B --max-steps 50
--max-completion-tokens 1024` (base model, no SFT). Fair comparison point for the main run
is its **step-50 checkpoint**.

| Model | Spider greedy | Spider pass@1 (8) | Spider pass@8 | BIRD greedy | BIRD pass@1 (8) | BIRD pass@8 | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|---|
| base | 64.5 | 64.9 | 79.0 | 38.6 | 39.2 | 56.0 | 53.5 | 70.1 |
| **base + GRPO, 50 steps** | 64.1 | 65.7 | 80.0 | 38.5 | 39.1 | 56.5 | 54.3 | 70.8 |
| SFT v2 + GRPO, step 50 | 69.4 | – | – | 41.7 | – | – | – | – |
| SFT v2 + GRPO, step 150 | 70.3 | 71.5 | 82.4 | 42.7 | 43.0 | 59.7 | 54.1 | 79.9 |

**GRPO from the base model changed nothing measurable.** Every number is within 1 point of
the base model. The adapter is real and applied (only 1 of 2,568 greedy outputs is
identical to base; LoRA weight norm 0.59 vs 0.63 for the main run at step 50), but the
changes are symmetric noise: on Spider 65 questions flipped right→wrong and 61 wrong→right;
on BIRD 95 and 94. Error mix, answer length, truncation and diversity are all unchanged.

So the same algorithm, same step count, same learning rate gave **+8 points from the SFT
model** (61.6 → 69.4 greedy on Spider, 33.3 → 41.7 on BIRD) and **+0 from the base model**.
And the SFT-started run did not merely climb back to base: it ended 5–7 points above it.
The warm start that looked like a mistake in docs/03 is what made RL work.

Why — these are hypotheses consistent with the logs, not things this run proves:

* **The SFT model had fixable, loudly-signalled errors.** A quarter of its BIRD samples
  died with "no such column"; within a group that is a clean right/wrong contrast on a
  specific, local mistake. The base model's failures are mostly "runs, wrong result" after
  600 words of reasoning — much harder credit assignment.
* **The SFT model sampled more diversely** (5.4 vs 3.8 distinct queries per 8), so groups
  contained more genuinely different attempts to compare.
* **The base policy moved less.** KL to the reference reached 0.012 at step 50 vs 0.053 in
  the main run, with a smaller average gradient norm (0.14 vs 0.20), for the same lr.
* **Longer completions dilute the update.** ~625 tokens per rollout vs ~400, and 12% hit
  the cap (vs 7%).

Confounds to keep in mind: one seed each; the completion cap differed (1,024 vs 768); 50
steps may simply be too few from this starting point, and a higher lr might be needed.
"GRPO from base does not work" is not established — "it does not work with these settings
in 50 steps" is.

Correction to a statement above: "consistency improved, coverage did not" was measured
against the SFT model. Against the **base** model, the main run did improve coverage:
never-solved questions fell 217 → 182 (Spider) and 675 → 618 (BIRD), and pass@8 rose 3.4
and 3.7 points. `grpo_nosft` left them at 207 and 667.

Audit of `grpo_nosft`: no always-false filters among correct answers, empty-gold accuracy
unchanged from base (83.9% vs 85.2%). Nothing to find in a model that did not change.

## What this run does not tell you

It is one run with one seed. It shows SFT v2 + GRPO works; it does not show *which
ingredient* mattered beyond the warm start (ablation 1 above):
which of the reward terms, the KL penalty, the curriculum or the group size mattered. Those
ablations have not been run.
