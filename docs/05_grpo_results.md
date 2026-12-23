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

## Revisiting "why did the warm start help?" (follow-up analysis)

The four hypotheses above were written before checking them. Checked against the saved
dev outputs (8 samples per question), the picture is different and simpler.

**1. Most of the "+11 from GRPO" is repair, and the repair is one specific habit.**
SFT v2 wrote `AS T1` / `AS T2` aliases in 30% of Spider queries and 48% of BIRD queries,
and 74% of its "no such column" errors were in aliased queries. After GRPO the alias rate
is 0.1% / 0.5% - the habit is gone, and the error rate is back at base level. So
"+8 points in 50 steps from SFT vs +0 from base" compared a model with an easy, loud bug
to fix against one without; it is not evidence that RL *learns better* from the SFT model.
The fair number is the gain over the base model: +6.6 Spider, +3.8 BIRD.

**2. Where that gain over base comes from** (8-sample pass@1, points):

| Questions that... | Spider n | Spider gain | BIRD n | BIRD gain |
|---|---|---|---|---|
| both base and SFT v2 could solve at least once | 784 | +4.2 | 779 | +1.9 |
| only SFT v2 could solve | 76 | +2.3 | 117 | +1.3 |
| only base could solve | 33 | -0.2 | 80 | -0.2 |
| neither could solve | 141 | +0.3 | 558 | +0.9 |

* About a third of the gain is on questions only the SFT model could solve. GRPO did not
  improve those (pass rate 0.32 -> 0.31 on Spider, 0.24 -> 0.17 on BIRD); it kept them
  while fixing the aliases. **That part of the gain is knowledge the gold-SQL supervision
  put in, not something RL found.** This is the explanation the original list missed.
* The rest is consistency on questions both models could already solve (Spider: base
  0.84 -> 0.90). Base + GRPO did *not* get this in 50 steps, and this is the part that is
  not explained. The earlier hypotheses bear on it only weakly: the SFT model did start
  with more mixed-outcome groups (4% no-signal groups in the first 10 steps vs 28% for
  base, on the same training questions), but base still had signal in ~75% of groups.
  "KL moved less" is a symptom, not a cause. "Longer completions dilute the update" was
  never tested.

**What is and is not established**

* Established: SFT v2 + GRPO > base > SFT v2 alone, and base + GRPO (50 steps, these
  settings) = base.
* Not established: that the SFT warm start makes RL itself work better. The missing
  controls are base + GRPO for the full 150 steps at the same 768-token cap (now done -
  ablation 3 below), a second seed of each, and GRPO from SFT v1 (base-like behaviour,
  no gold SQL).

## Ablation 2 — 400 steps, shuffled (`grpo_long`)

Run: from `outputs/sft_merged`, 400 steps (25,600 rollouts, 3,200 questions = 96% of the
pool, 3.6 h). The command line was not recorded; the log shows the questions were
**shuffled, not curriculum-ordered** (training reward starts at 0.22 instead of 0.6-0.8),
with solved questions skipped. So this run differs from `grpo_main` in two ways: length
and ordering.

| Model | Spider pass@1 (8) | Spider pass@8 | BIRD pass@1 (8) | BIRD pass@8 | Tokens (Spider, BIRD) | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|
| base | 64.9 | 79.0 | 39.2 | 56.0 | 632, 900 | 53.5 | 70.1 |
| SFT v2 | 60.2 | 83.2 | 31.4 | 58.4 | 327, 464 | 54.4 | 74.6 |
| SFT v2 + GRPO, 150 steps, curriculum | **71.5** | 82.4 | **43.0** | **59.7** | 498, 726 | 54.1 | 79.9 |
| SFT v2 + GRPO, 400 steps, shuffled | 65.8 | **84.8** | 34.1 | 56.5 | **168, 207** | 54.0 | 77.2 |

Greedy: 67.6 Spider / 34.7 BIRD (150-step run: 70.3 / 42.7).

**More steps made it worse**: 5.7 points below the 150-step run on Spider and 8.9 on BIRD,
where it is also 5 points below the untrained base model. It improved on its SFT starting
point (+5.6 / +2.7) but far less than the shorter run did.

What happened is visible in one column: **answers shrank to ~170-200 tokens**, a third of
the 150-step run's. Format compliance is 100% and truncation 0%. The policy optimised
being short, valid and well-formed. The 150-step run went the other way (300 -> 550
tokens in training) and that is the one that got accurate.

The training log looked healthy throughout, which is the instructive part:

| Steps | Training exec match | Mean length | Hit token cap | Groups with no signal | KL |
|---|---|---|---|---|---|
| 1-40 | 0.22 | 341 | 11.6% | 5% | 0.004 |
| 161-200 | 0.28 | 247 | 3.1% | 9% | 0.044 |
| 361-400 | 0.39 | 210 | 1.3% | 20% | 0.071 |

Training reward rose steadily (0.22 -> 0.39) on questions seen once each, and dev accuracy
still ended below the shorter run. Rising training reward did not mean a better model.

**Likely mechanism (consistent with the log, not directly verified):** shuffling means
about 60% of each batch is questions the model cannot solve. In those groups all eight
samples score 0 on execution, so the only differences between them are the small shaping
terms: +0.1 valid SQL, +0.1 format, -0.2 truncation. GRPO divides advantages by the
group's standard deviation, which blows those 0.1-0.2 differences up to full-size
advantages. The tell is the "groups with no signal" column: only 5% at the start although
78% of rollouts were wrong - so most groups were being trained on shaping terms alone.
Hundreds of steps of "avoid truncation, emit something valid" teaches brevity, and for
this model brevity costs accuracy (docs/03). In the curriculum run the early batches were
mostly solvable questions, so execution match dominated the group differences.

This is the reward-shaping failure the brief asks about, found by accident: the partial
credit was sized so it could never outweigh a correct answer *within one sample*, but
per-group normalisation removes that guarantee whenever no sample in the group is correct.

Not separated by this run: length vs ordering (both changed), and whether an earlier
checkpoint was better (only steps 250-400 were kept; none evaluated). The direct tests are
`--reward binary` with the same shuffled setup (all-wrong groups then carry zero gradient),
and a 400-step curriculum run.

### Replicate of ablation 2 (`grpo_long_curr`)

Run: `06_grpo.py --run-name grpo_long_curr --max-steps 400 --skip-solved --no-curriculum`.
Despite the name, `--no-curriculum` means this run is **shuffled**, i.e. the same
configuration as `grpo_long`. The logs confirm it: both runs saw the same questions in
the same order (per-step training reward correlates 0.86, the first steps are identical).
It is therefore a second sample of the same experiment, not a curriculum run. It also
confirms that `grpo_long` was run with these flags.

| Model | Spider pass@1 (8) | Spider pass@8 | BIRD pass@1 (8) | BIRD pass@8 | Tokens (Spider, BIRD) | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|
| SFT v2 + GRPO, 150 steps, curriculum | **71.5** | 82.4 | **43.0** | **59.7** | 498, 726 | 54.1 | 79.9 |
| 400 steps, shuffled - run 1 (`grpo_long`) | 65.8 | 84.8 | 34.1 | 56.5 | 168, 207 | 54.0 | 77.2 |
| 400 steps, shuffled - run 2 (`grpo_long_curr`) | 67.6 | 83.9 | 36.4 | 56.5 | 168, 210 | 53.6 | 80.5 |

Greedy, run 2: 69.0 Spider / 35.3 BIRD (run 1: 67.6 / 34.7).

* **The result replicates.** Both runs collapse to ~170-210-token answers with ~100%
  format compliance, and both end well below the 150-step curriculum run (3.9-5.7 points
  on Spider, 6.6-8.9 on BIRD) and below the base model on BIRD (39.2).
* **Two identical training runs differ by about 2 points** (1.8 Spider, 2.3 BIRD). This is
  the first direct measurement of training-run noise in this project, and it is larger
  than evaluation noise. Differences of 2-3 points between single runs elsewhere in this
  document - including the ~3-point warm-start advantage in ablation 3 - should be read
  with that in mind.
* Training logs are near-identical too: reward 0.21 -> 0.40, length 350 -> 216 tokens.

Still not run: a 400-step **curriculum** run (drop `--no-curriculum`), which is what would
separate "too many steps" from "shuffled ordering".

## Ablation 3 — no SFT warm start, full length (`grpo_nosft150`)

Run: `06_grpo.py --run-name grpo_nosft150 --model Qwen/Qwen3-1.7B --max-steps 150 --skip-solved`.
Same steps, token cap (768), curriculum and question order as `grpo_main`; the only
difference is the starting model. This is the like-for-like control that ablation 1 was not.

| Model | Spider pass@1 (8) | Spider pass@8 | BIRD pass@1 (8) | BIRD pass@8 | Truncated (Spider, BIRD) | Tokens (Spider, BIRD) | MMLU | GSM8K |
|---|---|---|---|---|---|---|---|---|
| base | 64.9 | 79.0 | 39.2 | 56.0 | 3.9%, 9.5% | 632, 900 | 53.5 | 70.1 |
| base + GRPO, 50 steps (1,024 cap) | 65.7 | 80.0 | 39.1 | 56.5 | 3.7%, 8.9% | 655, 904 | 54.3 | 70.8 |
| **base + GRPO, 150 steps** | 68.0 | 79.9 | 40.0 | 57.0 | 0.8%, 3.1% | 472, 658 | 53.8 | 76.6 |
| **SFT v2 + GRPO, 150 steps** | **71.5** | **82.4** | **43.0** | **59.7** | 1.4%, 4.5% | 498, 726 | 54.1 | 79.9 |

Greedy: base + GRPO 150 steps 67.9 / 40.5; SFT v2 + GRPO 70.3 / 42.7.

**1. GRPO from the base model does work, given enough steps** - on Spider. +3.1 points
(64.9 -> 68.0). On BIRD the gain is +0.8, inside the noise. The 50-step result in
ablation 1 ("no gain") was too short a run, not evidence that RL from base is futile.

**2. The warm start is still worth about 3 points on both benchmarks** at equal settings
(71.5 vs 68.0, 43.0 vs 40.0). One seed per arm, so "about 3" could be 1 or 5, but both
benchmarks and both decoding modes agree on the direction.

**3. What RL taught the base model is mostly "finish your answer".** Outcome shares over
all 8 samples:

| | Spider: base -> base + GRPO | BIRD: base -> base + GRPO |
|---|---|---|
| correct | 64.9 -> 68.0 (+3.1) | 39.2 -> 40.0 (+0.8) |
| ran out of tokens | 3.9 -> 0.8 (-3.1) | 9.5 -> 3.1 (-6.4) |
| runs, wrong result | 27.3 -> 27.0 | 35.6 -> 38.5 (+2.9) |
| no such column | 2.8 -> 3.2 | 11.0 -> 12.6 (+1.6) |

Reasoning got ~27% shorter (441 -> 323 words on Spider) and truncation nearly vanished.
On Spider the answers that used to be cut off became correct ones, which accounts for
essentially the whole gain. On BIRD they became wrong answers instead. The other error
categories did not improve. So from the base model, 150 steps of GRPO bought brevity, not
better SQL. (Empty-gold accuracy 90.8% vs 85.2% for base, no always-false filters: no sign
of reward hacking.)

**4. Correction to the follow-up analysis above.** There, the gain on "questions only
SFT v2 could solve" (+2.3 Spider, +1.3 BIRD) was attributed to knowledge from gold-SQL
supervision. Base + GRPO also gains on those same questions without ever seeing SFT
(+1.0 Spider, +0.8 BIRD) - a question the base model missed in 8 samples is not one it
cannot solve. So at most about half of that share is attributable to SFT. The larger
difference between the two arms is on questions both starting models could solve:
+4.2 vs +2.2 on Spider, +1.9 vs -0.2 on BIRD.

**Where that leaves "why does the warm start help?"** Still open. What the data supports:
the SFT-started run ends ~3 points higher at equal budget; a small part of that is extra
coverage from gold SQL; most is higher consistency on commonly solvable questions, and no
measurement here explains why. A second seed per arm is the cheapest way to find out how
much of the 3 points is real.

## Ablations 4 and 5 — KL off, and zero-result questions in training (seed sweep)

Run: `scripts/run_seed_sweep.sh`, three settings x seeds 1 and 2. All start from SFT v2, 150
steps, curriculum, `--skip-solved`. The seed changes question order within a difficulty tier,
LoRA initialisation and rollout sampling. Generated tables: `results/grpo_sweep_summary.md`.

| Setting | Spider pass@1 (8) s1, s2 | Spider pass@8 | BIRD pass@1 (8) s1, s2 | BIRD pass@8 | Tokens (Spider, BIRD) | MMLU | GSM8K s1, s2 |
|---|---|---|---|---|---|---|---|
| default KL 0.01 (`kl001`) | 71.2, 70.3 | 82.2 | 42.4, 42.3 | 59.1 | 468, 688 | 54.7 | 80.7, 79.4 |
| KL off (`kl0`) | 69.5, 69.9 | 80.0 | 41.9, 41.2 | 58.2 | 314, 441 | 54.2 | 83.1, 84.2 |
| zero-result questions kept (`emptygold`) | 71.3, 69.9 | 82.2 | 42.6, 41.0 | 58.6 | 446, 638 | 54.0 | 80.6, 79.5 |
| *base* | *64.9* | *79.0* | *39.2* | *56.0* | *632, 900* | *53.5* | *70.1* |
| *`grpo_main` (seed 0, default KL)* | *71.5* | *82.4* | *43.0* | *59.7* | *498, 726* | *54.1* | *79.9* |

Single columns are the mean of the two seeds.

**1. The main result replicates.** Default-KL runs give 70.3-71.5 on Spider and 42.3-43.0 on
BIRD across three seeds (counting `grpo_main`), about +6 and +3 over base. All three also beat
the single base-start run (68.0 / 40.0, ablation 3), so the warm-start advantage looks less
like luck than it did, though the base-start arm still has only one seed.

**2. Turning KL off costs little accuracy, if any.** Mean difference -1.0 on Spider and -0.8 on
BIRD. Both `kl0` runs are below all default-KL runs on both datasets, which makes a small real
loss plausible, but a one-point gap from two seeds is not proof.

**3. What KL clearly changes is answer length.** Without it answers are about a third shorter
(261-367 vs 466-470 tokens on Spider), truncation is nearly gone, and more answers run but are
wrong (BIRD 40.8% vs 37.2%). Pass@8 on Spider is also about 2 points lower. This is a mild form
of the drift towards short answers seen in the 400-step runs. The two `kl0` seeds differ
from each other in length far more than the default-KL seeds do.

**4. KL did not protect general ability here - there was nothing to protect.** MMLU is flat in
every arm, and GSM8K is *higher* without KL (83.1, 84.2 vs 79.4-80.7). The cause was not
investigated.

**5. Training on zero-result questions did not produce visible reward hacking.** About 19% of
training questions had an empty gold result, where any query returning nothing earns +1.

| Check on dev | default KL s1, s2 | zero-result kept s1, s2 |
|---|---|---|
| query returns nothing although gold is not empty, Spider | 1.9, 1.8 | 1.6, 2.7 |
| same, BIRD | 5.8, 5.3 | 5.6, 5.7 |
| accuracy on the 49 empty-gold Spider questions (8 samples) | 87.8, 88.3 | 90.8, 90.3 |
| always-false filters among correct answers | 0, 0 | 0, 0 |

Seed 2's 2.7% on Spider is the only number pointing the other way, and seed 1 is the lowest of
all four. Accuracy is unchanged within noise (-0.2 Spider, -0.5 BIRD). So the loophole is real
in the reward function, but 150 steps from a model that already writes sensible SQL did not
find it. Longer runs, or a larger share of such questions, could still do so. There is no
accuracy benefit from including them either, so excluding them stays the default.
Training reward ends higher in this arm (0.57-0.58 vs 0.43-0.46 over the last 25 steps), but
the arms see different questions, so that comparison means nothing by itself.

## What these runs do not tell you

Two seeds per arm can only show differences of several points. The reward terms, group size
and larger KL values (0.1) have not been tested, nor has a 400-step curriculum run, and the
base-start arm has one seed. IFEval is not implemented.
