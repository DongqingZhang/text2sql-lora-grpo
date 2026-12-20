# 04 — The RL stage (GRPO): how to run it and what to look for

Everything up to the SFT warm start is done and evaluated. The GRPO script is written and
smoke-tested for 3 steps (the end of this file says exactly what was and was not verified), but
**no real RL training has been run** — that part is yours.

## The algorithm in five lines

For each training step:

1. Take `P` questions. For each, sample `G` completions from the current policy (vLLM).
2. Execute each completion's SQL in the sandbox → reward `r` (`src/t2sql/reward.py`).
3. Advantage of sample *j* for question *i*: `A_ij = (r_ij − mean_i) / std_i`.
   The baseline is *the group's own mean* — "how do I usually do on this exact question?"
   — so no value network is needed. If all `G` samples get the same reward, `A = 0`
   and the question contributes nothing. **GRPO only learns from questions where samples
   disagree** — which is why pass@k > pass@1 (docs/02) is the fuel.
4. Loss: `−A_ij · ratio`, PPO-clipped, where `ratio = π_new / π_old` on the sampled tokens.
5. Plus `β · KL(π ‖ π_ref)`, with `π_ref` = the frozen SFT model, to stop drifting.

## Running it

```bash
# 1. fold the SFT adapter into the weights (already done: outputs/sft_merged = v2)
python scripts/05_merge_lora.py --lora outputs/sft_lora_v2 --out outputs/sft_merged

# 2. main run. ~150 steps x 64 completions = 9,600 rollouts.
python scripts/06_grpo.py --run-name grpo_main --max-steps 150 --skip-solved

# 3. evaluate (the adapter is LoRA on top of the *merged* model)
python scripts/02_eval.py --tag grpo_main --model outputs/sft_merged \
    --lora outputs/grpo_main/final --max-tokens 2048 \
    --settings zs_think_greedy zs_think_sample8
python scripts/07_regression_eval.py --tag grpo_main --model outputs/sft_merged --lora outputs/grpo_main/final
```

Defaults in `06_grpo.py`, and why:

| Setting | Default | Reasoning |
|---|---|---|
| group size `G` | 8 | lower end of the 8–16 in the brief; halves rollout cost vs 16 |
| prompts per step `P` | 8 | 64 completions per optimiser step |
| `--micro-batch` | 4 | memory only (≈4.6 MB/token); gradients are accumulated to 64 |
| max completion tokens | 768 | SFT model averages far less; anything longer is rambling and gets −0.2 |
| learning rate | 2e-5, constant after 5 warm-up steps | RL updates are noisy; 10× below the SFT rate |
| `β` (KL) | 0.01 | ablate 0 / 0.01 / 0.1 |
| temperature | 1.0 | exploration; group members must differ or advantages are zero |
| curriculum | on | sorted by `base_pass_rate` (from step 3), solved-most-often first |
| empty-gold questions | dropped | they are a free +1 for `WHERE 1=0` (docs/01) |
| RL pool | `train_pool.jsonl`, prompts ≤ 2,048 tokens | the same 6,000 questions used for SFT |

A caveat about the curriculum as implemented: the dataset is ordered once and
`max_steps × P` questions are consumed from the front. With 150 steps × 8 = 1,200
questions you only ever see the easy end of the pool (5,315 questions, or 3,346 with
`--skip-solved`). Either train longer,
or subsample the pool evenly across difficulty before sorting — a good first improvement.

## What to watch in the logs

TRL logs each reward function separately (`rewards/exec_match/mean`, `rewards/valid_sql/mean`,
`rewards/format_bonus/mean`, `rewards/penalties/mean`), plus `kl` and `completions/mean_length`.

| Signal | Healthy | Warning sign |
|---|---|---|
| `exec_match` | climbs slowly, noisy | flat at step 50+ → lr too low or groups have no variance |
| `format_bonus` | stays ≈ 0.1 | rises while `exec_match` is flat → optimising the bonus, not the task |
| `valid_sql` | falls as `exec_match` rises (it only counts valid-but-wrong) | rises steadily → learning "safe" queries that run but do not answer |
| `mean_length` | drifts down gently | collapses to tens of tokens → reasoning abandoned; or pinned at 768 → rambling |
| `kl` | small, growing slowly | jumps → policy left the reference; lower lr or raise β |
| `frac_reward_zero_std` | well below 1 | near 1 → every group is all-right or all-wrong; nothing to learn from |

Because of the curriculum, the mean reward *will fall over time for a reason that has
nothing to do with learning* (questions get harder). Judge progress on the fixed dev
sets, not on the training reward curve.

## The experiments the brief asks for

| Ablation | Command change | What you expect to learn |
|---|---|---|
| Reward shaping | `--reward binary` | does partial credit speed up early learning, or invite gaming? |
| KL coefficient | `--beta 0`, `0.01`, `0.1` | SQL accuracy vs. GSM8K/MMLU regression trade-off |
| Group size | `--group-size 4`, `8`, `16` (keep `P×G` fixed for a fair comparison) | advantage-estimate quality vs. question diversity |
| Warm start | `--model Qwen/Qwen3-1.7B` | is SFT needed at all for a model that already knows the format? |
| Curriculum | `--no-curriculum` | |
| Empty gold | `--keep-empty-gold` | direct test of the reward hack |
| pass@1 vs pass@k | compare `zs_think_sample8` before/after | RL usually raises pass@1 and *lowers* pass@8 and `distinct_sql` |

With ±1–2 points of evaluation noise (docs/02), a single 150-step run per arm will not
separate small effects. Compare on the 8-sample pass@1, and budget for the fact that
several of these ablations may come out as "no measurable difference".

## Reward-hacking audit — a concrete procedure

After training, the per-sample files `results/<tag>/*.jsonl` hold `text`, `pred_sql`,
`correct`, `status`, `reward` for every completion. Look at:

1. **Correct on empty-gold questions** (`gold_nrows == 0`, 49 in Spider dev): did accuracy
   there rise much faster than elsewhere? Read those queries — look for impossible
   filters.
2. **Newly correct** (wrong before RL, right after): read 30 at random. Is the SQL a
   genuinely better query, or a coincidental match (e.g. `LIMIT 1` hitting the right row,
   `COUNT(*)` matching a small number)?
3. **Hard-coded values**: literals in `pred_sql` that appear in neither the question nor
   the hint.
4. **Reasoning that does not match the SQL**: the `<think>` text earns the format bonus
   whatever it says. Check it has not degenerated into boilerplate.
5. **Query shape drift**: average `pred_sql` length and number of joins before vs after.

## Regression checks

`07_regression_eval.py` covers GSM8K and a 1,000-question MMLU sample. Baselines are in
docs/03. IFEval is not implemented: it needs Google's rule checkers. The simplest route is
`uv pip install lm-eval` and running its `ifeval` task against a vLLM OpenAI-compatible
server (`vllm serve outputs/sft_merged --attention-backend TRITON_ATTN` — check the exact
flag with `vllm serve --help`, I have not run the server on this machine).

## What was verified about `06_grpo.py`

A 3-step smoke run (`--max-steps 3`) on `outputs/sft_merged` completed without errors:

* vLLM colocated rollouts, reward execution, KL to the reference, LoRA update and adapter
  saving all work. ~25 s per step with the defaults → **150 steps ≈ 65 minutes**.
* The saved adapter loads in `02_eval.py` with `--model outputs/sft_merged --lora …/final`.
* Logged at those 3 steps: `exec_match` 0.66–0.91, `format_bonus` 0.10, `kl` ≈ 0.001,
  mean completion length 219–247 tokens, nothing truncated.
* `frac_reward_zero_std` was **0.625** on steps 2–3: five of eight groups had identical
  rewards and taught nothing. That is the curriculum starting on questions the model
  always solves. `--skip-solved` drops them (pool 5,315 → 3,346 questions) — recommended.

Not verified: anything about learning. Three steps with a warming-up learning rate say
nothing about whether accuracy improves, whether the default lr/β are good, or whether
the run is stable at step 100. `--skip-solved` was checked only as far as building the
dataset. The other ablation flags (`--reward binary`, `--beta`, `--group-size`,
`--no-curriculum`, `--keep-empty-gold`, a different `--model`) have not been run at all.
