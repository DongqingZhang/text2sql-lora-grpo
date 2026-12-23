"""Step 6 - GRPO with execution reward (TRL GRPOTrainer + colocated vLLM rollouts).

One training step, in words:
  1. take P prompts; sample G completions for each with vLLM          (the "group")
  2. run every completion's SQL in the sandbox -> reward r_ij          (src/t2sql/reward.py)
  3. advantage  A_ij = (r_ij - mean_j r_ij) / std_j r_ij               (normalised *within* the
     group: the baseline is "how the model usually does on this very question", so no
     value network is needed, and a group where all G samples get the same reward
     contributes zero gradient)
  4. maximise  A_ij * log pi(completion_ij)  with PPO-style clipping,
     minus  beta * KL(pi || pi_ref)  where pi_ref is the frozen SFT model.

Every ablation named in instructions.txt is one flag here:
  --reward binary|shaped     reward shaping
  --beta 0 / 0.01 / 0.1      KL coefficient
  --group-size 4 / 8 / 16    group size
  --model Qwen/Qwen3-1.7B    no SFT warm start (default is the merged SFT model)
  --no-curriculum            shuffled instead of easy -> hard
  --keep-empty-gold          include questions whose gold query returns zero rows
  --seed N                   repeat a run with different randomness
  --skip-solved              drop questions the base model always solves (no learning signal)

Usage (after 05_merge_lora.py):
  python scripts/06_grpo.py --run-name grpo_main --max-steps 150
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# --- machine-specific workaround -------------------------------------------------
# TRL constructs the vLLM engine itself. On this machine vLLM's default flash-attn
# kernels do not load (driver/toolchain mismatch, see docs/01), so inject the Triton
# attention backend into every `vllm.LLM(...)` call before TRL imports it.
import vllm  # noqa: E402

_OrigLLM = vllm.LLM
SAMPLER_SEED = 0        # set from --seed in main()


class _PatchedLLM(_OrigLLM):
    def __init__(self, *a, **kw):
        kw.setdefault("attention_config", {"backend": "TRITON_ATTN"})
        # TRL hard-codes the engine seed to the process index (always 0 here), so without
        # this the rollout sampler would ignore --seed.
        kw["seed"] = kw.get("seed", 0) + SAMPLER_SEED
        super().__init__(*a, **kw)


vllm.LLM = _PatchedLLM
# ---------------------------------------------------------------------------------

from t2sql.data import load_processed  # noqa: E402
from t2sql.prompts import build_messages  # noqa: E402
from t2sql.reward import RewardConfig, score_completion  # noqa: E402
from t2sql.sql_exec import run_many  # noqa: E402


def build_dataset(curriculum: bool, drop_empty_gold: bool, tokenizer, max_prompt_tokens: int,
                  skip_solved: bool = False, seed: int = 0):
    """train_pool.jsonl (written by 03_build_sft_data.py) carries `base_pass_rate`.

    Curriculum = sort by it, descending: questions the base model usually solves come
    first (dense reward, stable early updates), never-solved ones last.
    """
    import random
    from datasets import Dataset
    pool = load_processed("train_pool")
    if drop_empty_gold:
        # Reward-hacking hygiene: with an empty gold result, any query returning nothing
        # earns +1. Don't hand the optimiser that shortcut.
        pool = [e for e in pool if e["gold_nrows"] > 0]
    if skip_solved:
        # Questions the base model solved 4/4 times mostly produce groups where every
        # sample is right -> zero advantage -> wasted rollouts (62% of groups in the
        # smoke test, which starts at the easy end of the curriculum).
        pool = [e for e in pool if e["base_pass_rate"] < 1.0]
    # Training memory is ~4.6 MB per token, so very wide schemas are dropped from RL.
    pool = [e for e in pool if len(tokenizer.apply_chat_template(
        build_messages(e), add_generation_prompt=True, tokenize=True)) <= max_prompt_tokens]
    random.Random(seed).shuffle(pool)
    if curriculum:
        pool.sort(key=lambda e: -e["base_pass_rate"])       # stable sort keeps the shuffle within ties
    print(f"zero-result (empty gold) questions in the RL pool: "
          f"{sum(e['gold_nrows'] == 0 for e in pool)} of {len(pool)}")
    return Dataset.from_list([dict(prompt=build_messages(e), db_path=e["db_path"], sql=e["sql"],
                                   ex_id=e["id"]) for e in pool])


def make_reward_funcs(cfg: RewardConfig, max_completion_tokens: int):
    """TRL wants a list of functions, each returning one float per completion, and logs
    each one separately. We expose the components as separate functions (so the logs
    show *which* part of the reward is moving) but execute the SQL only once per batch
    via a small memo."""
    memo = {"key": None, "scores": None}

    def _scores(completions, completion_ids, db_path, sql):
        key = id(completions)
        if memo["key"] != key:
            texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
            jobs = list(zip(texts, completion_ids, db_path, sql))
            memo["scores"] = run_many(
                lambda j: score_completion(j[0], {"db_path": j[2], "sql": j[3]}, cfg,
                                           truncated=len(j[1]) >= max_completion_tokens),
                jobs, workers=16)
            memo["key"] = key
        return memo["scores"]

    def exec_match(completions, completion_ids, db_path, sql, **kw):
        return [cfg.w_correct * s["correct"] for s in _scores(completions, completion_ids, db_path, sql)]

    def valid_sql(completions, completion_ids, db_path, sql, **kw):
        return [cfg.w_valid * (s["valid"] and not s["correct"])
                for s in _scores(completions, completion_ids, db_path, sql)]

    def format_bonus(completions, completion_ids, db_path, sql, **kw):
        return [cfg.w_format * s["format"] for s in _scores(completions, completion_ids, db_path, sql)]

    def penalties(completions, completion_ids, db_path, sql, **kw):
        return [cfg.penalty_truncated * s["truncated"]
                + cfg.penalty_timeout * (s["status"] in ("timeout", "too_many_rows"))
                for s in _scores(completions, completion_ids, db_path, sql)]

    return [exec_match, valid_sql, format_bonus, penalties]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="grpo_main")
    ap.add_argument("--model", default=str(ROOT / "outputs" / "sft_merged"))
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.01, help="KL coefficient to the reference model")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--reward", choices=["shaped", "binary"], default="shaped")
    ap.add_argument("--max-completion-tokens", type=int, default=768)
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--keep-empty-gold", action="store_true",
                    help="also train on questions whose gold query returns zero rows. Off by default: "
                         "any query that returns nothing gets full reward on them (reward-hacking test)")
    ap.add_argument("--skip-solved", action="store_true",
                    help="drop questions the base model solved in all 4 baseline samples")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4,
                    help="completions per forward/backward pass (memory knob, not a hyper-parameter)")
    ap.add_argument("--seed", type=int, default=0,
                    help="seeds question order (within a difficulty tier), LoRA init and rollout sampling")
    args = ap.parse_args()
    global SAMPLER_SEED
    SAMPLER_SEED = args.seed

    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    cfg = RewardConfig() if args.reward == "shaped" else RewardConfig.binary()
    ds = build_dataset(not args.no_curriculum, not args.keep_empty_gold,
                       AutoTokenizer.from_pretrained(args.model), args.max_prompt_tokens,
                       skip_solved=args.skip_solved, seed=args.seed)
    print(f"RL training pool: {len(ds)} questions")
    out = str(ROOT / "outputs" / args.run_name)

    # TRL counts batch size in *completions*. One optimisation step sees
    # prompts_per_step * group_size completions, processed in small micro-batches.
    micro = args.micro_batch
    total = args.prompts_per_step * args.group_size
    assert total % micro == 0
    config = GRPOConfig(
        output_dir=out, run_name=args.run_name, max_steps=args.max_steps,
        per_device_train_batch_size=micro, gradient_accumulation_steps=total // micro,
        num_generations=args.group_size, max_completion_length=args.max_completion_tokens,
        learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=5,
        beta=args.beta, temperature=1.0,
        chat_template_kwargs={"enable_thinking": True},
        shuffle_dataset=False,                    # keep the curriculum order
        mask_truncated_completions=False,         # truncation is penalised by the reward instead
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.25,
        vllm_max_model_length=4096,
        bf16=True, logging_steps=1, save_strategy="steps", save_steps=50, save_total_limit=4,
        report_to="none", log_completions=False, seed=args.seed)
    trainer = GRPOTrainer(
        model=args.model, args=config, train_dataset=ds,
        reward_funcs=make_reward_funcs(cfg, args.max_completion_tokens),
        peft_config=LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    trainer.train()
    trainer.save_model(os.path.join(out, "final"))
    import json
    json.dump(trainer.state.log_history, open(os.path.join(out, "log_history.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
