"""Fast batched generation with vLLM + scoring. Used by eval, rollouts and audits.

Why vLLM and not `model.generate`? Continuous batching + paged KV cache give roughly
10-50x the throughput of a HF generate loop, which is the difference between an
evaluation taking 3 minutes and taking 2 hours. RL is rollout-bound, so this matters
even more there.
"""
from __future__ import annotations

import numpy as np

from .prompts import render_prompt
from .reward import RewardConfig, score_completion
from .sql_exec import run_many

BASE_MODEL = "Qwen/Qwen3-1.7B"


def load_llm(model: str = BASE_MODEL, lora: bool = False, gpu_frac: float = 0.45,
             max_model_len: int = 8192, max_lora_rank: int = 64,
             max_num_seqs: int = 768):
    from vllm import LLM
    return LLM(model=model, dtype="bfloat16", max_model_len=max_model_len,
               gpu_memory_utilization=gpu_frac, enable_lora=lora,
               # how many sequences decode concurrently; a small model has room for many
               max_num_seqs=max_num_seqs,
               # vLLM 0.35's bundled flash-attn kernels were built with a newer CUDA toolchain
               # than this machine's driver (580 / CUDA 13.0) accepts ("unsupported PTX").
               # The Triton backend compiles its kernels locally, so it works here.
               attention_config={"backend": "TRITON_ATTN"},
               max_lora_rank=max_lora_rank if lora else None, seed=0)


def generate(llm, prompts: list[str], n: int = 1, temperature: float = 0.0,
             max_tokens: int = 1024, lora_path: str | None = None, seed: int = 0):
    """-> list (per prompt) of list (n samples) of dict(text, truncated, n_tokens)."""
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    if temperature == 0.0:
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens, seed=seed)
    else:
        # top_p / top_k follow the Qwen3 model card recommendation for thinking mode.
        sp = SamplingParams(n=n, temperature=temperature, top_p=0.95, top_k=20,
                            max_tokens=max_tokens, seed=seed)
    lora_req = LoRARequest("adapter", 1, lora_path) if lora_path else None
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=True)
    return [[dict(text=c.text, truncated=(c.finish_reason == "length"), n_tokens=len(c.token_ids))
             for c in o.outputs] for o in outs]


def rollout_and_score(llm, tokenizer, exs: list[dict], *, fewshot=None, thinking=True,
                      n=1, temperature=0.0, max_tokens=1024, lora_path=None,
                      reward_cfg: RewardConfig = RewardConfig(), seed: int = 0):
    """Generate n completions per example and score each one.

    Returns one record per example:
       {id, source, db_id, question, gold_sql, samples: [{text, reward, correct, ...}]}
    """
    prompts = [render_prompt(tokenizer, e, fewshot=fewshot, thinking=thinking) for e in exs]
    gens = generate(llm, prompts, n=n, temperature=temperature, max_tokens=max_tokens,
                    lora_path=lora_path, seed=seed)
    prefix = "" if thinking else "<think>\n\n</think>\n\n"   # template-prefilled part

    jobs = [(e, g) for e, gs in zip(exs, gens) for g in gs]
    scores = run_many(lambda j: score_completion(prefix + j[1]["text"], j[0], reward_cfg,
                                                 truncated=j[1]["truncated"]), jobs, workers=16)
    records, k = [], 0
    for e, gs in zip(exs, gens):
        samples = []
        for g in gs:
            samples.append({**g, **scores[k]})
            k += 1
        records.append(dict(id=e["id"], source=e["source"], db_id=e["db_id"],
                            question=e["question"], gold_sql=e["sql"],
                            gold_nrows=e.get("gold_nrows"), difficulty=e.get("difficulty", ""),
                            samples=samples))
    return records


def summarize(records: list[dict]) -> dict:
    """Aggregate metrics.

    pass@1  = mean over examples of (fraction of samples correct). With one greedy
              sample this is plain execution accuracy; with n sampled completions it is
              the *expected* accuracy of a single sample.
    pass@k  = fraction of examples where at least one of the k samples is correct.
              The gap pass@k - pass@1 is the headroom RL can convert: GRPO can only
              reinforce a correct answer if sampling finds one.
    """
    S = [r["samples"] for r in records]
    flat = [s for ss in S for s in ss]
    k = len(S[0])
    out = {
        "n_examples": len(records), "k": k,
        "pass@1": float(np.mean([np.mean([s["correct"] for s in ss]) for ss in S])),
        "valid_sql": float(np.mean([s["valid"] for s in flat])),
        "format_ok": float(np.mean([s["format"] for s in flat])),
        "truncated": float(np.mean([s["truncated"] for s in flat])),
        "timeout": float(np.mean([s["status"] in ("timeout", "too_many_rows") for s in flat])),
        "mean_reward": float(np.mean([s["reward"] for s in flat])),
        "mean_tokens": float(np.mean([s["n_tokens"] for s in flat])),
    }
    if k > 1:
        out[f"pass@{k}"] = float(np.mean([any(s["correct"] for s in ss) for ss in S]))
        # distinct predicted queries per example: a cheap diversity measure. RL tends to
        # collapse this (better pass@1, narrower pass@k), so track it from the start.
        out["distinct_sql"] = float(np.mean([len({s["pred_sql"] for s in ss}) for ss in S]))
    return out
