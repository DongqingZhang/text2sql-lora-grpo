"""The reward function (shared by evaluation and GRPO).

    component                         value     why
    -------------------------------   -------   ------------------------------------------
    execution result == gold result   +1.0      the real objective
    SQL executes but result differs   +0.1      partial credit: dense-ish signal early on
    format compliant (<think> + sql)  +0.1      keeps output parseable
    timeout / too many rows           -0.2      discourages degenerate cross joins
    completion hit the token limit    -0.2      discourages rambling / never answering

`RewardConfig` exists so the ablations in instructions.txt are a flag flip:
binary vs partial credit = set `w_valid = w_format = 0`.

`score_completion` returns a dict with every component, not just the scalar. Logging
the components separately is what makes a reward-hacking audit possible later
(e.g. "format bonus is up but exec match is flat").
"""
from __future__ import annotations

from dataclasses import dataclass

from .prompts import extract_sql, format_ok
from .sql_exec import execute_gold, execute_sql, results_match


@dataclass
class RewardConfig:
    w_correct: float = 1.0
    w_valid: float = 0.1
    w_format: float = 0.1
    penalty_timeout: float = -0.2
    penalty_truncated: float = -0.2
    timeout_s: float = 5.0

    @classmethod
    def binary(cls) -> "RewardConfig":
        return cls(w_valid=0.0, w_format=0.0, penalty_timeout=0.0, penalty_truncated=0.0)


def score_completion(text: str, ex: dict, cfg: RewardConfig = RewardConfig(),
                     truncated: bool = False) -> dict:
    """Score one completion for one example.

    ex needs: db_path, sql (gold). `truncated` = generation stopped on max_tokens.
    """
    out = {"reward": 0.0, "correct": False, "valid": False, "format": False,
           "status": "no_sql", "pred_sql": None, "error": None, "truncated": truncated}
    out["format"] = format_ok(text)
    if out["format"]:
        out["reward"] += cfg.w_format
    if truncated:
        out["reward"] += cfg.penalty_truncated

    sql = extract_sql(text)
    out["pred_sql"] = sql
    if sql is None:
        return out

    res = execute_sql(ex["db_path"], sql, timeout_s=cfg.timeout_s)
    out["status"], out["error"] = res.status, res.error
    if res.status in ("timeout", "too_many_rows"):
        out["reward"] += cfg.penalty_timeout
        return out
    if not res.ok:
        return out

    out["valid"] = True
    gold = execute_gold(ex["db_path"], ex["sql"])
    if gold.ok and results_match(res.rows, gold.rows, ex["sql"]):
        out["correct"] = True
        out["reward"] += cfg.w_correct
    else:
        out["reward"] += cfg.w_valid
    return out
