"""Prompt construction and answer extraction.

One prompt format is used everywhere (baseline eval, SFT, GRPO, final eval) so the
numbers are comparable and the model is never evaluated on a format it was not
trained on.

Target output format (this is what the "format compliance" reward checks):

    <think>
    ...short reasoning...
    </think>

    ```sql
    SELECT ...
    ```

Qwen3 is a hybrid reasoning model: with `enable_thinking=True` its chat template
leaves the assistant turn open and the model itself starts with `<think>`. With
`enable_thinking=False` the template pre-fills an empty `<think>\n\n</think>` block,
so the model answers directly.
"""
from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are an expert data analyst who writes SQLite queries.\n"
    "You are given a database schema and a question. Think step by step about which "
    "tables, columns, joins and filters are needed, keeping your reasoning brief. "
    "Then give the final answer as a single SQLite query inside a ```sql code block. "
    "Output exactly one query and nothing after the code block."
)


def user_prompt(schema: str, question: str, evidence: str = "") -> str:
    parts = ["Database schema:", schema, "", f"Question: {question}"]
    if evidence:
        # BIRD ships "external knowledge" hints (e.g. how a domain term maps to a column).
        parts.append(f"Hint: {evidence}")
    return "\n".join(parts)


def assistant_answer(sql: str, reasoning: str | None = None) -> str:
    """Render a target completion. `reasoning=None` -> no think block (few-shot demos)."""
    body = f"```sql\n{sql.strip()}\n```"
    if reasoning is None:
        return body
    return f"<think>\n{reasoning.strip()}\n</think>\n\n{body}"


def build_messages(ex: dict, fewshot: list[dict] | None = None) -> list[dict]:
    """Chat messages for one example. Few-shot demos are prior user/assistant turns."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for d in fewshot or []:
        msgs.append({"role": "user", "content": user_prompt(d["schema"], d["question"], d.get("evidence", ""))})
        msgs.append({"role": "assistant", "content": assistant_answer(d["sql"])})
    msgs.append({"role": "user", "content": user_prompt(ex["schema"], ex["question"], ex.get("evidence", ""))})
    return msgs


def render_prompt(tokenizer, ex: dict, fewshot=None, thinking: bool = True) -> str:
    return tokenizer.apply_chat_template(
        build_messages(ex, fewshot), tokenize=False,
        add_generation_prompt=True, enable_thinking=thinking)


# ----------------------------------------------------------------------------
# Parsing model output
# ----------------------------------------------------------------------------
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_SQL_BLOCK = re.compile(r"```sql\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK = re.compile(r"```\s*(.*?)```", re.DOTALL)


def split_think(text: str) -> tuple[str | None, str]:
    """-> (reasoning or None, text after the think block)."""
    m = _THINK.search(text)
    if m:
        return m.group(1).strip(), text[m.end():]
    if "<think>" in text:           # opened but never closed (ran out of tokens)
        return None, ""
    return None, text


def extract_sql(text: str) -> str | None:
    """Pull the final SQL out of a completion; None if there is no usable answer.

    Lenient on purpose (used for *accuracy*): takes the last ```sql block after the
    reasoning, falls back to any code block, then to a bare SELECT/WITH statement.
    Strict format checking is a separate function (`format_ok`) used for the reward.
    """
    _, answer = split_think(text)
    blocks = _SQL_BLOCK.findall(answer) or _ANY_BLOCK.findall(answer)
    if blocks:
        sql = blocks[-1].strip()
    else:
        m = re.search(r"\b(SELECT|WITH)\b.*", answer, re.DOTALL | re.IGNORECASE)
        if not m:
            return None
        sql = m.group(0).strip()
    sql = sql.rstrip(";").strip()
    return sql or None


def format_ok(text: str) -> bool:
    """Strict format compliance: exactly one non-empty <think> block, followed by
    exactly one ```sql block, and nothing else."""
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    m = _THINK.search(text)
    if not m or not m.group(1).strip() or text[:m.start()].strip():
        return False
    rest = text[m.end():].strip()
    return re.fullmatch(r"```sql\s*\n.*?\S.*?```", rest, re.DOTALL) is not None and rest.count("```") == 2
