"""Sandboxed SQLite execution + result comparison.

This module is the heart of the "verifiable reward": everything the RL stage
learns comes from running model-written SQL here and comparing against the gold
result. Model output is *untrusted code*, so three independent guards are used:

1. Read-only connection  (`file:...?mode=ro`)   -> cannot modify the database file.
2. Authorizer callback                          -> only SELECT / READ / FUNCTION are
                                                   allowed; ATTACH, PRAGMA, INSERT,
                                                   CREATE ... are refused at *compile*
                                                   time, before anything runs.
3. Progress handler with a wall-clock deadline  -> a runaway query (e.g. an accidental
                                                   10-table cross join) is interrupted
                                                   from inside the SQLite VM.
   Plus a cap on fetched rows so a huge result cannot exhaust memory.

Why in-process instead of one subprocess per query? RL needs ~10^5-10^6 executions;
process spawn would dominate. sqlite3 releases the GIL while a query runs, so a
thread pool gives real parallelism.
"""
from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

DEFAULT_TIMEOUT_S = 5.0
MAX_ROWS = 20_000          # more rows than this => treated as an error ("too_many_rows")
_PROGRESS_EVERY_N_OPS = 10_000

# Authorizer whitelist: the only SQLite actions a pure read query needs.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,   # WITH RECURSIVE
}


def _authorizer(action, arg1, arg2, dbname, source):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


@dataclass
class ExecResult:
    status: str                 # "ok" | "error" | "timeout" | "too_many_rows"
    rows: list | None = None    # list of tuples when status == "ok"
    error: str | None = None
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def execute_sql(db_path: str, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S,
                sandbox: bool = True) -> ExecResult:
    """Run one query against one SQLite file, safely. Never raises."""
    t0 = time.monotonic()
    if not sql or not sql.strip():
        return ExecResult("error", error="empty query")
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        # Some Spider/BIRD databases contain bytes that are not valid UTF-8.
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        deadline = t0 + timeout_s
        # Returning non-zero from the progress handler aborts the running statement.
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0,
                                  _PROGRESS_EVERY_N_OPS)
        if sandbox:
            conn.set_authorizer(_authorizer)
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        dt = time.monotonic() - t0
        if len(rows) > MAX_ROWS:
            return ExecResult("too_many_rows", error=f">{MAX_ROWS} rows", seconds=dt)
        return ExecResult("ok", rows=rows, seconds=dt)
    except sqlite3.OperationalError as e:
        dt = time.monotonic() - t0
        if "interrupted" in str(e).lower():
            return ExecResult("timeout", error="timeout", seconds=dt)
        return ExecResult("error", error=str(e)[:300], seconds=dt)
    except Exception as e:  # sqlite3.Warning (multiple statements), DatabaseError, ...
        return ExecResult("error", error=f"{type(e).__name__}: {e}"[:300],
                          seconds=time.monotonic() - t0)
    finally:
        if conn is not None:
            conn.close()


@lru_cache(maxsize=200_000)
def execute_gold(db_path: str, sql: str) -> ExecResult:
    """Gold queries are trusted and repeated often -> cached, generous timeout."""
    return execute_sql(db_path, sql, timeout_s=30.0, sandbox=False)


# ----------------------------------------------------------------------------
# Result comparison
# ----------------------------------------------------------------------------
def _norm_value(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return v


def _norm_rows(rows):
    return [tuple(_norm_value(v) for v in r) for r in rows]


_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def results_match(pred_rows, gold_rows, gold_sql: str = "") -> bool:
    """Execution match.

    * Rows are compared as a *multiset* (duplicates matter), so a query that forgets
      DISTINCT - or adds a spurious one - does not pass. This is stricter than BIRD's
      official `set(pred) == set(gold)`; strictness matters because this function is
      also the RL reward, and every loophole here is something GRPO can learn to exploit.
    * If the gold query has an ORDER BY, row order must match as well.
    * Column order must match (the question dictates what to return, and in what order).
    """
    p, g = _norm_rows(pred_rows), _norm_rows(gold_rows)
    if _ORDER_BY.search(gold_sql or ""):
        return p == g
    return Counter(p) == Counter(g)


def run_many(fn, items, workers: int = 16):
    """Map `fn` over `items` on a thread pool, preserving order."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))
