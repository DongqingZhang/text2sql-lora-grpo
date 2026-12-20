# 01 — Environment, data, and the reward function

## Environment

Everything lives in `.venv/` (created with [uv](https://docs.astral.sh/uv/), Python 3.12).

```bash
export PATH=$HOME/.local/bin:$PATH
uv venv --python 3.12 --python-preference only-managed .venv
uv pip install --python .venv/bin/python vllm peft trl datasets accelerate sqlglot matplotlib gdown
```

Installed versions: torch 2.14 (cu130), vLLM 0.35.0, transformers 5.25.1, PEFT 0.22.0, TRL 1.20.0.

Two things broke on this machine and are worth knowing about:

| Symptom | Cause | Fix |
|---|---|---|
| vLLM dies at startup with `Python.h: No such file` | Triton JIT-compiles a small C helper; the system Python has no dev headers and there is no sudo | Build the venv on uv's own Python (`--python-preference only-managed`), which ships headers |
| `CUDA error: the provided PTX was compiled with an unsupported toolchain` | vLLM 0.35's bundled flash-attention kernels are built with a newer CUDA toolchain than driver 580 (CUDA 13.0) accepts | Use the Triton attention backend: `LLM(..., attention_config={"backend": "TRITON_ATTN"})` — see `src/t2sql/gen.py` |

If the NVIDIA driver is upgraded later, the second workaround can be removed (the default
backend is probably faster).

## Model choice: `Qwen/Qwen3-1.7B`

* Text-only causal LM, Apache-2.0, 1.7B parameters → rollouts and training are cheap.
* Hybrid reasoning: it emits `<think>…</think>` natively, which is exactly the format the
  project's reward asks for. No need to teach a format from scratch.
* Weak enough to leave headroom (see baseline numbers in `docs/02`), which makes RL gains
  measurable. Qwen3-4B would start ~10 points higher and cost ~2.5× per step.
* Newer small Qwen3.5 checkpoints exist but are image-text models with a new architecture;
  the extra moving parts in vLLM/PEFT are not worth it for a learning project.

## Data

| File (`data/processed/`) | Examples | Databases | Notes |
|---|---|---|---|
| `spider_train.jsonl` | 8,656 | 146 | `train_spider` + `train_others` |
| `spider_dev.jsonl` | 1,034 | 20 | databases never seen in train → this *is* a held-out-schema test |
| `bird_train.jsonl` | 8,938 | 69 | 490 dropped: gold SQL fails or times out |
| `bird_dev.jsonl` | 1,534 | 11 | has `difficulty` and `evidence` (hint) fields |

Sources: Spider from the official Google Drive zip, BIRD from `bird-bench.oss-cn-beijing.aliyuncs.com`
(`train.zip` is 8.9 GB, 48 GB extracted). Rebuild with `python scripts/01_prepare_data.py`.

### What `01_prepare_data.py` does

1. **Unifies** both datasets into one record format (`src/t2sql/data.py`).
2. **Serializes the schema from the real SQLite file**, as `CREATE TABLE` text with types,
   primary/foreign keys and three example values per column:

   ```sql
   CREATE TABLE singer (
     Singer_ID INT PRIMARY KEY, -- e.g. 1, 2, 3
     Name TEXT, -- e.g. 'Joe Sharp', 'Timbaland', 'Justin Brown'
     Country TEXT, -- e.g. 'Netherlands', 'United States', 'France'
     ...
   ```

   Example values tell the model how things are *stored* (`'F'` vs `'female'`), which is
   the most common reason a reasonable-looking query returns the wrong rows.
3. **Executes every gold query** and records `gold_ok` and `gold_nrows`.

### Finding: a lot of gold results are empty

| Split | Gold returns 0 rows |
|---|---|
| Spider train | 1,616 / 8,656 (**18.7%**) |
| Spider dev | 49 / 1,034 (4.7%) |
| BIRD train | 281 / 8,938 (3.1%) |
| BIRD dev | 0 / 1,534 |

This matters for RL. If the gold result is empty, *any* query that returns nothing gets
full reward — `WHERE 1=0` is a perfect answer. That is the textbook reward hack the
project description warns about. Mitigations already in the code:

* SFT data never imitates a "correct" sample on an empty-gold question (`03_build_sft_data.py`).
* `06_grpo.py` drops empty-gold questions from RL training by default (`--keep-empty-gold` to ablate).

## The SQL sandbox (`src/t2sql/sql_exec.py`)

Model output is untrusted code that will be executed hundreds of thousands of times. Guards:

| Guard | Mechanism | Stops |
|---|---|---|
| Read-only | `sqlite3.connect("file:…?mode=ro", uri=True)` | any write to the DB file |
| Authorizer | `conn.set_authorizer` whitelist: SELECT / READ / FUNCTION only | `DROP`, `INSERT`, `ATTACH`, `PRAGMA` — refused at compile time |
| Timeout | `conn.set_progress_handler` checks a wall-clock deadline every 10k VM steps | runaway cross joins (5 s default) |
| Row cap | `fetchmany(20_001)` | results that would exhaust memory |
| Single statement | `sqlite3` refuses multi-statement strings | `SELECT 1; DROP …` |

Verified behaviour:

```
select 1                               -> ok
drop table frpm                        -> error  (not authorized)
pragma table_info(frpm)                -> error  (not authorized)
attach database "/tmp/x.db" as x       -> error  (not authorized)
select count(*) from frpm a,b,c,d      -> timeout (2.0 s)
select * from frpm a, frpm b           -> too_many_rows
select 1; select 2                     -> error  (one statement at a time)
```

It runs in-process on a thread pool (sqlite3 releases the GIL during a query), because
spawning a process per query would make reward computation the bottleneck.

### When do two results "match"? (`results_match`)

* Rows compared as a **multiset** — duplicates count. (BIRD's official script compares
  `set(rows)`, which lets a missing `DISTINCT` pass.)
* If the gold SQL has `ORDER BY`, row **order** must match too.
* Column order must match; floats are rounded to 6 decimals.

This is deliberately a bit stricter than the official Spider/BIRD scorers, so absolute
numbers here are a few points lower than leaderboard numbers and should only be compared
with each other. The reason: this function is also the RL reward, and anything it lets
slide is something the policy will learn to exploit.

## The reward (`src/t2sql/reward.py`)

| Component | Value |
|---|---|
| Execution result equals gold | **+1.0** |
| SQL runs but result differs | +0.1 |
| Format OK (one non-empty `<think>` block, then exactly one ```` ```sql ```` block, nothing else) | +0.1 |
| Timeout / too many rows | −0.2 |
| Hit the token limit | −0.2 |

`score_completion()` returns every component separately, and the eval files store them
per sample — that is what you will read during the reward-hacking audit.
`RewardConfig.binary()` gives the pure 0/1 reward for the shaping ablation.

Note the sizes: the shaped terms sum to at most 0.2, so no combination of them can beat
one correct answer. Partial credit should break ties among failures, never compete with
success.
