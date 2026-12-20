"""Dataset loading: Spider + BIRD -> one unified JSONL format.

Every example, regardless of source, becomes:

    {id, source, split, db_id, db_path, question, evidence, sql, schema,
     difficulty, gold_ok, gold_nrows}

`schema` is the text the model sees. It is built from the actual SQLite file (not
from tables.json), so what the model reads is exactly what its SQL will run against.
"""
from __future__ import annotations

import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

N_SAMPLE_VALUES = 3
MAX_VALUE_CHARS = 40


def _q(name: str) -> str:
    """Quote an identifier only when needed (keeps prompts short)."""
    return name if name.replace("_", "a").isalnum() and not name[0].isdigit() else f'"{name}"'


def _fmt_value(v) -> str:
    if isinstance(v, bytes):
        return "<blob>"
    if isinstance(v, str):
        v = v.replace("\n", " ")
        if len(v) > MAX_VALUE_CHARS:
            v = v[:MAX_VALUE_CHARS] + "..."
        return "'" + v + "'"
    return str(v)


@lru_cache(maxsize=None)
def serialize_schema(db_path: str) -> str:
    """CREATE TABLE-style schema with types, keys and a few example values per column.

    Example values matter a lot for text-to-SQL: they tell the model how a concept is
    *stored* (is gender 'F' or 'female'? is the date '2020-01-31' or '1/31/2020'?),
    which is the most common reason an otherwise sensible query returns nothing.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    out = []
    for t in tables:
        cols = conn.execute(f'PRAGMA table_info("{t}")').fetchall()  # cid,name,type,notnull,dflt,pk
        fks = conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()  # id,seq,table,from,to,...
        pk_cols = [c[1] for c in sorted(cols, key=lambda c: c[5]) if c[5]]
        lines = []
        for _, name, ctype, _, _, pk in cols:
            try:
                vals = [r[0] for r in conn.execute(
                    f'SELECT DISTINCT "{name}" FROM (SELECT "{name}" FROM "{t}" LIMIT 2000) '
                    f'WHERE "{name}" IS NOT NULL LIMIT {N_SAMPLE_VALUES}')]
            except sqlite3.Error:
                vals = []
            line = f"  {_q(name)} {ctype or 'TEXT'}"
            if pk and len(pk_cols) == 1:
                line += " PRIMARY KEY"
            line += ","
            if vals:
                line += " -- e.g. " + ", ".join(_fmt_value(v) for v in vals)
            lines.append(line)
        if len(pk_cols) > 1:
            lines.append(f"  PRIMARY KEY ({', '.join(_q(c) for c in pk_cols)}),")
        for fk in fks:
            ref_col = fk[4] if fk[4] else "<pk>"
            lines.append(f"  FOREIGN KEY ({_q(fk[3])}) REFERENCES {_q(fk[2])}({_q(ref_col)}),")
        out.append(f"CREATE TABLE {_q(t)} (\n" + "\n".join(lines) + "\n);")
    conn.close()
    return "\n".join(out)


def _spider(split: str) -> list[dict]:
    base = RAW / "spider" / "spider_data"
    files = {"train": ["train_spider.json", "train_others.json"], "dev": ["dev.json"]}[split]
    exs = []
    for f in files:
        for i, r in enumerate(json.load(open(base / f))):
            db = r["db_id"]
            exs.append(dict(
                id=f"spider-{split}-{Path(f).stem}-{i}", source="spider", split=split, db_id=db,
                db_path=str(base / "database" / db / f"{db}.sqlite"),
                question=r["question"], evidence="", sql=r["query"], difficulty=""))
    return exs


def _bird(split: str) -> list[dict]:
    if split == "dev":
        base = RAW / "bird_dev" / "dev_20240627"
        qfile, dbdir = base / "dev.json", base / "dev_databases"
    else:
        base = RAW / "bird_train" / "train"
        qfile, dbdir = base / "train.json", base / "train_databases"
    exs = []
    for i, r in enumerate(json.load(open(qfile))):
        db = r["db_id"]
        exs.append(dict(
            id=f"bird-{split}-{i}", source="bird", split=split, db_id=db,
            db_path=str(dbdir / db / f"{db}.sqlite"),
            question=r["question"], evidence=r.get("evidence", "") or "", sql=r["SQL"],
            difficulty=r.get("difficulty", "")))
    return exs


def load_raw(source: str, split: str) -> list[dict]:
    return {"spider": _spider, "bird": _bird}[source](split)


def load_processed(name: str) -> list[dict]:
    """name: spider_train | spider_dev | bird_train | bird_dev (see scripts/01_prepare_data.py)."""
    path = PROCESSED / f"{name}.jsonl"
    return [json.loads(l) for l in open(path)]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
