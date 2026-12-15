"""Look at a tuning dataset with SQL (DuckDB) before training on it.

Each query gets a fresh in-memory DuckDB with two tables:

  raw       the JSONL as uploaded (DuckDB's own JSON reader: one column per top-level field)
  examples  one normalised row per example, whatever the input format:
              idx, kind ('sft' | 'prompt_only' | 'preference'), system, prompt, answer, turns,
              prompt_chars, answer_chars, approx_tokens, chosen, rejected

After the tables are built, file and network access are switched off and the configuration is locked,
so a query can only read this dataset. Results are capped at MAX_ROWS, queries time out after TIMEOUT_S.
"""

from __future__ import annotations

import json
import threading
import time

MAX_ROWS = 500
TIMEOUT_S = 10

PRESETS = {
    "Summary": "SELECT kind, count(*) AS examples, round(avg(prompt_chars)) AS avg_prompt_chars, "
               "round(avg(answer_chars)) AS avg_answer_chars, max(approx_tokens) AS max_approx_tokens "
               "FROM examples GROUP BY kind ORDER BY examples DESC",
    "First rows": "SELECT idx, kind, prompt, answer FROM examples ORDER BY idx LIMIT 50",
    "Longest": "SELECT idx, approx_tokens, prompt, answer FROM examples ORDER BY approx_tokens DESC LIMIT 20",
    "Duplicates": "SELECT prompt, count(*) AS copies FROM examples GROUP BY prompt HAVING count(*) > 1 ORDER BY copies DESC LIMIT 50",
    "Empty / short answers": "SELECT idx, kind, prompt, answer FROM examples WHERE kind <> 'preference' AND answer_chars < 5 ORDER BY idx LIMIT 50",
    "Over the length limit": "SELECT idx, approx_tokens, prompt FROM examples WHERE approx_tokens > {max_seq_len} ORDER BY approx_tokens DESC LIMIT 50",
    "Length distribution": "SELECT (approx_tokens // 64) * 64 AS tokens_from, count(*) AS examples FROM examples GROUP BY 1 ORDER BY 1",
    "Raw columns": "DESCRIBE raw",
}


class DatasetSQLError(ValueError):
    pass


def _rows(path):
    """Normalised rows from the dataset file, using the same parsing as training."""
    from model_viz.training.tuning import TuningError, _preference, _to_messages, has_answer
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        try:
            if isinstance(rec, dict) and "chosen" in rec and "rejected" in rec:
                p = _preference(rec)
                prompt = "\n".join(m["content"] for m in p["prompt"] if m["role"] != "system")
                system = next((m["content"] for m in p["prompt"] if m["role"] == "system"), None)
                out.append((i, "preference", system, prompt, None, len(p["prompt"]), p["chosen"], p["rejected"]))
                continue
            msgs = _to_messages(rec)
        except (TuningError, KeyError, TypeError, ValueError):
            continue
        system = next((m["content"] for m in msgs if m["role"] == "system"), None)
        prompt = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        answer = "\n".join(m["content"] for m in msgs if m["role"] == "assistant")
        out.append((i, "sft" if has_answer(msgs) else "prompt_only", system, prompt, answer, len(msgs), None, None))
    return out


def _connect(did: str):
    import duckdb

    from model_viz.training.tuning import _dataset_path
    path = _dataset_path(did)
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE raw AS SELECT * FROM read_json_auto(?, format='newline_delimited', ignore_errors=true)", [str(path)])
    except duckdb.Error:
        con.execute("CREATE TABLE raw (line VARCHAR)")
    con.execute("CREATE TABLE ex0 (idx INTEGER, kind VARCHAR, system VARCHAR, prompt VARCHAR, answer VARCHAR, "
                "turns INTEGER, chosen VARCHAR, rejected VARCHAR)")
    rows = _rows(path)
    if rows:
        con.executemany("INSERT INTO ex0 VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("""CREATE TABLE examples AS SELECT idx, kind, system, prompt, answer, turns,
                   length(coalesce(system, '') || coalesce(prompt, '')) AS prompt_chars,
                   length(coalesce(answer, greatest(coalesce(chosen, ''), coalesce(rejected, '')))) AS answer_chars,
                   CAST(ceil((length(coalesce(system, '') || coalesce(prompt, '')) +
                              length(coalesce(answer, coalesce(chosen, '')))) / 4.0) AS INTEGER) AS approx_tokens,
                   chosen, rejected FROM ex0""")
    con.execute("DROP TABLE ex0")
    # from here on the query can only see these two tables
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def query(did: str, sql: str) -> dict:
    sql = (sql or "").strip().rstrip(";")
    if not sql:
        raise DatasetSQLError("enter a query")
    if len(sql) > 20_000:
        raise DatasetSQLError("query is too long")
    import duckdb
    con = _connect(did)
    timer = threading.Timer(TIMEOUT_S, con.interrupt)
    t0 = time.time()
    timer.start()
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except duckdb.InterruptException as e:
        raise DatasetSQLError(f"the query took longer than {TIMEOUT_S}s and was stopped") from e
    except duckdb.Error as e:
        raise DatasetSQLError(str(e).split("\n")[0]) from e
    finally:
        timer.cancel()
        con.close()

    def cell(v):
        if v is None or isinstance(v, (int, float, bool, str)):
            return v
        return str(v)
    return {"columns": cols, "rows": [[cell(v) for v in r] for r in rows[:MAX_ROWS]],
            "truncated": len(rows) > MAX_ROWS, "seconds": round(time.time() - t0, 3)}


def explore(did: str, max_seq_len: int = 1024) -> dict:
    """Table schemas, a summary and the preset queries for the UI."""
    summary = query(did, PRESETS["Summary"])
    con = _connect(did)
    try:
        schema = {t: [(r[0], r[1]) for r in con.execute(f"DESCRIBE {t}").fetchall()] for t in ("examples", "raw")}
        total = con.execute("SELECT count(*) FROM examples").fetchone()[0]
    finally:
        con.close()
    return {"tables": schema, "examples": total, "summary": summary,
            "presets": {k: v.replace("{max_seq_len}", str(int(max_seq_len))) for k, v in PRESETS.items()}}
