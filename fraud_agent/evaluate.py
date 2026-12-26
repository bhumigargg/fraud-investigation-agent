"""Build labelled cases and compare plain RAG with GraphRAG.

  python -m fraud_agent.evaluate cases      pick balanced cases from the held-out period
  python -m fraud_agent.evaluate retrieval  retrieval only, no LLM needed
  python -m fraud_agent.evaluate agent      full agent, needs LLM_* variables; resumes if stopped
"""
import argparse
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .retrieval import GraphRetriever, TextRetriever


def make_cases(data="data", n=60, seed=0):
    data, rng = Path(data), np.random.default_rng(seed)
    with sqlite3.connect(data / "labels.db") as c:
        pat = pd.read_sql("SELECT * FROM patterns", c); bad = set(pd.read_sql("SELECT * FROM laundering", c).tx_id)
    with sqlite3.connect(data / "scores.db") as c:
        sc = pd.read_sql("SELECT * FROM scores", c)
    # Suspicious: one payment per pattern, spread evenly over typologies.
    p = pat[pat.tx_id.isin(sc.tx_id)].sample(frac=1, random_state=seed).drop_duplicates("pattern_id")
    p = p.assign(turn=p.groupby("typology").cumcount()).sort_values(["turn", "typology"]).head(n // 2)
    cases = [dict(tx_id=int(r.tx_id), suspicious=True, typology=r.typology) for r in p.itertuples()]
    # Legitimate: payments between accounts that never touch laundering.
    # Half are the model's highest-scoring false alarms, half are random.
    with sqlite3.connect(data / "transactions.db") as c:
        tx = pd.read_sql("SELECT tx_id, src, dst FROM transactions", c)
    dirty = tx[tx.tx_id.isin(bad)]; dirty = set(dirty.src) | set(dirty.dst)
    ok = tx[tx.tx_id.isin(sc.tx_id) & (tx.src != tx.dst) & ~tx.src.isin(dirty) & ~tx.dst.isin(dirty)]
    ok = ok.merge(sc, on="tx_id").sort_values("score", ascending=False)
    m = len(cases)
    hard = ok.drop_duplicates("src").head(m // 2)
    easy = ok[~ok.tx_id.isin(hard.tx_id)].sample(m - len(hard), random_state=seed)
    cases += [dict(tx_id=int(t), suspicious=False, typology="none") for t in [*hard.tx_id, *easy.tx_id]]
    rng.shuffle(cases)
    (data / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"{len(cases)} cases:", pd.Series([c["typology"] for c in cases]).value_counts().to_dict())
    return cases


def describe(data, tx_id):
    """Account activity in words: what a text search has to work with."""
    c = sqlite3.connect(Path(data) / "transactions.db")
    ts, s, d = c.execute("SELECT ts, src, dst FROM transactions WHERE tx_id=?", (tx_id,)).fetchone()
    q = ("SELECT count(DISTINCT {b}) FROM transactions WHERE {a}=? AND ts BETWEEN datetime(?, '-4 days') "
         "AND datetime(?, '+4 days')")
    v = [c.execute(q.format(a=a, b=b), (x, ts, ts)).fetchone()[0]
         for x in (s, d) for a, b in (("src", "dst"), ("dst", "src"))]
    c.close()
    words = lambda k: "many" if k >= 5 else "several" if k >= 3 else "few"
    return (f"The sender paid {words(v[0])} receivers and received funds from {words(v[1])} senders. "
            f"The receiver paid {words(v[2])} receivers and collected funds from {words(v[3])} senders.")


def eval_retrieval(data="data"):
    cases = [c for c in json.loads((Path(data) / "cases.json").read_text()) if c["suspicious"]]
    text, graph, rows = TextRetriever(), GraphRetriever(data), []
    for c in cases:
        for mode, docs in (("rag", text.search(describe(data, c["tx_id"]), 10)),
                           ("graphrag", graph.search(c["tx_id"], 10)["documents"])):
            names = [x["typology"] for x in docs]
            rank = names.index(c["typology"]) + 1 if c["typology"] in names else 0
            rows.append(dict(mode=mode, typology=c["typology"], hit1=rank == 1, hit3=0 < rank <= 3,
                             mrr=1 / rank if rank else 0))
    df = pd.DataFrame(rows)
    out = df.groupby("mode")[["hit1", "hit3", "mrr"]].mean().round(3)
    print(f"{len(cases)} suspicious cases\n{out}\n\nhit1 by typology\n"
          f"{df.pivot_table(index='typology', columns='mode', values='hit1').round(2)}")
    return out.to_dict("index")


def summarise(rows):
    out = {}
    pin, pout = float(os.environ.get("PRICE_IN", 0)), float(os.environ.get("PRICE_OUT", 0))  # per million tokens
    for mode in ("rag", "graphrag"):
        r = [x for x in rows if x["mode"] == mode]
        if not r: continue
        said = [bool(x["report"]) and x["report"]["verdict"] == "suspicious" for x in r]
        # A case with no report counts as wrong.
        right = [bool(x["report"]) and p == x["suspicious"] for p, x in zip(said, r)]
        tp = sum(p and x["suspicious"] for p, x in zip(said, r))
        bad = [x for x in r if x["suspicious"]]
        out[mode] = dict(
            cases=len(r), no_report=sum(not x["report"] for x in r), verdict_accuracy=np.mean(right),
            precision=tp / max(sum(said), 1), recall=tp / max(len(bad), 1),
            typology_accuracy=np.mean([bool(x["report"]) and x["report"]["typology"] == x["typology"] for x in bad]),
            unsupported_citation_rate=sum(x["unsupported"] for x in r) / max(sum(x["cited"] for x in r), 1),
            median_seconds=np.median([x["seconds"] for x in r]),
            mean_tokens=np.mean([x["tokens_in"] + x["tokens_out"] for x in r]),
            cost_per_case=np.mean([x["tokens_in"] * pin + x["tokens_out"] * pout for x in r]) / 1e6)
        out[mode] = {k: round(float(v), 5) for k, v in out[mode].items()}
    return out


def eval_agent(data="data", results="results", client=None, model=None):
    from .agent import investigate, make_client
    from .tools import Toolbox
    client = client or make_client(); model = model or os.environ["LLM_MODEL"]
    results = Path(results); results.mkdir(exist_ok=True, parents=True)
    log = results / f"runs_{model.replace('/', '_').replace(':', '_')}.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    done = {(r["mode"], r["tx_id"]) for r in rows}
    cases = json.loads((Path(data) / "cases.json").read_text())
    boxes = {m: Toolbox(m, data) for m in ("rag", "graphrag")}
    for i, c in enumerate(cases, 1):
        for mode, box in boxes.items():
            if (mode, c["tx_id"]) in done: continue
            r = investigate(c["tx_id"], box, client, model) | dict(suspicious=c["suspicious"], typology=c["typology"])
            rows.append(r)
            with open(log, "a") as f: f.write(json.dumps(r) + "\n")
            print(f"{i}/{len(cases)} {mode:9} truth={c['typology']:15} report={(r['report'] or {}).get('typology')}")
    current = {c["tx_id"] for c in cases}
    out = summarise([r for r in rows if r["tx_id"] in current])
    (results / "summary.json").write_text(json.dumps(out, indent=2))
    print(pd.DataFrame(out).to_string())
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["cases", "retrieval", "agent"]); a.add_argument("--data", default="data")
    a.add_argument("--n", type=int, default=60); a = a.parse_args()
    make_cases(a.data, a.n) if a.what == "cases" else eval_retrieval(a.data) if a.what == "retrieval" else eval_agent(a.data)
