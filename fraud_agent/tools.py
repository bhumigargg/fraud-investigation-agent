"""Tools the agent can call. None of them can see the labels."""
import json
import sqlite3
import time
from pathlib import Path

from .retrieval import GraphRetriever, TextRetriever, DOCS

TYPOLOGIES = [t for t in DOCS if not t.startswith("benign")]


def _fn(name, description, props):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(props)}}}


SQL = _fn("run_sql", "Run one read-only SQLite SELECT. Table: transactions(tx_id, ts 'YYYY-MM-DD HH:MM', src, dst, "
          "amount, currency, amount_received, currency_received, format). src and dst are account ids. Max 30 rows.",
          {"query": {"type": "string"}})
SCORE = _fn("fraud_score", "Machine-learning fraud score for one transaction, with percentile and alert threshold. "
            "It makes mistakes, so check it against other evidence.", {"tx_id": {"type": "integer"}})
TEXT = _fn("search_typologies", "Search laundering and benign pattern descriptions by text.",
           {"query": {"type": "string"}})
GRAPH = _fn("graph_context", "Analyse the payment network around a transaction. Returns structural indicators with "
            "supporting tx_ids, matching pattern descriptions, and nearby payments.", {"tx_id": {"type": "integer"}})
REPORT = _fn("submit_report", "Submit the final report. Call once, when the investigation is finished.", {
    "verdict": {"type": "string", "enum": ["suspicious", "not_suspicious"]},
    "typology": {"type": "string", "enum": TYPOLOGIES + ["none"]},
    "evidence_tx_ids": {"type": "array", "items": {"type": "integer"},
                        "description": "Only tx_ids that appeared in tool results"},
    "summary": {"type": "string", "description": "2-4 sentences for a human reviewer"}})


class Toolbox:
    def __init__(self, mode, data="data"):
        assert mode in ("rag", "graphrag")
        self.mode, self.data = mode, Path(data)
        # Both modes share everything except the retrieval tool.
        self.specs = [SQL, SCORE, TEXT if mode == "rag" else GRAPH, REPORT]
        self.text = TextRetriever() if mode == "rag" else None
        self.graph = GraphRetriever(data) if mode == "graphrag" else None
        self.threshold = json.loads((self.data / "model_metrics.json").read_text())["threshold"]

    def _open(self, name):
        return sqlite3.connect(f"file:{(self.data / name).resolve()}?mode=ro", uri=True)

    def run_sql(self, query):
        c = self._open("transactions.db")
        ok = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        c.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in ok else sqlite3.SQLITE_DENY)
        end = time.time() + 10
        c.set_progress_handler(lambda: time.time() > end, 10_000)
        try:
            cur = c.execute(query)
            return dict(columns=[d[0] for d in cur.description], rows=cur.fetchmany(30))
        finally:
            c.close()

    def fraud_score(self, tx_id):
        c = self._open("scores.db")
        r = c.execute("SELECT score, percentile FROM scores WHERE tx_id=?", (int(tx_id),)).fetchone(); c.close()
        if not r:
            return dict(error="no score: transaction is outside the held-out period")
        return dict(tx_id=int(tx_id), score=round(r[0], 4), percentile=round(r[1], 1),
                    alert_threshold=round(self.threshold, 4), above_threshold=r[0] >= self.threshold)

    def search_typologies(self, query):
        return self.text.search(query)

    def graph_context(self, tx_id):
        return self.graph.search(int(tx_id))

    def call(self, name, args):
        if name not in {s["function"]["name"] for s in self.specs} or name == "submit_report":
            return json.dumps(dict(error=f"unknown tool {name}"))
        try:
            return json.dumps(getattr(self, name)(**args), default=str)
        except Exception as e:  # give the model the error so it can correct itself
            return json.dumps(dict(error=f"{type(e).__name__}: {e}"))
