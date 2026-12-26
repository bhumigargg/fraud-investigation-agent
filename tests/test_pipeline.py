import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest
from openai import OpenAI

from fraud_agent import evaluate, generate, ingest, model
from fraud_agent.agent import investigate
from fraud_agent.graph import PaymentGraph
from fraud_agent.tools import Toolbox


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    ingest.ingest(*generate.generate(d / "raw", accounts=3000, background=40_000, patterns=240), d)
    model.train(d)
    evaluate.make_cases(d, 16)
    return d


class FakeLLM(BaseHTTPRequestHandler):
    """Scripted OpenAI-compatible server. Tests the wiring, not model quality."""
    script, calls = [], []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        step = sum(m["role"] == "assistant" for m in body["messages"])
        self.calls.append(body)
        name, args = self.script[min(step, len(self.script) - 1)]
        if callable(args): args = args(body["messages"])
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{step}", "type": "function", "function": {
                "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}]}
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "fake", "choices": [
            {"index": 0, "message": msg, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a): pass


@pytest.fixture()
def llm():
    s = HTTPServer(("127.0.0.1", 0), FakeLLM); FakeLLM.calls = []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield OpenAI(base_url=f"http://127.0.0.1:{s.server_port}/v1", api_key="test")
    s.shutdown()


def report(ids, verdict="suspicious", typology="cycle"):
    return dict(verdict=verdict, typology=typology, evidence_tx_ids=ids, summary="x")


def test_labels_are_not_visible_to_agent(data):
    box = Toolbox("rag", data)
    assert "label" not in box.run_sql("SELECT * FROM transactions LIMIT 1")["columns"]
    for q in ("DELETE FROM transactions", f"ATTACH '{data}/labels.db' AS l", "SELECT * FROM patterns"):
        assert "error" in json.loads(box.call("run_sql", {"query": q}))


def test_modes_differ_only_in_retrieval(data):
    names = lambda m: {s["function"]["name"] for s in Toolbox(m, data).specs}
    assert names("rag") ^ names("graphrag") == {"search_typologies", "graph_context"}
    assert "error" in json.loads(Toolbox("rag", data).call("graph_context", {"tx_id": 1}))


def test_scores_cover_held_out_period_only(data):
    with sqlite3.connect(data / "scores.db") as c:
        first, n = c.execute("SELECT min(tx_id), count(*) FROM scores").fetchone()
    with sqlite3.connect(data / "transactions.db") as c:
        total = c.execute("SELECT count(*) FROM transactions").fetchone()[0]
    assert first > total * .75 and n < total * .25


def test_ibm_pattern_header_is_parsed(tmp_path):
    p = tmp_path / "p.txt"
    p.write_text("BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out\n"
                 "2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1\n"
                 "END LAUNDERING ATTEMPT - FAN-OUT\n")
    r = ingest.read_patterns(p).iloc[0]
    assert (r.typology, r.src, r.dst, r.amount) == ("fan_out", "21174_800737690", "12_80011F990", 2848.96)


def test_tiny_and_zero_amounts(tmp_path):
    """Regression: these made a feature infinite and crashed training on IBM's data."""
    trans, patterns = generate.generate(tmp_path / "raw", accounts=1500, background=20_000, patterns=160)
    t = pd.read_csv(trans, header=0, names=ingest.NAMES, dtype=str)
    pay = t.columns.get_loc("amount")
    clean = (t.label == "0").values.nonzero()[0]
    t.iloc[clean[::3], pay] = "0.000123"
    t.iloc[clean[1::3], pay] = "0"
    t.to_csv(trans, index=False)
    ingest.ingest(trans, patterns, tmp_path)
    assert 0 < model.train(tmp_path)["pr_auc"] <= 1
    with sqlite3.connect(tmp_path / "transactions.db") as c:
        assert c.execute("SELECT count(*) FROM transactions WHERE amount=0.000123").fetchone()[0] > 0


def test_graph_finds_loop(tmp_path):
    with sqlite3.connect(tmp_path / "transactions.db") as c:
        c.execute("CREATE TABLE transactions(tx_id, ts, src, dst, amount, currency, amount_received, currency_received, format)")
        for i, (s, d) in enumerate(["AB", "BC", "CA"], 1):
            c.execute("INSERT INTO transactions VALUES(?,?,?,?,100,'USD',100,'USD','ACH')", (i, f"2022-09-0{i} 10:00", s, d))
    g = PaymentGraph(tmp_path)
    for i in (1, 2, 3):  # the flagged payment can be anywhere in the loop
        assert sorted(g.analyse(i)["indicators"]["closed_loop"]["tx_ids"]) == [1, 2, 3]


def test_agent_loop_and_invented_ids(data, llm):
    tx = evaluate.json.loads((data / "cases.json").read_text())[0]["tx_id"]
    FakeLLM.script = [("run_sql", "{not json"), ("graph_context", {"tx_id": tx}), ("submit_report", {"verdict": "maybe"}),
                      ("submit_report", report([tx, 987654321]))]
    r = investigate(tx, Toolbox("graphrag", data), llm, "fake")
    assert r["steps"] == 4 and r["cited"] == 2 and r["unsupported"] == 1
    assert (r["tokens_in"], r["tokens_out"]) == (400, 40)
    json.dumps(r)


def test_step_limit_forces_a_report(data, llm):
    FakeLLM.script = [("run_sql", {"query": "SELECT 1"})]
    r = investigate(1, Toolbox("rag", data), llm, "fake")
    assert r["report"] is None and r["steps"] == 8
    assert FakeLLM.calls[-1]["tool_choice"]["function"]["name"] == "submit_report"


def test_evaluation_scores_and_resumes(data, llm, tmp_path):
    FakeLLM.script = [("submit_report", report([]))]  # always says suspicious
    out = evaluate.eval_agent(data, tmp_path, llm, "fake")
    assert out["rag"]["verdict_accuracy"] == .5 and out["rag"]["recall"] == 1
    n = len(FakeLLM.calls)
    evaluate.eval_agent(data, tmp_path, llm, "fake")
    assert len(FakeLLM.calls) == n  # finished cases are not run again
