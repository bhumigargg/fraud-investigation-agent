"""LangGraph agent: the model picks tools in a loop, then submits a structured report."""
import argparse
import json
import os
import random
import re
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

from .tools import TYPOLOGIES, Toolbox

MAX_STEPS = 8
PROMPT = """You investigate flagged payments for possible money laundering.
Use the tools to gather evidence, then call submit_report exactly once.
- Look at what the sender and the receiver did before and after the flagged payment.
- Many flagged payments are legitimate. Weigh ordinary explanations such as payroll or a shop.
- Cite only tx_ids that appeared in tool results. Never invent an id.
- If the verdict is not_suspicious, set typology to "none"."""


class State(TypedDict):
    messages: list
    report: dict | None
    steps: int
    tokens_in: int
    tokens_out: int


def make_client():
    missing = [v for v in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL") if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"Set these environment variables first: {', '.join(missing)}")
    return OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"], max_retries=0, timeout=120)


def _args(call):
    try:
        a = json.loads(call["function"]["arguments"] or "{}")
        return a if isinstance(a, dict) else {}
    except json.JSONDecodeError:
        return None


def check_report(r):
    """Return an error message, or None when the report is valid."""
    if r is None:
        return "arguments were not valid JSON"
    if r.get("verdict") not in ("suspicious", "not_suspicious"):
        return "verdict must be suspicious or not_suspicious"
    if r.get("typology") not in TYPOLOGIES + ["none"]:
        return f"typology must be one of {TYPOLOGIES + ['none']}"
    ids = r.get("evidence_tx_ids")
    if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
        return "evidence_tx_ids must be a list of integers"
    return None


def build(toolbox, client, model):
    def think(state):
        last = state["steps"] >= MAX_STEPS - 1
        choice = {"type": "function", "function": {"name": "submit_report"}} if last else "auto"
        for attempt in range(6):
            try:
                r = client.chat.completions.create(model=model, messages=state["messages"], tools=toolbox.specs,
                                                   tool_choice=choice, temperature=0)
                break
            except (RateLimitError, APIConnectionError, InternalServerError):
                if attempt == 5:
                    raise
                time.sleep(min(60, 2 ** attempt * 2) + random.random())
        m, u = r.choices[0].message, r.usage
        msg = {"role": "assistant", "content": m.content or ""}
        if m.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                "name": c.function.name, "arguments": c.function.arguments}} for c in m.tool_calls]
        return {"messages": state["messages"] + [msg], "steps": state["steps"] + 1,
                "tokens_in": state["tokens_in"] + (u.prompt_tokens if u else 0),
                "tokens_out": state["tokens_out"] + (u.completion_tokens if u else 0)}

    def act(state):
        new, report = [], None
        calls = state["messages"][-1].get("tool_calls")
        if not calls:
            new.append({"role": "user", "content": "Continue with the tools, or call submit_report to finish."})
        for c in calls or []:
            name, args = c["function"]["name"], _args(c)
            if name == "submit_report":
                error = check_report(args)
                if not error:
                    report = args
                result = json.dumps({"error": error} if error else {"ok": True})
            else:
                result = toolbox.call(name, args) if args is not None else '{"error": "arguments were not valid JSON"}'
            new.append({"role": "tool", "tool_call_id": c["id"], "content": result})
        return {"messages": state["messages"] + new, "report": report}

    g = StateGraph(State)
    g.add_node("think", think); g.add_node("act", act)
    g.add_edge(START, "think"); g.add_edge("think", "act")
    g.add_conditional_edges("act", lambda s: END if s["report"] or s["steps"] >= MAX_STEPS else "think")
    return g.compile()


def seen_ids(messages, flagged):
    """Every tx_id the tools actually returned."""
    ids = {flagged}

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("tx_id"), int): ids.add(x["tx_id"])
            ids.update(i for i in x.get("tx_ids", []) if isinstance(i, int))
            cols = x.get("columns")
            if cols and "rows" in x:
                for n, c in enumerate(cols):
                    if re.search("tx_id", c, re.I): ids.update(r[n] for r in x["rows"] if isinstance(r[n], int))
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    for m in messages:
        if m["role"] == "tool":
            walk(json.loads(m["content"]))
    return ids


def investigate(tx_id, toolbox, client, model):
    c = toolbox._open("transactions.db")
    cur = c.execute("SELECT * FROM transactions WHERE tx_id=?", (tx_id,))
    row = cur.fetchone(); names = [d[0] for d in cur.description]; c.close()
    if not row:
        raise ValueError(f"unknown tx_id {tx_id}")
    start = time.time()
    s = build(toolbox, client, model).invoke({
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": "Investigate this flagged payment: " + json.dumps(dict(zip(names, row)))}],
        "report": None, "steps": 0, "tokens_in": 0, "tokens_out": 0}, {"recursion_limit": 60})
    cited = s["report"]["evidence_tx_ids"] if s["report"] else []
    seen = seen_ids(s["messages"], tx_id)
    return dict(tx_id=tx_id, mode=toolbox.mode, model=model, report=s["report"], steps=s["steps"],
                tokens_in=s["tokens_in"], tokens_out=s["tokens_out"], seconds=round(time.time() - start, 2),
                cited=len(cited), unsupported=len([i for i in cited if i not in seen]), messages=s["messages"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--tx", type=int, required=True); a.add_argument("--mode", default="graphrag", choices=["rag", "graphrag"])
    a.add_argument("--data", default="data"); a = a.parse_args()
    r = investigate(a.tx, Toolbox(a.mode, a.data), make_client(), os.environ["LLM_MODEL"])
    for m in r.pop("messages"):
        for c in m.get("tool_calls", []):
            print("->", c["function"]["name"], c["function"]["arguments"][:200])
    print(json.dumps(r, indent=2))
