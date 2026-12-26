"""Two ways to find relevant typology documents.

TextRetriever (plain RAG): TF-IDF similarity between a text query and documents.
GraphRetriever (GraphRAG): observed account structure -> indicators -> typologies,
walking a small knowledge graph, and returning the payments that support each link.
"""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from .graph import PaymentGraph

DOCS = json.loads((Path(__file__).parent.parent / "knowledge" / "typologies.json").read_text())


class TextRetriever:
    def __init__(self):
        self.ids = list(DOCS)
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.m = self.vec.fit_transform([DOCS[i]["title"] + ". " + DOCS[i]["text"] for i in self.ids])

    def search(self, query, k=3):
        s = (self.m @ self.vec.transform([query]).T).toarray().ravel()
        return [dict(typology=self.ids[i], score=round(float(s[i]), 3), text=DOCS[self.ids[i]]["text"])
                for i in s.argsort(kind="stable")[::-1][:k]]


class GraphRetriever:
    def __init__(self, data="data"):
        self.graph = PaymentGraph(data)

    def search(self, tx_id, k=3):
        a = self.graph.analyse(tx_id)
        ranked = []
        for tid, doc in DOCS.items():
            matched = {i: a["indicators"][i] for i in doc["indicators"] if i in a["indicators"]}
            score = sum(doc["indicators"][i] * m["strength"] for i, m in matched.items())
            if score:
                ranked.append(dict(typology=tid, score=round(score, 2), text=doc["text"], matched_indicators=matched))
        ranked.sort(key=lambda r: -r["score"])
        cols = ["tx_id", "ts", "src", "dst", "amount", "currency"]  # compact table, to save tokens
        nearby = dict(columns=cols, rows=[[e[c] for c in cols] for e in a["nearby"]])
        return dict(window=a["window"], documents=ranked[:k], nearby_payments=nearby)
