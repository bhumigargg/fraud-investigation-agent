"""XGBoost fraud score. Features use only transactions that came earlier."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve


_CODES = {}  # text value -> integer, to keep memory low on millions of rows


def _compact(part):
    """Turn text columns into integers. src and dst share one code table."""
    def code(col, table):
        seen = _CODES.setdefault(table, {})
        return [seen.setdefault(v, len(seen)) for v in col]
    return pd.DataFrame({
        "tx_id": part.tx_id.astype("int32"), "ts": pd.to_datetime(part.ts), "amount": part.amount,
        "src_bank": code(part.src.str.split("_").str[0], "bank"), "dst_bank": code(part.dst.str.split("_").str[0], "bank"),
        "src": code(part.src, "account"), "dst": code(part.dst, "account"),
        "format": code(part.format, "format"), "currency": code(part.currency, "currency"),
        "currency_received": code(part.currency_received, "currency")}).astype(
        {k: "int32" for k in ("src_bank", "dst_bank", "src", "dst", "format", "currency", "currency_received")})


def features(df):
    """df must be sorted by tx_id, which is time order."""
    t = df.ts
    minutes = (t - t.min()).dt.total_seconds() / 60
    x = pd.DataFrame(index=df.index)
    x["log_amount"] = np.log1p(df.amount)
    x["hour"], x["weekday"] = t.dt.hour, t.dt.dayofweek
    x["format"] = df.format
    x["currency"] = df.currency
    x["cross_currency"] = (df.currency != df.currency_received).astype(int)
    x["cross_bank"] = (df.src_bank != df.dst_bank).astype(int)
    x["self_transfer"] = (df.src == df.dst).astype(int)
    x["pair_count"] = df.groupby(["src", "dst"]).cumcount()
    new_pair = (x.pair_count == 0).astype(int)
    x["src_distinct_receivers"] = new_pair.groupby(df.src).cumsum() - new_pair
    x["dst_distinct_senders"] = new_pair.groupby(df.dst).cumsum() - new_pair
    x["src_out_count"] = df.groupby("src").cumcount()
    x["dst_in_count"] = df.groupby("dst").cumcount()
    past_sum = df.groupby("src").amount.cumsum() - df.amount
    # Past amounts can be zero or tiny, so keep the ratio finite.
    past_mean = (past_sum / x.src_out_count.replace(0, np.nan)).clip(lower=1e-6)
    x["amount_vs_src_mean"] = (df.amount / past_mean).clip(upper=1e6)
    x["mins_since_src_out"] = minutes.groupby(df.src).diff()

    # Money in and out of each account on one timeline, to see pass-through behaviour.
    n = len(df)
    ev = pd.DataFrame({"acct": np.r_[df.src.values, df.dst.values], "is_in": np.r_[np.zeros(n), np.ones(n)],
                       "m": np.r_[minutes.values, minutes.values], "row": np.r_[np.arange(n), np.arange(n)]})
    ev = ev.sort_values(["row", "is_in"], kind="stable")
    ev["in_count"] = ev.groupby("acct").is_in.cumsum() - ev.is_in
    ev["out_count"] = ev.groupby("acct").cumcount() - ev.in_count
    ev["last_in"] = ev.m.where(ev.is_in == 1)
    ev["last_in"] = ev.groupby("acct").last_in.ffill()
    out, inc = ev[ev.is_in == 0].sort_values("row"), ev[ev.is_in == 1].sort_values("row")
    x["src_in_count"] = out.in_count.values
    x["mins_since_src_in"] = minutes.values - out.last_in.values
    x["dst_out_count"] = inc.out_count.values
    return x.astype("float32")


def train(data="data", seed=0):
    data = Path(data)
    with sqlite3.connect(data / "transactions.db") as c:
        df = pd.concat(_compact(part) for part in pd.read_sql(
            "SELECT * FROM transactions ORDER BY tx_id", c, chunksize=250_000))
    df = df.reset_index(drop=True)
    _CODES.clear()
    with sqlite3.connect(data / "labels.db") as c:
        bad = pd.read_sql("SELECT tx_id FROM laundering", c).tx_id
    y = df.tx_id.isin(bad).astype(int).values
    x = features(df)

    # IBM's files end with several near-empty days that are almost all laundering.
    # Leave those out so the test score is not inflated.
    day = df.ts.dt.normalize()
    volume = day.map(day.value_counts())
    keep = np.flatnonzero((volume >= 0.05 * day.value_counts().median()).values)
    a, b = int(len(keep) * .6), int(len(keep) * .8)
    tr, va, te = keep[:a], keep[a:b], keep[b:]

    m = xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=.05, subsample=.8, colsample_bytree=.8,
                          min_child_weight=5, eval_metric="aucpr", early_stopping_rounds=40, tree_method="hist",
                          random_state=seed)
    m.fit(x.iloc[tr], y[tr], eval_set=[(x.iloc[va], y[va])], verbose=False)
    pv, pt = m.predict_proba(x.iloc[va])[:, 1], m.predict_proba(x.iloc[te])[:, 1]
    p, r, th = precision_recall_curve(y[va], pv)
    f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    threshold = float(th[f1[:-1].argmax()])
    hit = pt >= threshold
    tp = int((hit & (y[te] == 1)).sum())
    out = dict(test_rows=len(te), test_laundering=int(y[te].sum()), base_rate=float(y[te].mean()),
               pr_auc=float(average_precision_score(y[te], pt)), threshold=threshold,
               precision=tp / max(int(hit.sum()), 1), recall=tp / max(int(y[te].sum()), 1))
    m.save_model(data / "model.json")
    (data / "model_metrics.json").write_text(json.dumps(out, indent=2))
    s = pd.DataFrame({"tx_id": df.tx_id.values[te], "score": pt})
    s["percentile"] = s.score.rank(pct=True) * 100
    with sqlite3.connect(data / "scores.db") as c:  # held-out period only
        s.to_sql("scores", c, index=False, if_exists="replace")
        c.execute("CREATE UNIQUE INDEX i_s ON scores(tx_id)")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--data", default="data"); train(a.parse_args().data)
