"""Load IBM AML files into SQLite.

transactions.db is what the agent can query. Labels go to a separate file,
labels.db, so the agent cannot read the answers.
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

NAMES = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amount_received",
         "currency_received", "amount", "currency", "format", "label"]


def _clean(df):
    df["ts"] = pd.to_datetime(df.ts, format="%Y/%m/%d %H:%M").dt.strftime("%Y-%m-%d %H:%M")
    df["src"] = df.from_bank.str.lstrip("0") + "_" + df.from_acct
    df["dst"] = df.to_bank.str.lstrip("0") + "_" + df.to_acct
    for c in ("amount", "amount_received"):
        df[c] = df[c].astype(float).round(6)  # Bitcoin amounts can be tiny
    return df


def read_patterns(path):
    rows, kind, pid = [], None, -1
    for line in open(path):
        line = line.strip()
        if line.startswith("BEGIN"):
            kind = line.split(" - ", 1)[1].split(":")[0].strip().lower().replace("-", "_"); pid += 1
        elif line.startswith("END"):
            kind = None
        elif line and kind:
            rows.append(line.split(",")[:11] + [pid, kind])
    return _clean(pd.DataFrame(rows, columns=NAMES + ["pattern_id", "typology"]))


def ingest(trans, patterns, data="data", max_rows=None):
    data = Path(data); data.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(trans, header=0, names=NAMES, dtype=str, nrows=max_rows)
    df = _clean(df).sort_values("ts", kind="stable").reset_index(drop=True)
    df["tx_id"] = df.index + 1
    df["label"] = df.label.astype(int)

    key = ["ts", "src", "dst", "amount", "format"]
    pat = read_patterns(patterns)
    # Number repeats so identical payments match one to one.
    pat["rep"] = pat.groupby(key).cumcount()
    bad = df.loc[df.label == 1, key + ["tx_id"]].copy()
    bad["rep"] = bad.groupby(key).cumcount()
    pat = pat.merge(bad, on=key + ["rep"], how="left")
    complete = pat.groupby("pattern_id").tx_id.transform(lambda s: s.notna().all())
    pat = pat[complete].astype({"tx_id": int})

    for f in ("transactions.db", "labels.db"):
        (data / f).unlink(missing_ok=True)
    with sqlite3.connect(data / "transactions.db") as c:
        df[["tx_id", "ts", "src", "dst", "amount", "currency", "amount_received",
            "currency_received", "format"]].to_sql("transactions", c, index=False, chunksize=100_000)
        c.executescript("CREATE UNIQUE INDEX i_tx ON transactions(tx_id);"
                        "CREATE INDEX i_src ON transactions(src, ts); CREATE INDEX i_dst ON transactions(dst, ts);")
    with sqlite3.connect(data / "labels.db") as c:
        df.loc[df.label == 1, ["tx_id"]].to_sql("laundering", c, index=False)
        pat[["tx_id", "pattern_id", "typology"]].to_sql("patterns", c, index=False)
    stats = dict(transactions=len(df), accounts=len(set(df.src) | set(df.dst)),
                 laundering=int(df.label.sum()), complete_patterns=int(pat.pattern_id.nunique()))
    print(stats)
    return stats


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--trans", required=True); a.add_argument("--patterns", required=True)
    a.add_argument("--data", default="data"); a.add_argument("--max-rows", type=int)
    a = a.parse_args(); ingest(a.trans, a.patterns, a.data, a.max_rows)
