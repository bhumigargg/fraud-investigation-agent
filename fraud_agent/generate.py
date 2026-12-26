"""Small synthetic dataset in the same file format as IBM's AML data.

Only for tests and quick demos. Report results on the real IBM files instead.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received",
        "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
FORMATS = ["ACH", "Cheque", "Credit Card", "Wire", "Cash"]
DAY = 1440  # minutes


def pattern_edges(kind, rng, pick):
    """Return ordered (step, source, target) edges for one laundering pattern."""
    n = int(rng.integers(4, 10))
    if kind == "FAN-OUT":
        a = pick(n + 1); return [(0, a[0], x) for x in a[1:]]
    if kind == "FAN-IN":
        a = pick(n + 1); return [(0, x, a[0]) for x in a[1:]]
    if kind == "CYCLE":
        a = pick(n); return [(i, a[i], a[(i + 1) % n]) for i in range(n)]
    if kind == "RANDOM":
        a = pick(n); return [(i, a[i], a[i + 1]) for i in range(n - 1)]
    if kind == "SCATTER-GATHER":
        a = pick(n + 2); return [(0, a[0], m) for m in a[2:]] + [(1, m, a[1]) for m in a[2:]]
    if kind == "GATHER-SCATTER":
        a = pick(2 * n + 1)
        return [(0, x, a[0]) for x in a[1:n + 1]] + [(1, a[0], x) for x in a[n + 1:]]
    k = int(rng.integers(3, 5))
    if kind == "BIPARTITE":
        a = pick(2 * k); return [(0, s, t) for s in a[:k] for t in a[k:]]
    a = pick(3 * k)  # STACK: two bipartite layers
    return ([(0, s, t) for s in a[:k] for t in a[k:2 * k]]
            + [(1, s, t) for s in a[k:2 * k] for t in a[2 * k:]])


KINDS = ["FAN-OUT", "FAN-IN", "CYCLE", "RANDOM", "SCATTER-GATHER", "GATHER-SCATTER", "BIPARTITE", "STACK"]


def generate(out, accounts=6000, background=120_000, patterns=480, days=14, seed=7):
    rng = np.random.default_rng(seed)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    banks = rng.integers(1, 40, accounts)
    horizon = days * DAY
    rows = []  # minute, src, dst, amount, format, label, pattern

    # Everyday payments: each account mostly pays a few regular counterparties.
    contacts = rng.integers(0, accounts, (accounts, 6))
    src = rng.integers(0, accounts, background)
    dst = np.where(rng.random(background) < .85, contacts[src, rng.integers(0, 6, background)],
                   rng.integers(0, accounts, background))
    amt = rng.lognormal(6.2, 1.5, background)
    for r in zip(rng.integers(0, horizon, background), src, dst, amt, rng.integers(0, 5, background)):
        if r[1] != r[2]:
            rows.append((*r, 0, -1))
    # Legitimate hubs that look like fan-out and fan-in.
    for _ in range(60):
        s, staff = rng.integers(0, accounts), rng.integers(0, accounts, 25)
        for start in rng.integers(0, horizon - DAY, 2):
            for d in staff:
                rows.append((start + rng.integers(0, 90), s, d, rng.normal(2500, 400), 0, 0, -1))
    for _ in range(60):
        shop = rng.integers(0, accounts)
        for s in rng.integers(0, accounts, 60):
            rows.append((rng.integers(0, horizon), s, shop, rng.lognormal(4, .8), 2, 0, -1))
    # Laundering patterns.
    for p in range(patterns):
        edges = pattern_edges(KINDS[p % 8], rng, lambda k: rng.choice(accounts, k, replace=False))
        start, base = rng.integers(0, horizon - 3 * DAY), rng.lognormal(8, 1)
        for step, s, d in edges:
            gap = 0.35 * DAY if KINDS[p % 8] in ("CYCLE", "RANDOM") else 1.5 * DAY
            minute = start + step * gap + rng.integers(0, int(gap * .9))
            fmt = 0 if rng.random() < .7 else rng.integers(0, 5)
            rows.append((min(minute, horizon - 1), s, d, base * rng.uniform(.8, 1.1), fmt, 1, p))

    df = pd.DataFrame(rows, columns=["m", "s", "d", "amt", "fmt", "lab", "pat"]).sort_values("m", kind="stable")
    df["amt"] = df.amt.clip(lower=1).round(2)
    ts = pd.Timestamp("2022-09-01") + pd.to_timedelta(df.m.astype(int), unit="min")
    acct = lambda c: [f"8{int(x):08X}" for x in c]
    t = pd.DataFrame({
        "Timestamp": ts.dt.strftime("%Y/%m/%d %H:%M"), "From Bank": [f"{banks[x]:03d}" for x in df.s],
        "Account": acct(df.s), "To Bank": [f"{banks[x]:03d}" for x in df.d], "Account.1": acct(df.d),
        "Amount Received": df.amt, "Receiving Currency": "US Dollar", "Amount Paid": df.amt,
        "Payment Currency": "US Dollar", "Payment Format": [FORMATS[int(i)] for i in df.fmt],
        "Is Laundering": df.lab})
    t.rename(columns={"Account.1": "Account"}).to_csv(out / "demo_Trans.csv", index=False)
    with open(out / "demo_Patterns.txt", "w") as f:
        for p in range(patterns):
            f.write(f"BEGIN LAUNDERING ATTEMPT - {KINDS[p % 8]}\n")
            t[(df.pat == p).values].to_csv(f, header=False, index=False)
            f.write(f"END LAUNDERING ATTEMPT - {KINDS[p % 8]}\n\n")
    return out / "demo_Trans.csv", out / "demo_Patterns.txt"


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--out", default="data/raw"); a.add_argument("--seed", type=int, default=7)
    a = a.parse_args(); print(*generate(a.out, seed=a.seed))
