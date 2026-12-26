"""Look at the payment network around one transaction and list structural indicators."""
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

FMT = "%Y-%m-%d %H:%M"
WINDOW_DAYS = 4   # days before and after the flagged payment
MAX_EDGES = 80    # per account and direction


class PaymentGraph:
    def __init__(self, data="data"):
        path = (Path(data) / "transactions.db").resolve()
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self.db.row_factory = sqlite3.Row

    def tx(self, tx_id):
        r = self.db.execute("SELECT * FROM transactions WHERE tx_id=?", (tx_id,)).fetchone()
        return dict(r) if r else None

    def edges(self, acct, side, lo, hi):
        """side 'src' = payments out of acct, 'dst' = payments into acct."""
        key = (acct, side)
        if key not in self._cache:
            self._cache[key] = [dict(r) for r in self.db.execute(
                f"SELECT * FROM transactions WHERE {side}=? AND ts BETWEEN ? AND ? AND src<>dst "
                "ORDER BY ts LIMIT ?", (acct, lo, hi, MAX_EDGES))]
        return self._cache[key]

    def analyse(self, tx_id):
        f = self.tx(tx_id)
        if not f:
            raise ValueError(f"unknown tx_id {tx_id}")
        t = datetime.strptime(f["ts"], FMT)
        lo, hi = ((t + timedelta(days=d)).strftime(FMT) for d in (-WINDOW_DAYS, WINDOW_DAYS))
        self._cache = {}
        out = lambda a: self.edges(a, "src", lo, hi)
        inc = lambda a: self.edges(a, "dst", lo, hi)
        s, d = f["src"], f["dst"]

        def like(e, ref=f):  # similar size; amounts in other currencies cannot be compared
            return e["currency"] != ref["currency"] or .5 <= e["amount"] / max(ref["amount"], 1e-6) <= 2

        found = {}

        def add(name, strength, detail, evidence):
            strength = min(1.0, strength)
            if strength > 0 and strength > found.get(name, {}).get("strength", 0):
                ids = list(dict.fromkeys(e["tx_id"] for e in evidence))[:12]
                found[name] = dict(strength=round(strength, 2), detail=detail, tx_ids=ids)

        so, di = [e for e in out(s) if like(e)], [e for e in inc(d) if like(e)]
        n = len({e["dst"] for e in so})
        if n >= 4:
            add("many_receivers", n / 6, f"{s} sent similar amounts to {n} receivers", so)
        n = len({e["src"] for e in di})
        if n >= 4:
            add("many_senders", n / 6, f"{d} got similar amounts from {n} senders", di)

        for hub in (s, d):
            i, o = [e for e in inc(hub) if like(e)], [e for e in out(hub) if like(e)]
            if i and o:
                split = max(e["ts"] for e in i)
                after = [e for e in o if e["ts"] >= split]
                a, b = {e["src"] for e in i}, {e["dst"] for e in after}
                if len(a) >= 3 and len(b) >= 3:
                    add("collect_then_distribute", min(len(a), len(b)) / 4,
                        f"{hub} collected from {len(a)} senders, then paid {len(b)} receivers", i[:6] + after[:6])

        # Parallel two-step paths: source -> several intermediaries -> one destination.
        for source in {s} | {e["src"] for e in inc(s) if like(e)}:
            ends = defaultdict(dict)
            for e in out(source):
                if like(e) and e["dst"] != source:
                    for e2 in out(e["dst"]):
                        if like(e2) and e2["ts"] >= e["ts"] and e2["dst"] != source:
                            ends[e2["dst"]].setdefault(e["dst"], (e, e2))
            for end, mids in ends.items():
                legs = [x for pair in mids.values() for x in pair]
                if len(mids) >= 3 and tx_id in {x["tx_id"] for x in legs}:
                    add("parallel_paths", len(mids) / 4,
                        f"{len(mids)} intermediaries link {source} to {end}", legs)

        shared = self._shared(s, d, out, inc, like)
        if shared:
            senders, receivers, ev = shared
            add("shared_receivers", len(senders) / 3,
                f"{len(senders)} senders each pay the same {len(receivers)} or more receivers", ev)
            layers = [self._shared(r, e["dst"], out, inc, like) for r in receivers for e in out(r) if like(e)][:40]
            layers += [self._shared(e["src"], x, out, inc, like) for x in senders for e in inc(x) if like(e)][:40]
            for second in filter(None, layers):
                if set(second[0]) != set(senders):
                    add("second_layer", 1, "a second dense sender/receiver layer connects to the first", second[2])
                    break

        # Pass-through: money leaves soon after it arrives.
        def forwards(e):
            limit = (datetime.strptime(e["ts"], FMT) + timedelta(days=2)).strftime(FMT)
            return [x for x in out(e["dst"]) if e["ts"] <= x["ts"] <= limit
                    and (x["currency"] != e["currency"] or .7 <= x["amount"] / max(e["amount"], 1e-6) <= 1.4)]
        nxt = forwards(f)
        prev = [e for e in inc(s) if like(e) and f["tx_id"] in {x["tx_id"] for x in forwards(e)}]
        hops = bool(nxt) + bool(prev) + any(forwards(e) for e in nxt[:5])
        if hops:
            add("pass_through", hops / 3, f"similar amounts forwarded within 2 days across {hops} linked hop(s)",
                prev[:3] + [f] + nxt[:3])

        loop = self._loop(f, out, like)
        if loop:
            add("closed_loop", 1, f"money returns to {s} after {len(loop)} hops", loop)

        # Signs of ordinary business. These must hold for the flagged payment itself,
        # because a launderer's account can also have normal activity.
        allout, allin = out(s), inc(d)
        dsts = [e["dst"] for e in self.db.execute("SELECT dst FROM transactions WHERE src=? LIMIT 500", (s,))]
        if dsts.count(d) >= 2 and len(set(dsts)) >= 8 and len(dsts) / len(set(dsts)) >= 1.6 and len(allout) >= 8:
            add("repeat_batch", 1, f"{s} pays {d} and other receivers repeatedly", allout)
        if len(allin) >= 10 and f["amount"] < 500:
            amounts = sorted(e["amount"] for e in allin)
            if amounts[-2] / max(amounts[1], 1e-6) > 4 and amounts[len(amounts) // 2] < 500:
                add("small_varied_receipts", 1, f"{d} receives many small payments of varied size", allin)

        near = {e["tx_id"]: e for e in out(s) + inc(s) + out(d) + inc(d)}
        near = sorted(near.values(), key=lambda e: (not like(e), abs(datetime.strptime(e["ts"], FMT) - t)))[:15]
        return dict(flagged=f, window=[lo, hi], indicators=found, nearby=near)

    @staticmethod
    def _shared(s, d, out, inc, like):
        """Senders that pay at least 3 of the same receivers as s, where s pays d."""
        mine = {e["dst"]: e for e in out(s) if like(e)}
        if d not in mine or len(mine) < 3:
            return None
        senders, common, ev = [s], set(mine), list(mine.values())
        for other in {e["src"] for e in inc(d) if like(e)} - {s}:
            theirs = {e["dst"]: e for e in out(other) if like(e)}
            if len(set(mine) & set(theirs)) >= 3:
                senders.append(other); common &= set(theirs)
                ev += [theirs[k] for k in set(mine) & set(theirs)]
        return (senders, sorted(common), ev) if len(senders) >= 2 else None

    @staticmethod
    def _loop(f, out, like, max_hops=12, budget=4000):
        """Path from receiver back to sender. Time may step back once, because
        the flagged payment can sit anywhere in the loop."""
        queue, seen = [(f["dst"], f["ts"], False, [f])], set()
        while queue and budget:
            acct, ts, wrapped, path = queue.pop(0)
            for e in out(acct):
                budget -= 1
                if budget <= 0:
                    return None
                back = e["ts"] < ts
                if not like(e) or (back and wrapped) or (wrapped and e["ts"] > f["ts"]):
                    continue
                if back and e["ts"] > f["ts"]:
                    continue
                w = wrapped or back
                if e["dst"] == f["src"] and len(path) >= 2:
                    return path + [e]
                if len(path) < max_hops - 1 and (e["dst"], w) not in seen:
                    seen.add((e["dst"], w)); queue.append((e["dst"], e["ts"], w, path + [e]))
        return None
