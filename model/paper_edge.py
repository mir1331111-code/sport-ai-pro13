"""Forward-only EV experiment on frozen consensus decisions. No portfolio writes."""

from collections import defaultdict
from math import fsum

from model.forecast_ledger import OUTCOMES

VERSION = "positive-ev-v1"


def freeze(row):
    pick = row["pick"]
    edge = row["blend"][pick] * row["odds"][pick] - 1
    return dict(
        version=VERSION, ev=edge, accepted=row["reason"] == "selected" and edge > 1e-12
    )


def accepted(row):
    trial = row.get("edge_trial")
    return bool(trial and trial.get("accepted") and trial == freeze(row))


def favorite(row):
    # Stable tie break follows the ledger's H, D, A order.
    return min(OUTCOMES, key=row["odds"].get)


def performance(rows, *, benchmark=False):
    gains = []
    hits = 0
    for row in rows:
        if row.get("result") not in OUTCOMES:
            continue
        pick = favorite(row) if benchmark else row["pick"]
        hit = row["result"] == pick
        hits += hit
        gains.append(row["odds"][pick] - 1 if hit else -1)
    n = len(gains)
    total = round(fsum(gains), 8)
    return dict(
        n=n,
        hits=hits,
        accuracy=hits / n if n else None,
        units=total if n else None,
        roi=total / n if n else None,
    )


def band(row):
    price = row["odds"][row["pick"]]
    if price < 1.3:
        return "< 1,30"
    if price < 1.5:
        return "1,30 – < 1,50"
    if price < 2:
        return "1,50 – < 2,00"
    return "≥ 2,00"


def groups(rows, dimension):
    buckets = defaultdict(list)
    for row in rows:
        if row.get("result") in OUTCOMES:
            key = band(row) if dimension == "odds" else row.get(dimension) or "—"
            buckets[key].append(row)
    for key, items in sorted(
        buckets.items(), key=lambda pair: (-len(pair[1]), pair[0])
    ):
        yield key, performance(items), performance(items, benchmark=True)
