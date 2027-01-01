"""One unit per priced prediction, settled at the raw decimal price."""

from collections import defaultdict
from math import fsum
from random import Random

from model.forecast_ledger import OUTCOMES


def ticket(row, distribution):
    pick = max(OUTCOMES, key=distribution.get)
    odds = row["prices"].get(pick)
    hit = pick == row["actual"]
    return dict(
        **{
            key: row[key]
            for key in ("cohort", "day", "league", "home", "away", "actual")
        },
        pick=pick,
        probability=distribution[pick],
        odds=odds,
        hit=hit,
        stake_units=1 if odds is not None else 0,
        profit_units=None if odds is None else round(odds - 1, 8) if hit else -1,
    )


def economics(tickets, *, bootstrap=False):
    priced = [t for t in tickets if t["odds"] is not None]
    n = len(priced)
    wins = [t for t in priced if t["hit"]]
    profit = round(fsum(t["profit_units"] for t in priced), 8)
    return dict(
        selected=len(tickets),
        priced=n,
        missing=len(tickets) - n,
        coverage=n / len(tickets) if tickets else None,
        wins=len(wins),
        stake_units=n,
        profit_units=profit if n else None,
        roi=profit / n if n else None,
        mean_odds=fsum(t["odds"] for t in priced) / n if n else None,
        mean_winning_odds=fsum(t["odds"] for t in wins) / len(wins) if wins else None,
        break_even_winning_odds=n / len(wins) if wins else None,
        mean_break_even_probability=fsum(1 / t["odds"] for t in priced) / n
        if n
        else None,
        roi_interval_95=_interval(priced) if bootstrap else None,
    )


def _interval(priced):
    days = defaultdict(list)
    for t in priced:
        days[t["day"]].append(t["profit_units"])
    if len(days) < 2:
        return None
    samples = [(fsum(values), len(values)) for values in days.values()]
    rng = Random(20261224)
    ratios = []
    for _ in range(5000):
        profits, stakes = zip(*rng.choices(samples, k=len(samples)))
        ratios.append(fsum(profits) / sum(stakes))
    ratios.sort()
    return [ratios[125], ratios[4874]]
