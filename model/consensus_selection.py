"""Experimental, paper-only 1X2 selection. Live and historical decisions use the same rules."""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta, timezone
from functools import lru_cache
import json
import math

from betting.market_consensus import bookmaker_lines, consensus_movement, fresh_quote, market_consensus
from betting.market_math import PRODUCTION_MODEL_WEIGHT
from config import APP_VERSION, STRONG_FORECAST_MIN_PROB
from model.forecast_ledger import OUTCOMES, _odds, _probabilities
from model.forecast_quality import verified_results
from model.independent_forecasts import _fixture_identity, _observed_time

BASE = f"main-model-v{APP_VERSION}"
VERSION = f"consensus-v1-{BASE}"
WINDOW = timedelta(hours=24)
LOOKBACK = timedelta(hours=72)
MIN_GAP = timedelta(minutes=10)
MIN_PROBABILITY = STRONG_FORECAST_MIN_PROB
MIN_TRAIN = 120
MIN_PRIOR = 60
MAX_SPREAD = .12
DROP = .02


def favorite(p):
    return max(OUTCOMES, key=p.get)


@lru_cache(maxsize=65_536)
def _matches(fixture, home, away, division):
    # League names are not unique across countries, ages or competitions.
    if not fixture.startswith("ind:") or not division or division == "G":
        return False
    identity = _fixture_identity({"date_iso": fixture.split(":")[1], "div": division,
                                  "match": f"{home} vs {away}"})
    return bool(identity and identity[0] == fixture)


def _components(p):
    # Estimate draw risk separately from the home share of decisive games.
    decisive = p["H"] + p["A"]
    return p["D"], p["H"] / decisive if decisive else .5


class Calibration:
    """Incremental calibration, frozen at 00:00 UTC on each prediction day."""

    def __init__(self, rows, targets):
        divisions = defaultdict(set)
        for league, div in targets:
            divisions[league].add(div)
        self.divisions = divisions
        self.pending = sorted(
            ((_observed_time(r["settled_at"]), r) for r in verified_results(
                r for r in rows if r.get("model_version") == BASE
            )), key=lambda pair: pair[0], reverse=True,
        )
        self.stats = defaultdict(lambda: [0, 0.])
        self.trained = 0
        self.cutoff = None

    def _advance(self, at):
        cutoff = at.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        if self.cutoff and cutoff < self.cutoff:
            raise ValueError("calibration must run chronologically")
        self.cutoff = cutoff
        while self.pending and self.pending[-1][0] < cutoff:
            _, row = self.pending.pop()
            local = next((d for d in self.divisions.get(row.get("league"), ())
                          if _matches(row["fixture_id"], row["home_team"], row["away_team"], d)), None)
            self.trained += 1
            draw, home = _components(row["probabilities"])
            for scope in (None, local) if local else (None,):
                # Similar-strength teams have different draw rates from heavy favourites.
                for side, prob, bucket in (("D", draw, int(abs(home - .5) * 5)),
                                           ("H", home, int(home * 5))):
                    if side == "H" and row["result"] == "D":
                        continue
                    cell = self.stats[scope, side, bucket]
                    cell[0] += 1
                    cell[1] += (row["result"] == side) - prob

    def predict(self, base, division, at):
        self._advance(at)
        draw, home = _components(base)
        count = self.stats[division, "D", int(abs(home - .5) * 5)][0]
        if self.trained < MIN_TRAIN:
            return dict(base), 0

        def correct(side, p, bucket):
            n, error = self.stats[None, side, bucket]
            local_n, local_error = self.stats[division, side, bucket]
            # Pool other leagues towards zero residual, then shrink local residuals
            # to that estimate. Tiny samples cannot dominate a rare outcome.
            pooled = (error - local_error) / (n - local_n + MIN_TRAIN)
            correction = (local_error + MIN_PRIOR * pooled) / (local_n + MIN_PRIOR)
            return min(.99, max(.01, p + correction))

        d = correct("D", draw, int(abs(home - .5) * 5))
        h = correct("H", home, int(home * 5))
        return {"H": (1 - d) * h, "D": d, "A": (1 - d) * (1 - h)}, count


def observation(row, line, at):
    """Validate a named, coherent full-time line for the exact saved forecast."""
    try:
        fixture = row["fixture_id"]
        kickoff = _observed_time(row["kickoff_at"])
        saved = _observed_time(row["created_at"])
        ready = _observed_time(row["forecast_at"])
        received = _observed_time(line["odds_received_at"])
        context = line["market_context"]
        division = context["division"]
        provider = context.get("provider_updated_at")
        if not (row["model_version"] == BASE and row["timing_verified"]
                and ready and saved and kickoff and ready <= saved <= at < kickoff
                and kickoff - at <= LOOKBACK and fresh_quote(received, at, provider)
                and _matches(fixture, row["home_team"], row["away_team"], division)):
            return None
        lines = bookmaker_lines(context["lines"])
        odds = _odds(line["odds"])
        book = " ".join(line["bookmaker"].split())
        if len(lines) < 2 or not any(
                x["bookmaker"].casefold() == book.casefold() and x["odds"] == odds for x in lines):
            return None
        return dict(fixture_id=fixture, forecast_key=row["forecast_key"], kickoff=kickoff, at=at,
                    division=division, league=row.get("league"), base=_probabilities(row["probabilities"]),
                    received=received, provider=provider, lines=lines, odds=odds, bookmaker=book)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return None


def saved_observation(row, snapshot):
    """Replay only the price and context actually recorded at the time."""
    try:
        at = _observed_time(snapshot["recorded_at"])
        model_at = _observed_time(snapshot["model_at"])
        if not (at and model_at and model_at <= at and snapshot["forecast_key"] == row["forecast_key"]
                and _observed_time(snapshot["kickoff_at"]) == _observed_time(row["kickoff_at"])):
            return None
        line = {"odds_received_at": snapshot["odds_received_at"], "bookmaker": snapshot["bookmaker"],
                "odds": json.loads(snapshot["odds_json"]),
                "market_context": json.loads(snapshot["market_context_json"])}
        return observation(row, line, at)
    except (TypeError, ValueError, KeyError):
        return None


def decide(item, earlier, calibrator):
    """Freeze the first comparable observation inside the final 24 hours, even on a pass."""
    base, lines = item["base"], item["lines"]
    calibrated, local_n = calibrator.predict(base, item["division"], item["at"])
    consensus = market_consensus(lines)
    market = consensus["probabilities"]
    w = PRODUCTION_MODEL_WEIGHT
    blend = {k: w * calibrated[k] + (1 - w) * market[k] for k in OUTCOMES}
    pick = favorite(blend)
    votes = sum(favorite(line["probabilities"]) == pick for line in lines)
    movement = None
    if (earlier and earlier["fixture_id"] == item["fixture_id"] and earlier["kickoff"] == item["kickoff"]
            and earlier["at"] < item["at"] and earlier["received"] + MIN_GAP <= item["received"]
            and (not earlier["provider"] or not item["provider"]
                 or _observed_time(earlier["provider"]) < _observed_time(item["provider"]))):
        movement = consensus_movement(earlier["lines"], lines)
    reason = "selected"
    if blend[pick] < MIN_PROBABILITY:
        reason = "probability"
    elif pick != favorite(calibrated) or pick != favorite(market) or 2 * votes <= len(lines):
        reason = "agreement"
    elif consensus["spread"] > MAX_SPREAD:
        reason = "spread"
    elif (movement and movement["delta"][pick] <= -DROP
          and 2 * movement["supporting"][pick] > movement["books"]):
        reason = "movement"
    return {
        "base": base, "calibrated": calibrated, "market": market, "blend": blend,
        "odds": item["odds"], "bookmaker": item["bookmaker"], "reason": reason,
        "pick": pick, "votes": votes, "books": len(lines), "spread": consensus["spread"],
        "movement": movement, "earlier": earlier["received"].isoformat() if movement else None,
        "trained": calibrator.trained, "local_n": local_n, "division": item["division"],
        "cutoff": calibrator.cutoff.isoformat(), "received": item["received"].isoformat(),
        "provider": item["provider"],
    }


def scores(rows, variant):
    """One unit per match, all variants priced at the same bookmaker and receipt."""
    n = hits = 0
    gain = brier = draw_brier = loss = 0.
    for row in rows:
        result = row.get("result")
        if result not in OUTCOMES:
            continue
        p = row[variant]
        pick = favorite(p)
        n += 1
        hits += pick == result
        gain += (pick == result) * row["odds"][pick] - 1
        brier += sum((p[k] - (k == result)) ** 2 for k in OUTCOMES)
        draw_brier += (p["D"] - (result == "D")) ** 2
        loss -= math.log(max(p[result], 1e-15))
    return dict(n=n, hits=hits, accuracy=hits / n if n else None, units=gain,
                roi=gain / n if n else None, brier=brier / n if n else None,
                draw_brier=draw_brier / n if n else None, log_loss=loss / n if n else None)


def replay(rows, snapshots, *, now):
    """Walk forward by recording time. Do not write reconstructed decisions to SQLite."""
    forecasts = {r["forecast_key"]: r for r in rows if r.get("model_version") == BASE}
    samples = []
    for snap in snapshots:
        source = forecasts.get(snap["forecast_key"])
        item = saved_observation(source, snap) if source else None
        if item and item["at"] <= now:
            samples.append(item)
    samples.sort(key=lambda i: (i["at"], i["received"], i["fixture_id"]))
    calibration = Calibration(rows, {(i["league"], i["division"]) for i in samples})
    results = {r["forecast_key"]: r["result"] for r in verified_results(forecasts.values(), now=now)}
    previous, decisions = {}, {}
    for item in samples:
        key = item["fixture_id"]
        if key in decisions:
            continue
        if item["kickoff"] - item["at"] > WINDOW:
            previous.setdefault(key, item)
            continue
        prediction = decide(item, previous.get(key), calibration)
        decisions[key] = dict(prediction, fixture_id=key, kickoff=item["kickoff"], recorded=item["at"],
                              result=results.get(item["forecast_key"]))
    return list(decisions.values())
