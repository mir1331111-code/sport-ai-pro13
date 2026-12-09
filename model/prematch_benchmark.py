"""Paired 1X2 evaluation on timestamped observations from the live scanner."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from itertools import chain

from betting.market_consensus import QUOTE_MAX_AGE, bookmaker_lines, consensus_movement, market_consensus
from betting.market_math import PRODUCTION_MODEL_WEIGHT, proportional_devig
from model.forecast_ledger import OUTCOMES, _probabilities
from model.walk_forward import MARKET_BLEND_WEIGHTS, _metrics, _paired_differences


LEAD_WINDOWS = (
    (2, "До 2 часов"),
    (6, "От 2 до 6 часов"),
    (24, "От 6 до 24 часов"),
    (48, "От 24 до 48 часов"),
    (float("inf"), "От 48 часов"),
)
MODEL_WEIGHTS = tuple(sorted({0.0, *MARKET_BLEND_WEIGHTS, 1.0}))
RELIABILITY_MIN_MATCHES = 50
ALL_LEAD_WINDOWS = "Все интервалы"


def _keep_latest(fixtures: dict, row: dict) -> None:
    fixture_id = row["fixture_id"]
    if fixture_id not in fixtures or row["rank"] > fixtures[fixture_id]["rank"]:
        fixtures[fixture_id] = row


def prematch_cohorts(rows: list[dict], *, provider_time_only: bool = False) -> dict[str, list[dict]]:
    """Keep the latest pre-match observation per fixture in each lead window."""
    cohorts = {label: {} for _, label in LEAD_WINDOWS}
    observations = []
    for row in rows:
        try:
            kickoff, model_at, quote_at, recorded_at = (
                datetime.fromisoformat(row[key]) for key in
                ("kickoff_at", "model_at", "odds_received_at", "recorded_at")
            )
            if any(stamp.utcoffset() is None for stamp in (kickoff, model_at, quote_at, recorded_at)):
                continue
            ready_at = max(model_at, quote_at)
            if not ready_at <= recorded_at < kickoff or abs((model_at - quote_at).total_seconds()) > 1800:
                continue
            model = _probabilities(json.loads(row["probabilities_json"]))
            odds = json.loads(row["odds_json"])
            market = proportional_devig(
                odds, OUTCOMES, bookmaker_by_pick=dict.fromkeys(OUTCOMES, row["bookmaker"]),
            )
        except (ValueError, KeyError, TypeError):
            continue
        if market is None:
            continue
        hours = (kickoff - ready_at).total_seconds() / 3600
        label = next(label for bound, label in LEAD_WINDOWS if hours < bound)
        fixture_id = row["fixture_id"]
        observed_lines = []
        division = ""
        provider_at = None
        if row.get("market_context_json") and recorded_at - quote_at <= QUOTE_MAX_AGE:
            try:
                context = json.loads(row["market_context_json"])
                observed_lines = bookmaker_lines(context["lines"])
                division = str(context["division"] or "")
            except (ValueError, KeyError, TypeError):
                context = {}
            if isinstance(context, dict) and context.get("provider_updated_at"):
                try:
                    provider_at = datetime.fromisoformat(context["provider_updated_at"])
                    if provider_at.utcoffset() is None or provider_at > quote_at or recorded_at - provider_at > QUOTE_MAX_AGE:
                        continue
                except (ValueError, TypeError):
                    continue
        if provider_time_only and provider_at is None:
            continue
        observations.append({
            **row, "rank": (ready_at, model_at, quote_at), "model": model, "market": market,
            "consensus": market_consensus(observed_lines), "bookmaker_lines": observed_lines,
            "lead": label, "division": division, "quote_at": quote_at,
            "provider_updated_at": provider_at, "market_at": provider_at or quote_at,
            "matchday": fixture_id.split(":", 2)[1] if fixture_id.startswith("ind:")
            else kickoff.date().isoformat(),
        })

    previous = {}
    for observation in sorted(observations, key=lambda row: row["market_at"]):
        if observation["consensus"]:
            source_key = (observation["fixture_id"], bool(observation["provider_updated_at"]))
            pair = previous.get(source_key)
            if pair and pair["market_at"] < observation["market_at"]:
                changes = consensus_movement(pair["bookmaker_lines"], observation["bookmaker_lines"])
                if changes:
                    observation["movement"] = changes
            elif pair and pair.get("movement") and pair["bookmaker_lines"] == observation["bookmaker_lines"]:
                observation["movement"] = pair["movement"]
            if pair is None or pair["market_at"] < observation["market_at"]:
                previous[source_key] = observation
        _keep_latest(cohorts[observation["lead"]], observation)
    return {label: list(fixtures.values()) for label, fixtures in cohorts.items()}


def pooled_prematch_cohort(cohorts: dict[str, list[dict]]) -> list[dict]:
    """Keep one latest observation per fixture across all lead windows."""
    fixtures = {}
    for row in chain.from_iterable(cohorts.values()):
        _keep_latest(fixtures, row)
    return list(fixtures.values())


def evaluate_prematch_cohort(cohort: list[dict]) -> dict:
    """Compare a fixed set of model weights on identical final-score pairs."""
    settled = [row for row in cohort if row["result"] in OUTCOMES
               and row["home_score"] is not None and row["away_score"] is not None]
    matchdays = len({row["matchday"] for row in settled})
    arms = {}
    for weight in MODEL_WEIGHTS:
        arms[weight] = [(
            {key: weight * row["model"][key] + (1 - weight) * row["market"][key] for key in OUTCOMES},
            row["result"], row["matchday"],
        ) for row in settled]
    # Matchdays keep games played together in the same bootstrap sample.
    bootstrap_samples = 400 if len(settled) >= 100 and matchdays >= 20 else 0
    scores = {}
    for weight, records in arms.items():
        metrics = _metrics(records, bootstrap_samples=0)
        paired = _paired_differences(records, arms[0.0], bootstrap_samples=bootstrap_samples) if weight else {}
        scores[weight] = {
            "brier": metrics["brier"], "log_loss": metrics["log_loss"],
            "difference": paired.get("differences", {}),
            "intervals": paired.get("confidence_intervals_95", {}),
        }

    buckets = defaultdict(list)
    for probabilities, result, _ in arms[PRODUCTION_MODEL_WEIGHT]:
        favorite = max(OUTCOMES, key=probabilities.__getitem__)
        probability = probabilities[favorite]
        buckets[min(9, int(probability * 10))].append((probability, favorite == result))
    reliability = []
    for index, values in sorted(buckets.items()):
        count = len(values)
        reliability.append({
            "from": index / 10, "to": (index + 1) / 10, "n": count,
            "predicted": sum(p for p, _ in values) / count,
            "observed": sum(hit for _, hit in values) / count if count >= RELIABILITY_MIN_MATCHES else None,
        })

    return {
        "observed": len(cohort), "settled": len(settled), "matchdays": matchdays,
        "scores": scores, "reliability": reliability,
    }
