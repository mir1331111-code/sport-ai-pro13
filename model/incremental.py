"""Safe append-only continuation of chronological model training.

A stable key represents model schema/configuration. The row manifest verifies
the full previously trained prefix; backfills, edits and deletions force rebuild.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from typing import Any

from config import APP_VERSION, DATA_VERSION
from model.engine import _norm, _row_xg_pair
from model.team_ratings import RATING_DIVISIONS
from model.training import _parse_match_date, prepare_completed_training_rows, train_engine_chronologically

_STABLE_SCHEMA = "neuro-engine-stable-v3"


class IncrementalHistoryChanged(RuntimeError):
    """Current source history cannot safely extend the cached model."""


def _manifest_entry(item: dict) -> tuple[str, str]:
    stamp = item["match_date"].date().isoformat()
    payload = {
        "date": stamp,
        "league": str(item.get("league") or ""),
        "home": str(item.get("home") or ""),
        "away": str(item.get("away") or ""),
        "home_goals": int(item.get("home_goals")),
        "away_goals": int(item.get("away_goals")),
        "row": item.get("row") if isinstance(item.get("row"), dict) else {},
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), default=str,
    ).encode("utf-8")
    return stamp, hashlib.sha256(encoded).hexdigest()


def training_manifest(rows: list[dict]) -> list[tuple[str, str]]:
    return sorted(_manifest_entry(item) for item in rows)


def _comparison_rows(rows):
    """Keep the minimal completed-game fields needed by the other 1X2 estimators."""
    for item in rows:
        if item["league"] not in RATING_DIVISIONS:
            continue
        row = item["row"]
        yield {
            "Div": item["league"], "Date": item["match_date"].date(),
            "HomeTeam": item["home"], "AwayTeam": item["away"],
            "FTHG": item["home_goals"], "FTAG": item["away_goals"],
            **{k: row[k] for k in ("AvgH", "AvgD", "AvgA") if k in row},
        }


def record_training_manifest(engine: Any, rows: list[dict]) -> None:
    manifest = training_manifest(rows)
    engine.comparison_rows = list(_comparison_rows(rows))
    engine._incremental_manifest = manifest
    engine._incremental_cutoff = max((entry[0] for entry in manifest), default=None)


def stable_engine_fingerprint(
    *, matrix_n: int, xg_enabled: bool, divisions, history_years=None,
) -> str:
    payload = {
        "schema": _STABLE_SCHEMA,
        "app_version": str(APP_VERSION),
        "data_version": int(DATA_VERSION),
        "matrix_n": int(matrix_n),
        "xg_enabled": bool(xg_enabled),
        "divisions": sorted(str(value) for value in (divisions or ())),
        "history_years": sorted(int(value) for value in (history_years or ())),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "neuro-engine-stable-" + hashlib.sha256(encoded).hexdigest()[:24]


def bring_engine_up_to_date(engine: Any, history: dict, train_divs, logs: list) -> int:
    prepared, skipped = prepare_completed_training_rows(history, train_divs)
    previous = list(getattr(engine, "_incremental_manifest", None) or [])
    if not previous:
        raise IncrementalHistoryChanged("у модели нет манифеста обученной истории")

    current = training_manifest(prepared)
    previous_counts, current_counts = Counter(previous), Counter(current)
    missing = previous_counts - current_counts
    if missing:
        raise IncrementalHistoryChanged(
            f"изменены или удалены ранее обученные строки: {sum(missing.values())}"
        )

    cutoff = str(
        getattr(engine, "_incremental_cutoff", None)
        or max(entry[0] for entry in previous)
    )
    remaining = previous_counts.copy()
    delta = []
    for item in prepared:
        signature = _manifest_entry(item)
        if remaining[signature] > 0:
            remaining[signature] -= 1
        elif signature[0] <= cutoff:
            raise IncrementalHistoryChanged(
                f"новый результат на уже обученной дате {signature[0]}"
            )
        else:
            delta.append(item)

    if any(remaining.values()):
        raise IncrementalHistoryChanged("обученную историю не удалось сверить полностью")
    if not delta:
        engine._incremental_manifest = current
        engine._incremental_cutoff = cutoff
        return 0

    before = int(getattr(engine, "trained_n", 0) or 0)
    train_engine_chronologically(
        engine, engine.match_stats, delta,
        processed_offset=before, total_count=before + len(delta),
    )
    record_training_manifest(engine, prepared)
    logs.append(
        f"🔧 Инкрементальное обучение: +{len(delta)} матчей после {cutoff}; "
        f"всего обучено {engine.trained_n}; пропущено строк источника="
        f"{sum(int(value or 0) for value in skipped.values())}."
    )
    return len(delta)


def recent_training_rows(engine: Any, history: dict, today: date) -> list[dict]:
    """Take closed calendar dates strictly after each competition's trained history."""
    dates = getattr(engine, "lg_hg_dates", {})
    cutoffs = {
        division: max((day for stamp in dates.get(division, ()) if (day := _parse_match_date(stamp))),
                      default=None)
        for division in history
    }
    prepared, _ = prepare_completed_training_rows(history, sorted(history))
    fixtures = {}
    conflicts = {}
    for item in prepared:
        division = item["league"]
        cutoff = cutoffs[division]
        day = item["match_date"].date()
        if cutoff is None or not cutoff < day < today:
            continue
        key = (division, day, _norm(item["home"]), _norm(item["away"]))
        previous = fixtures.get(key)
        if previous is None:
            fixtures[key] = item
        elif (previous["home_goals"], previous["away_goals"]) != (item["home_goals"], item["away_goals"]):
            conflicts[division] = min(conflicts.get(division, day), day)
        elif _row_xg_pair(previous["row"])[0] is None and _row_xg_pair(item["row"])[0] is not None:
            fixtures[key] = item
    # Leave a contested day and later results in that division for a consistent refresh.
    return [item for (_, day, _, _), item in fixtures.items() if day < conflicts.get(item["league"], today)]


def append_recent_training_rows(engine: Any, rows: list[dict]) -> None:
    """Extend independent competition states and retain their replay manifest."""
    if not rows:
        return
    before = int(engine.trained_n)
    train_engine_chronologically(
        engine, engine.match_stats, rows, processed_offset=before, total_count=before + len(rows),
    )
    engine.comparison_rows = [*getattr(engine, "comparison_rows", []), *_comparison_rows(rows)]
    manifest = sorted([*engine._incremental_manifest, *training_manifest(rows)])
    engine._incremental_manifest = manifest
    engine._incremental_cutoff = manifest[-1][0]
