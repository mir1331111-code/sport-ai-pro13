"""Persistent cross-module scan ledger.

A scan run ties fixtures, immutable forecast keys and per-market gate decisions
together. The forecast ledgers remain the source of probability/result metrics;
this ledger stores only run provenance and references to those immutable rows.
"""
from __future__ import annotations

import json
import sqlite3
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from config import DB_FILE

COMPLETED_SCAN_DETAILS_LIMIT = 10
_BACKUP_DETAIL_LIMIT = 32 * 1024 * 1024
SCAN_DETAIL_KEYS = {
    "scan_run_cards": ("scan_run_id", "fixture_id"),
    "scan_run_decisions": ("scan_run_id", "fixture_id", "market_family"),
}
_COMPLETION_ORDER = "julianday(completed_at) DESC, julianday(started_at) DESC, scan_run_id DESC"
EXPIRED_SCAN_RUN_IDS = f"""
    SELECT scan_run_id FROM scan_runs
    WHERE status='completed' AND julianday(completed_at) IS NOT NULL
    ORDER BY {_COMPLETION_ORDER}
    LIMIT -1 OFFSET ?
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS scan_runs (
    scan_run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    timezone_name TEXT,
    horizon_days INTEGER NOT NULL CHECK(horizon_days BETWEEN 1 AND 14),
    date_from TEXT,
    date_to_inclusive TEXT,
    source_rows INTEGER NOT NULL DEFAULT 0,
    unique_fixtures INTEGER NOT NULL DEFAULT 0,
    analysed_matches INTEGER NOT NULL DEFAULT 0,
    forecast_cards INTEGER NOT NULL DEFAULT 0,
    source_counts_json TEXT NOT NULL DEFAULT '{}',
    funnel_json TEXT NOT NULL DEFAULT '{}',
    report_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_scan_runs_completed ON scan_runs(completed_at);
CREATE TABLE IF NOT EXISTS scan_run_cards (
    scan_run_id TEXT NOT NULL REFERENCES scan_runs(scan_run_id) ON DELETE CASCADE,
    fixture_id TEXT NOT NULL,
    card_json TEXT NOT NULL,
    saved_at TEXT NOT NULL,
    PRIMARY KEY (scan_run_id, fixture_id)
);
CREATE INDEX IF NOT EXISTS idx_scan_cards_saved ON scan_run_cards(saved_at);
CREATE TABLE IF NOT EXISTS scan_run_fixtures (
    scan_run_id TEXT NOT NULL REFERENCES scan_runs(scan_run_id) ON DELETE CASCADE,
    fixture_id TEXT NOT NULL,
    provider_fixture_id TEXT,
    kickoff_at TEXT,
    home_team TEXT,
    away_team TEXT,
    league TEXT,
    model_support_status TEXT,
    has_bookmaker_odds INTEGER NOT NULL DEFAULT 0,
    quality_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (scan_run_id, fixture_id)
);
CREATE INDEX IF NOT EXISTS idx_scan_fixtures_fixture ON scan_run_fixtures(fixture_id);
CREATE TABLE IF NOT EXISTS scan_run_forecasts (
    scan_run_id TEXT NOT NULL REFERENCES scan_runs(scan_run_id) ON DELETE CASCADE,
    fixture_id TEXT NOT NULL,
    forecast_key TEXT NOT NULL,
    forecast_kind TEXT NOT NULL,
    PRIMARY KEY (scan_run_id, forecast_key, forecast_kind)
);
CREATE INDEX IF NOT EXISTS idx_scan_forecasts_key ON scan_run_forecasts(forecast_key);
CREATE TABLE IF NOT EXISTS scan_run_decisions (
    scan_run_id TEXT NOT NULL REFERENCES scan_runs(scan_run_id) ON DELETE CASCADE,
    fixture_id TEXT NOT NULL,
    market_family TEXT NOT NULL,
    market TEXT,
    selection TEXT,
    status TEXT NOT NULL,
    probability REAL,
    odds REAL,
    expected_value REAL,
    edge REAL,
    gates_json TEXT NOT NULL,
    PRIMARY KEY (scan_run_id, fixture_id, market_family)
);
CREATE INDEX IF NOT EXISTS idx_scan_decisions_status ON scan_run_decisions(scan_run_id, status);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def pack_backup_card_batch(conn: sqlite3.Connection) -> bool:
    """Keep most JSON as text so gzip can exploit repetition across cards."""
    return _pack_backup_column(conn, "scan_run_cards", "card_json", row_limit=1200)


def pack_backup_scan_details(conn: sqlite3.Connection) -> bool:
    """Reduce the backup copy's size while keeping every retained card and gate."""
    changed = False
    for table, column in (("scan_run_cards", "card_json"), ("scan_run_decisions", "gates_json")):
        changed = _pack_backup_column(conn, table, column) or changed
    return changed


def _pack_backup_column(conn: sqlite3.Connection, table: str, column: str,
                        *, row_limit: int | None = None) -> bool:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,),
    ).fetchone()
    if not exists:
        return False
    last_rowid, changed = 0, False
    packed_count = 0
    with conn:
        while rows := conn.execute(
            f"""SELECT rowid, {column} FROM {table}
                WHERE rowid>? AND typeof({column})='text' ORDER BY rowid LIMIT 100""",
            (last_rowid,),
        ).fetchall():
            for rowid, payload in rows:
                raw = payload.encode("utf-8")
                if len(raw) > _BACKUP_DETAIL_LIMIT:
                    continue
                packed = zlib.compress(raw, level=3)
                if len(packed) < len(raw):
                    conn.execute(f"UPDATE {table} SET {column}=? WHERE rowid=?", (packed, rowid))
                    changed = True
                    packed_count += 1
                    if row_limit and packed_count >= row_limit:
                        return True
            last_rowid = rows[-1][0]
    return changed


def _decode_detail(payload: str | bytes):
    if isinstance(payload, bytes):
        decoder = zlib.decompressobj()
        payload = decoder.decompress(payload, _BACKUP_DETAIL_LIMIT + 1)
        if len(payload) > _BACKUP_DETAIL_LIMIT or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid compressed scan detail")
    return json.loads(payload)


def prune_completed_scan_details(conn: sqlite3.Connection) -> None:
    """Keep summary rows, score-provider IDs and forecast links for every scan."""
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )}
    if "scan_runs" not in tables:
        return
    for table in SCAN_DETAIL_KEYS.keys() & tables:
        conn.execute(
            f"DELETE FROM {table} WHERE scan_run_id IN ({EXPIRED_SCAN_RUN_IDS})",
            (COMPLETED_SCAN_DETAILS_LIMIT,),
        )
    conn.execute(
        f"UPDATE scan_runs SET report_json='[]' WHERE report_json<>'[]' "
        f"AND scan_run_id IN ({EXPIRED_SCAN_RUN_IDS})",
        (COMPLETED_SCAN_DETAILS_LIMIT,),
    )
    if "scan_run_fixtures" in tables and any(
        row[1] == "quality_json" for row in conn.execute("PRAGMA table_info(scan_run_fixtures)")
    ):
        conn.execute(
            f"UPDATE scan_run_fixtures SET quality_json='{{}}' WHERE quality_json<>'{{}}' "
            f"AND scan_run_id IN ({EXPIRED_SCAN_RUN_IDS})",
            (COMPLETED_SCAN_DETAILS_LIMIT,),
        )


class ScanLedger:
    """SQLite run index connecting scanner cards to forecasts and approval gates."""

    FAMILIES = ("winner", "goals", "btts", "corners", "cards")
    MARKET_CODES = {
        "winner": "1X2", "goals": "OU", "btts": "BTTS",
        "corners": "STAT", "cards": "STAT",
    }

    def __init__(self, db_path: str | Path = DB_FILE):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            columns = {
                str(row[1]) for row in conn.execute(
                    "PRAGMA table_info(scan_run_fixtures)"
                ).fetchall()
            }
            if "quality_json" not in columns:
                conn.execute(
                    "ALTER TABLE scan_run_fixtures ADD COLUMN quality_json TEXT NOT NULL DEFAULT '{}'"
                )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def start_run(
        self,
        scan_run_id: str,
        *,
        started_at: str,
        timezone_name: str,
        horizon_days: int,
        date_from: str,
        date_to_inclusive: str,
    ) -> None:
        """Create a durable in-progress run before the first fixture is analysed."""
        run_id = str(scan_run_id or "").strip()
        horizon = int(horizon_days)
        if not run_id:
            raise ValueError("scan_run_id is required")
        if not 1 <= horizon <= 14:
            raise ValueError("horizon_days must be between 1 and 14")
        stamp = str(started_at or _now())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scan_runs (
                    scan_run_id,status,started_at,completed_at,timezone_name,
                    horizon_days,date_from,date_to_inclusive
                ) VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(scan_run_id) DO NOTHING
                """,
                (
                    run_id, "running", stamp, stamp,
                    str(timezone_name or "") or None, horizon,
                    str(date_from or "") or None,
                    str(date_to_inclusive or "") or None,
                ),
            )

    def save_fixture_snapshot(
        self,
        scan_run_id: str,
        card: Mapping[str, Any],
        *,
        saved_at: str | None = None,
    ) -> bool:
        """Persist one analysed fixture immediately, before AI or scan completion."""
        run_id = str(scan_run_id or "").strip()
        if not run_id:
            raise ValueError("scan_run_id is required")
        if not isinstance(card, Mapping):
            raise ValueError("fixture card must be a mapping")
        fixture_id = str(
            card.get("forecast_fixture_id") or card.get("fixture_id") or ""
        ).strip()
        if not fixture_id:
            raise ValueError("fixture card must have a stable fixture_id")
        payload = _json(dict(card))
        stamp = str(saved_at or _now())
        match = str(card.get("match") or "")
        if " vs " in match:
            home, away = match.split(" vs ", 1)
        else:
            parts = str(card.get("match_ru") or "").split(" — ", 1)
            home, away = (parts[0], parts[1]) if len(parts) == 2 else ("", "")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            run = conn.execute(
                "SELECT status FROM scan_runs WHERE scan_run_id=?", (run_id,)
            ).fetchone()
            if run is None:
                raise KeyError(f"unknown scan_run_id: {run_id}")
            if run["status"] == "completed":
                return False
            conn.execute(
                """
                INSERT INTO scan_run_cards(scan_run_id,fixture_id,card_json,saved_at)
                VALUES (?,?,?,?)
                ON CONFLICT(scan_run_id,fixture_id) DO UPDATE SET
                    card_json=excluded.card_json,saved_at=excluded.saved_at
                """,
                (run_id, fixture_id, payload, stamp),
            )
            conn.execute(
                """
                INSERT INTO scan_run_fixtures (
                    scan_run_id,fixture_id,provider_fixture_id,kickoff_at,
                    home_team,away_team,league,model_support_status,
                    has_bookmaker_odds,quality_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(scan_run_id,fixture_id) DO UPDATE SET
                    provider_fixture_id=excluded.provider_fixture_id,
                    kickoff_at=excluded.kickoff_at,
                    home_team=excluded.home_team,away_team=excluded.away_team,
                    league=excluded.league,
                    model_support_status=excluded.model_support_status,
                    has_bookmaker_odds=excluded.has_bookmaker_odds
                """,
                (
                    run_id, fixture_id,
                    str(card.get("provider_fixture_id") or card.get("fixture_id") or "") or None,
                    str(card.get("kickoff_utc") or "") or None,
                    home.strip(), away.strip(),
                    str(card.get("league") or card.get("div") or "") or None,
                    str(card.get("model_support_status") or "") or None,
                    int(bool(card.get("market_odds")) or bool(card.get("total_market_odds"))
                        or bool(card.get("btts_market_odds"))
                        or bool(card.get("stat_market_odds"))),
                    "{}",
                ),
            )
            conn.execute(
                """
                UPDATE scan_runs SET forecast_cards=(
                    SELECT COUNT(*) FROM scan_run_cards WHERE scan_run_id=?
                ) WHERE scan_run_id=?
                """,
                (run_id, run_id),
            )
        return True

    def cards_for_run(self, scan_run_id: str, limit: int = 10000) -> list[dict]:
        """Load the complete saved card snapshots for one run."""
        cap = max(1, min(10000, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT card_json FROM scan_run_cards
                WHERE scan_run_id=?
                ORDER BY saved_at,fixture_id LIMIT ?
                """,
                (str(scan_run_id or ""), cap),
            ).fetchall()
        result = []
        for row in rows:
            try:
                card = _decode_detail(row["card_json"])
            except (TypeError, ValueError, zlib.error):
                continue
            if isinstance(card, dict):
                result.append(card)
        return result

    def latest_cards(self, *, prefer_completed: bool = True) -> list[dict]:
        """Recover the newest completed scan, or the latest partial run if none completed."""
        with self._connect() as conn:
            row = None
            if prefer_completed:
                row = conn.execute(
                    """
                    SELECT r.scan_run_id FROM scan_runs r
                    WHERE r.status='completed'
                      AND EXISTS (
                        SELECT 1 FROM scan_run_cards c
                        WHERE c.scan_run_id=r.scan_run_id
                      )
                    ORDER BY julianday(r.completed_at) DESC, julianday(r.started_at) DESC,
                        r.scan_run_id DESC LIMIT 1
                    """
                ).fetchone()
            if row is None:
                row = conn.execute(
                    """
                    SELECT r.scan_run_id FROM scan_runs r
                    WHERE EXISTS (
                        SELECT 1 FROM scan_run_cards c
                        WHERE c.scan_run_id=r.scan_run_id
                    )
                    ORDER BY r.started_at DESC LIMIT 1
                    """
                ).fetchone()
        return self.cards_for_run(row["scan_run_id"]) if row else []

    def finish_interrupted(self, *, run_id=None, inactive_before=None) -> int:
        """Close a cancelled run or recover old orphaned runs without deleting snapshots."""
        if bool(run_id) == bool(inactive_before):
            raise ValueError("specify one run or an inactivity cutoff")
        with self._connect() as conn:
            return conn.execute(
                """
                UPDATE scan_runs AS r
                SET status=CASE WHEN EXISTS (
                    SELECT 1 FROM scan_run_cards c WHERE c.scan_run_id=r.scan_run_id
                ) THEN 'partial' ELSE 'failed' END,
                    completed_at=COALESCE((
                        SELECT c.saved_at FROM scan_run_cards c WHERE c.scan_run_id=r.scan_run_id
                        ORDER BY julianday(c.saved_at) DESC LIMIT 1
                    ), started_at)
                WHERE status='running' AND (scan_run_id=? OR (
                    julianday(started_at) < julianday(?) AND NOT EXISTS (
                        SELECT 1 FROM scan_run_cards c WHERE c.scan_run_id=r.scan_run_id
                        AND julianday(c.saved_at) >= julianday(?)
                    )
                ))
                """, (run_id, inactive_before, inactive_before),
            ).rowcount

    def mark_run_failed(self, scan_run_id: str, message: str, *, partial=False) -> None:
        """Mark an interrupted scan while retaining every fixture snapshot already saved."""
        run_id = str(scan_run_id or "").strip()
        if not run_id:
            return
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM scan_runs WHERE scan_run_id=?", (run_id,)
            ).fetchone()
            if row is None:
                return
            try:
                report = json.loads(row["report_json"] or "[]")
            except (TypeError, ValueError):
                report = []
            if not isinstance(report, list):
                report = []
            report.append(str(message)[:500])
            conn.execute(
                """
                UPDATE scan_runs SET status=?,completed_at=?,report_json=?,
                    forecast_cards=(
                        SELECT COUNT(*) FROM scan_run_cards WHERE scan_run_id=?
                    )
                WHERE scan_run_id=? AND status <> 'completed'
                """,
                ("partial" if partial else "failed", _now(), _json(report[-200:]), run_id, run_id),
            )

    def record_run(
        self,
        scan_run_id: str,
        *,
        metadata: Mapping[str, Any],
        cards: list[dict],
        report: list[str] | None = None,
        status: str = "completed",
        before_commit=None,
    ) -> dict[str, int]:
        run_id = str(scan_run_id or "").strip()
        if not run_id:
            raise ValueError("scan_run_id is required")
        if not isinstance(metadata, Mapping):
            raise ValueError("scan metadata must be a mapping")
        horizon = int(metadata.get("horizon_days") or 0)
        if not 1 <= horizon <= 14:
            raise ValueError("horizon_days must be between 1 and 14")

        started = str(metadata.get("scan_started_at") or _now())
        completed = str(metadata.get("scan_completed_at") or _now())
        source_counts = metadata.get("source_counts")
        source_counts = source_counts if isinstance(source_counts, Mapping) else {}
        funnel = metadata.get("funnel")
        funnel = funnel if isinstance(funnel, Mapping) else {}
        logs = report if isinstance(report, list) else []
        fixture_rows = []
        forecast_rows = []
        decision_rows = []
        card_snapshot_rows = []

        # Import locally to keep this storage primitive independent of scanner UI.
        from betting.gate_report import classify_card
        from betting.market_ranking import market_forecast_summary
        from model.analytics_quality import card_quality

        api_football_configured = bool(metadata.get("api_football_configured"))

        for card in cards or []:
            if not isinstance(card, dict):
                continue
            fixture_id = str(
                card.get("forecast_fixture_id") or card.get("fixture_id") or ""
            ).strip()
            if not fixture_id:
                continue
            match = str(card.get("match") or "")
            if " vs " in match:
                home, away = match.split(" vs ", 1)
            else:
                parts = str(card.get("match_ru") or "").split(" — ", 1)
                home, away = (parts[0], parts[1]) if len(parts) == 2 else ("", "")
            card_snapshot_rows.append((run_id, fixture_id, _json(card), _now()))
            fixture_rows.append((
                run_id, fixture_id,
                str(card.get("provider_fixture_id") or "") or None,
                str(card.get("kickoff_utc") or "") or None,
                home.strip(), away.strip(),
                str(card.get("league") or card.get("div") or "") or None,
                str(card.get("model_support_status") or "") or None,
                int(bool(card.get("market_odds")) or bool(card.get("total_market_odds"))),
                _json(card_quality(
                    card, api_football_configured=api_football_configured,
                )),
            ))

            keys = [
                (card.get("main_forecast_key"), "main_1x2"),
                (card.get("ai_forecast_key"), "independent_ai_1x2"),
                (card.get("joint_poisson_forecast_key"), "joint_poisson_1x2"),
                (card.get("rating_forecast_key"), "rating_1x2"),
            ]
            market_keys = dict(card.get("market_forecast_keys") or {})
            keys.extend(
                (key, "market_" + str(family))
                for family, key in market_keys.items()
            )
            legacy_market_key = card.get("market_forecast_key")
            if legacy_market_key and legacy_market_key not in market_keys.values():
                keys.append((legacy_market_key, "market_legacy"))
            for key, kind in keys:
                if key:
                    forecast_rows.append((run_id, fixture_id, str(key), kind))

            recommendations = card.get("best_by_market")
            recommendations = recommendations if isinstance(recommendations, Mapping) else {}
            for family in self.FAMILIES:
                try:
                    status_value, gates = classify_card(card, family)
                    summary = market_forecast_summary(card, family)
                except Exception as exc:
                    status_value, gates, summary = "provisional", [], None
                    gate_payload = [{
                        "name": "Диагностика", "passed": False,
                        "detail": f"ошибка расчёта гейтов: {type(exc).__name__}",
                    }]
                else:
                    gate_payload = [
                        {"name": gate.name, "passed": bool(gate.passed), "detail": gate.detail}
                        for gate in gates
                    ]
                recommendation = recommendations.get(family)
                recommendation = recommendation if isinstance(recommendation, Mapping) else {}
                best = recommendation.get("best")
                verdict = recommendation.get("verdict")
                if not isinstance(verdict, Mapping):
                    verdict = {}
                if isinstance(best, (tuple, list)) and len(best) >= 5:
                    market = str(best[0] or self.MARKET_CODES[family])
                    selection = str(best[1] or "")
                    try:
                        odds = float(best[2])
                    except (TypeError, ValueError):
                        odds = None
                    try:
                        probability = float(best[4])
                    except (TypeError, ValueError):
                        probability = None
                else:
                    market = self.MARKET_CODES[family]
                    selection = str((summary or {}).get("pick") or "")
                    odds = None
                    probability = (
                        float(summary["probability"])
                        if summary and summary.get("probability") is not None else None
                    )
                try:
                    expected_value = float(verdict.get("ev")) if verdict.get("ev") is not None else None
                except (TypeError, ValueError):
                    expected_value = None
                try:
                    edge = float(verdict.get("edge")) if verdict.get("edge") is not None else None
                except (TypeError, ValueError):
                    edge = None
                decision_rows.append((
                    run_id, fixture_id, family, market, selection or None,
                    status_value, probability, odds, expected_value, edge,
                    _json(gate_payload),
                ))

        with self._connect() as conn:
            conn.execute("BEGIN")
            conn.execute(
                """INSERT INTO scan_runs (
                    scan_run_id,status,started_at,completed_at,timezone_name,
                    horizon_days,date_from,date_to_inclusive,source_rows,
                    unique_fixtures,analysed_matches,forecast_cards,
                    source_counts_json,funnel_json,report_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(scan_run_id) DO UPDATE SET
                    status=CASE WHEN scan_runs.status='completed' THEN scan_runs.status
                                ELSE excluded.status END,
                    completed_at=CASE WHEN scan_runs.status='completed' THEN scan_runs.completed_at
                                      ELSE excluded.completed_at END,
                    source_rows=excluded.source_rows, unique_fixtures=excluded.unique_fixtures,
                    analysed_matches=excluded.analysed_matches,
                    forecast_cards=excluded.forecast_cards,
                    source_counts_json=excluded.source_counts_json,
                    funnel_json=excluded.funnel_json, report_json=excluded.report_json""",
                (
                    run_id, str(status), started, completed,
                    str(metadata.get("timezone_name") or "") or None,
                    horizon, metadata.get("date_from"), metadata.get("date_to_inclusive"),
                    int(metadata.get("source_rows") or 0),
                    int(metadata.get("unique_fixtures") or 0),
                    int(metadata.get("analysed_matches") or 0),
                    int(metadata.get("forecast_cards") or 0),
                    _json(dict(source_counts)), _json(dict(funnel)), _json(logs[-200:]),
                ),
            )
            conn.executemany(
                """INSERT INTO scan_run_fixtures (
                    scan_run_id,fixture_id,provider_fixture_id,kickoff_at,
                    home_team,away_team,league,model_support_status,has_bookmaker_odds,
                    quality_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(scan_run_id,fixture_id) DO UPDATE SET
                    provider_fixture_id=excluded.provider_fixture_id,
                    kickoff_at=excluded.kickoff_at,home_team=excluded.home_team,
                    away_team=excluded.away_team,league=excluded.league,
                    model_support_status=excluded.model_support_status,
                    has_bookmaker_odds=excluded.has_bookmaker_odds,
                    quality_json=excluded.quality_json""",
                fixture_rows,
            )
            conn.executemany(
                """INSERT INTO scan_run_cards
                   (scan_run_id,fixture_id,card_json,saved_at)
                   VALUES (?,?,?,?)
                   ON CONFLICT(scan_run_id,fixture_id) DO UPDATE SET
                       card_json=excluded.card_json,saved_at=excluded.saved_at""",
                card_snapshot_rows,
            )
            conn.executemany(
                """INSERT OR IGNORE INTO scan_run_forecasts
                   (scan_run_id,fixture_id,forecast_key,forecast_kind)
                   VALUES (?,?,?,?)""",
                forecast_rows,
            )
            conn.executemany(
                """INSERT INTO scan_run_decisions (
                    scan_run_id,fixture_id,market_family,market,selection,status,
                    probability,odds,expected_value,edge,gates_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(scan_run_id,fixture_id,market_family) DO UPDATE SET
                    market=excluded.market,selection=excluded.selection,
                    status=excluded.status,probability=excluded.probability,
                    odds=excluded.odds,expected_value=excluded.expected_value,
                    edge=excluded.edge,gates_json=excluded.gates_json""",
                decision_rows,
            )
            links = {
                "fixtures": len(fixture_rows),
                "forecasts": len(forecast_rows),
                "decisions": len(decision_rows),
            }
            if before_commit is not None:
                before_commit(conn, links)
            if status == "completed":
                prune_completed_scan_details(conn)
        return links

    @staticmethod
    def _decode_run(row: Mapping[str, Any]) -> dict:
        item = dict(row)
        for source, target in (
            ("source_counts_json", "source_counts"),
            ("funnel_json", "funnel"),
            ("report_json", "report"),
        ):
            try:
                item[target] = json.loads(item.pop(source) or "{}")
            except (TypeError, ValueError):
                item[target] = {} if target != "report" else []
        return item

    def runs(self, limit: int = 20) -> list[dict]:
        safe_limit = max(1, min(200, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*,
                    (SELECT COUNT(*) FROM scan_run_cards c
                     WHERE c.scan_run_id=r.scan_run_id) AS saved_card_count
                FROM scan_runs r
                ORDER BY r.started_at DESC LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [self._decode_run(row) for row in rows]

    def recent_attempts(self, limit: int = 12) -> list[dict]:
        """Lightweight launch history, including attempts with zero saved cards."""
        safe_limit = max(1, min(200, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.scan_run_id, r.started_at, r.status, r.horizon_days,
                       r.analysed_matches, r.forecast_cards,
                       (SELECT COUNT(*) FROM scan_run_cards c
                        WHERE c.scan_run_id=r.scan_run_id) AS saved_card_count
                FROM scan_runs r
                ORDER BY julianday(r.started_at) DESC, r.scan_run_id DESC LIMIT ?
                """, (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def recoverable_runs(self) -> list[dict]:
        """List retained completed scans and recent interrupted scans with cards."""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                WITH saved AS (
                    SELECT r.*,
                        (SELECT COUNT(*) FROM scan_run_cards c
                         WHERE c.scan_run_id=r.scan_run_id) AS saved_card_count
                    FROM scan_runs r
                ),
                ranked AS (
                    SELECT saved.*, ROW_NUMBER() OVER (
                        PARTITION BY status='completed' ORDER BY {_COMPLETION_ORDER}
                    ) AS retention_rank
                    FROM saved WHERE saved_card_count > 0
                )
                SELECT * FROM ranked WHERE retention_rank <= ?
                ORDER BY {_COMPLETION_ORDER}
                """,
                (COMPLETED_SCAN_DETAILS_LIMIT,),
            ).fetchall()
        return [self._decode_run(row) for row in rows]

    def get_run(self, scan_run_id: str) -> dict | None:
        """Retrieve one run by id regardless of its age or position in the archive."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT r.*,
                    (SELECT COUNT(*) FROM scan_run_cards c
                     WHERE c.scan_run_id=r.scan_run_id) AS saved_card_count
                FROM scan_runs r WHERE r.scan_run_id=?
                """,
                (str(scan_run_id or "").strip(),),
            ).fetchone()
        return self._decode_run(row) if row else None

    def latest_run(self) -> dict | None:
        rows = self.runs(1)
        return rows[0] if rows else None

    def decisions(self, scan_run_id: str | None = None, limit: int = 500) -> list[dict]:
        query = "SELECT * FROM scan_run_decisions"
        params: list[Any] = []
        if scan_run_id:
            query += " WHERE scan_run_id=?"
            params.append(str(scan_run_id))
        query += " ORDER BY scan_run_id DESC, fixture_id, market_family LIMIT ?"
        params.append(max(1, min(5000, int(limit))))
        with self._connect() as conn:
            rows = [dict(row) for row in conn.execute(query, params).fetchall()]
        for row in rows:
            try:
                row["gates"] = _decode_detail(row.pop("gates_json") or "[]")
            except (TypeError, ValueError, zlib.error):
                row["gates"] = []
        return rows

    def quality_rows(self, scan_run_id: str | None = None, limit: int = 500) -> list[dict]:
        """Load persisted data-quality snapshots for one scan, newest run by default."""
        run_id = str(scan_run_id or "").strip()
        if not run_id:
            latest = self.latest_run()
            if not latest:
                return []
            run_id = str(latest.get("scan_run_id") or "")
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT fixture_id,provider_fixture_id,kickoff_at,home_team,away_team,
                          league,model_support_status,has_bookmaker_odds,quality_json
                   FROM scan_run_fixtures WHERE scan_run_id=?
                   ORDER BY kickoff_at,fixture_id LIMIT ?""",
                (run_id, max(1, min(5000, int(limit)))),
            ).fetchall()
        result = []
        for raw in rows:
            item = dict(raw)
            try:
                item["quality"] = json.loads(item.pop("quality_json") or "{}")
            except (TypeError, ValueError):
                item["quality"] = {}
            result.append(item)
        return result

    def forecast_links(self, scan_run_id: str) -> list[dict]:
        with self._connect() as conn:
            return [
                dict(row) for row in conn.execute(
                    """SELECT fixture_id,forecast_key,forecast_kind
                       FROM scan_run_forecasts WHERE scan_run_id=?
                       ORDER BY fixture_id,forecast_kind""",
                    (str(scan_run_id),),
                )
            ]
